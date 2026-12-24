"""SPM-Net：症状—中药条件先验分支 + 语义增强多标签神经分支 + 融合。

模型整体是两个打分器的加权融合：

    s(u, i) = w * z( Prior(u, i) ) + (1 - w) * z( MLP(u, i) )

其中 z(.) 表示在单条处方记录内部做标准化，保证两个分支打分尺度可比。
* 先验分支：带 Dirichlet 平滑的症状—中药条件共现概率，负责"记忆"高频症状
  的经验处方分布；
* 神经分支：multi-hot 症状特征（可选 IDF 加权）拼接 BGE 症状语义向量，经过
  一层隐层后输出 805 味中药的 logits，用多标签 BCE 训练，负责"泛化"到低频
  症状与多症状组合。
"""
import numpy as np


# ---------------------------------------------------------------- 统计先验分支
class ConditionalPrior:
    """症状 -> 中药的条件共现分布（Dirichlet 平滑到全局处方频率）。"""

    def __init__(self, alpha=3.0, aggregation='mean'):
        if alpha <= 0:
            raise ValueError('alpha 必须为正')
        if aggregation not in ('mean', 'max'):
            raise ValueError('aggregation 只支持 mean / max')
        self.alpha = float(alpha)
        self.aggregation = aggregation

    def fit(self, symptom_lists, label_sets, n_symptoms, n_items):
        counts = np.zeros((n_symptoms, n_items), dtype=np.float64)
        prior = np.zeros(n_items, dtype=np.float64)
        for symptoms, items in zip(symptom_lists, label_sets):
            idx = np.asarray(sorted(items), dtype=np.int64)
            counts[np.asarray(symptoms, dtype=np.int64)[:, None], idx[None, :]] += 1.0
            prior[idx] += 1.0
        self.prior = (prior + 1.0) / (prior.sum() + n_items)
        self.counts = counts
        self.row_total = counts.sum(axis=1)
        return self

    def score(self, symptom_matrix):
        """symptom_matrix: [n, n_symptoms] 0/1 矩阵 -> [n, n_items] 条件概率。"""
        table = (self.counts + self.alpha * self.prior[None, :]) / (self.row_total[:, None] + self.alpha)
        if self.aggregation == 'max':
            masked = np.where(symptom_matrix[:, :, None] > 0, table[None, :, :], -1.0)
            return masked.max(axis=1)
        weight = symptom_matrix.sum(axis=1, keepdims=True)
        return (symptom_matrix @ table) / np.maximum(weight, 1e-8)


# ------------------------------------------------------------------ 神经分支
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def init_mlp(n_input, n_output, hidden, rng, hidden_layers=1):
    """He 初始化的一层或多层感知机参数。"""
    dims = [n_input] + [hidden] * hidden_layers + [n_output]
    params = []
    for left, right in zip(dims[:-1], dims[1:]):
        scale = np.sqrt(2.0 / left) if right != n_output else np.sqrt(1.0 / left)
        params.append((rng.standard_normal((left, right)) * scale).astype(np.float32))
        params.append(np.zeros(right, dtype=np.float32))
    return params


def mlp_forward(params, x, dropout_mask=None):
    """返回 (logits, 缓存)。"""
    cache = []
    h = x
    n_layers = len(params) // 2
    for layer in range(n_layers):
        weight, bias = params[2 * layer], params[2 * layer + 1]
        cache.append(h)
        h = h @ weight + bias
        if layer < n_layers - 1:
            h = np.maximum(h, 0.0)
            if dropout_mask is not None:
                h = h * dropout_mask[layer]
        else:
            break
    return h, cache


def mlp_backward(params, cache, logits, target, dropout_mask=None, sample_weight=None):
    """反向传播。sample_weight 为逐记录权重（形状 [batch]），用于对齐宏平均指标。"""
    n_layers = len(params) // 2
    batch = target.shape[0]
    prob = np.clip(sigmoid(logits), 1e-7, 1.0 - 1e-7)
    per_element = -(target * np.log(prob) + (1.0 - target) * np.log(1.0 - prob))
    if sample_weight is None:
        loss = per_element.mean()
        delta = (prob - target) / (batch * target.shape[1])
    else:
        weight = sample_weight[:, None] / max(sample_weight.mean(), 1e-8)
        loss = (per_element * weight).mean()
        delta = (prob - target) * weight / (batch * target.shape[1])
    grads = [None] * len(params)
    for layer in range(n_layers - 1, -1, -1):
        weight_matrix = params[2 * layer]
        grads[2 * layer] = cache[layer].T @ delta
        grads[2 * layer + 1] = delta.sum(axis=0)
        delta = delta @ weight_matrix.T
        if dropout_mask is not None and layer > 0:
            delta *= dropout_mask[layer - 1]
        delta *= (cache[layer] > 0)
    return loss, grads


def train_mlp(x_train, y_train, hidden=512, epochs=60, lr=1e-3, batch_size=256,
              weight_decay=1e-5, seed=0, dropout=0.0, hidden_layers=1, verbose=False,
              record_weight=None, label_dropout=0.0, lr_schedule='cosine'):
    """Adam + 多标签 BCE 训练。返回参数字典。

    record_weight: 逐记录损失权重（默认等权）。按 1/(5+|G_u|) 加权可让训练目标
                   更贴近宏平均 F1@5 的记录间权重。
    label_dropout: 训练时以该概率把正标签置 0，起数据增强作用。
    """
    rng = np.random.default_rng(seed)
    params = init_mlp(x_train.shape[1], y_train.shape[1], hidden, rng, hidden_layers)
    moments = [np.zeros_like(p) for p in params]
    velocities = [np.zeros_like(p) for p in params]
    n_layers = len(params) // 2
    step = 0
    history = []
    n_records = x_train.shape[0]
    batches_per_epoch = max(1, int(np.ceil(n_records / batch_size)))
    total_steps = max(1, batches_per_epoch * epochs)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(n_records)
        total = 0.0
        for start in range(0, n_records, batch_size):
            idx = order[start:start + batch_size]
            xb, yb = x_train[idx], y_train[idx]
            mask = None
            if dropout > 0:
                mask = []
                for _ in range(n_layers - 1):
                    keep = (rng.random((len(idx), hidden)) > dropout).astype(np.float32) / (1.0 - dropout)
                    mask.append(keep)
            if label_dropout > 0:
                yb = yb * (rng.random(yb.shape) > label_dropout)
            sample_weight = None if record_weight is None else record_weight[idx]
            logits, cache = mlp_forward(params, xb, mask)
            loss, grads = mlp_backward(params, cache, logits, yb, mask, sample_weight)
            total += loss * len(idx)
            step += 1
            if lr_schedule == 'cosine':
                # 余弦退火：学习率从 lr 衰减到 lr*0.05
                current_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * step / total_steps)))
            elif lr_schedule == 'constant':
                current_lr = lr
            else:
                raise ValueError('未知的学习率调度：%s' % lr_schedule)
            for k in range(len(params)):
                grad = grads[k] + weight_decay * params[k]
                moments[k] = 0.9 * moments[k] + 0.1 * grad
                velocities[k] = 0.999 * velocities[k] + 0.001 * grad * grad
                m_hat = moments[k] / (1.0 - 0.9 ** step)
                v_hat = velocities[k] / (1.0 - 0.999 ** step)
                params[k] -= (current_lr * m_hat / (np.sqrt(v_hat) + 1e-8)).astype(np.float32)
        history.append(total / n_records)
        if verbose and (epoch % 10 == 0 or epoch == 1):
            print('  epoch %3d  loss %.5f' % (epoch, history[-1]), flush=True)
    return {'params': params, 'history': history, 'hidden': hidden, 'hidden_layers': hidden_layers}


def predict_mlp(model, x):
    logits, _ = mlp_forward(model['params'], x)
    return logits


# --------------------------------------------------------------------- 融合
def standardize(scores):
    """在单条记录内部做 z-score，使不同分支打分尺度可比。"""
    mean = scores.mean(axis=1, keepdims=True)
    std = scores.std(axis=1, keepdims=True)
    return (scores - mean) / (std + 1e-9)


def fuse(prior_scores, neural_scores, weight):
    """weight 为先验分支的权重。"""
    if not 0.0 <= weight <= 1.0:
        raise ValueError('融合权重必须在 [0, 1] 内')
    if weight == 0.0:
        return standardize(neural_scores)
    if weight == 1.0:
        return standardize(prior_scores)
    return weight * standardize(prior_scores) + (1.0 - weight) * standardize(neural_scores)


def bagged_predict(models, x):
    """多随机种子模型打分等权平均。"""
    total = None
    for model in models:
        scores = predict_mlp(model, x)
        total = scores if total is None else total + scores
    return total / len(models)
