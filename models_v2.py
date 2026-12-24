"""v2 模型组件：带 BatchNorm / Dropout / 余弦退火 / 标签平滑 / 记录加权的 FlexMLP（纯 NumPy）。

与 models.py 中的基础 MLP 相比，v2 的主要变化：
  * BatchNorm1d（训练时批统计量，推理时滑动统计量）；
  * Dropout（inverted scaling）；
  * 标签平滑（多标签 BCE 的软目标）；
  * 可选的“功效知识低秩头”：logits = H W2 + (H A) F^T，其中 F 为中药功效特征。
"""
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


class BatchNorm1d:
    """一维 BatchNorm，推理阶段使用滑动统计量。"""

    def __init__(self, dim, momentum=0.9, eps=1e-5):
        self.gamma = np.ones(dim, dtype=np.float32)
        self.beta = np.zeros(dim, dtype=np.float32)
        self.running_mean = np.zeros(dim, dtype=np.float32)
        self.running_var = np.ones(dim, dtype=np.float32)
        self.momentum = momentum
        self.eps = eps
        self.cache = None

    def forward(self, x, training):
        if training:
            mean = x.mean(axis=0)
            var = x.var(axis=0)
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mean
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var
            x_hat = (x - mean) / np.sqrt(var + self.eps)
            self.cache = (x_hat, x - mean, var)
        else:
            x_hat = (x - self.running_mean) / np.sqrt(self.running_var + self.eps)
        return x_hat * self.gamma + self.beta

    def backward(self, grad_out):
        x_hat, x_mu, var = self.cache
        n = grad_out.shape[0]
        d_gamma = (grad_out * x_hat).sum(axis=0)
        d_beta = grad_out.sum(axis=0)
        d_xhat = grad_out * self.gamma
        inv_std = 1.0 / np.sqrt(var + self.eps)
        d_var = (d_xhat * x_mu * -0.5 * inv_std ** 3).sum(axis=0)
        d_mean = (d_xhat * -inv_std).sum(axis=0) + d_var * (-2.0 * x_mu / n).sum(axis=0)
        grad_x = d_xhat * inv_std + d_var * 2 * x_mu / n + d_mean / n
        return grad_x, d_gamma, d_beta


class FlexMLP:
    """支持 BN / Dropout / 标签平滑 / 记录加权 / 功效低秩头的多标签 MLP。"""

    def __init__(self, dims, epochs=60, lr=1e-3, batch_size=512, weight_decay=0.0,
                 dropout=0.2, use_bn=True, seed=0, label_smoothing=0.0,
                 effect_features=None, effect_rank=64, effect_scale=1.0):
        self.dims = list(dims)
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.use_bn = use_bn
        self.seed = seed
        self.label_smoothing = label_smoothing
        self.effect_features = None if effect_features is None else effect_features.astype(np.float32)
        self.effect_rank = effect_rank
        self.effect_scale = effect_scale
        self.history = []

    # ------------------------------------------------------------------ 训练
    def fit(self, x, y, sample_weight=None, verbose=False):
        n, d = x.shape
        rng = np.random.default_rng(self.seed)
        self.Ws, self.bs, self.bns = [], [], []
        params = []
        for i in range(len(self.dims) - 1):
            weight = rng.normal(0, np.sqrt(2.0 / self.dims[i]), (self.dims[i], self.dims[i + 1])).astype(np.float32)
            bias = np.zeros(self.dims[i + 1], dtype=np.float32)
            self.Ws.append(weight)
            self.bs.append(bias)
            params += [weight, bias]
            if self.use_bn and i < len(self.dims) - 2:
                bn = BatchNorm1d(self.dims[i + 1])
                self.bns.append(bn)
                params += [bn.gamma, bn.beta]
            else:
                self.bns.append(None)
        self.A = None
        self.F = None
        if self.effect_features is not None:
            # 随机投影降维到 effect_rank，作为固定的中药功效特征矩阵
            rng2 = np.random.default_rng(self.seed + 1)
            proj = rng2.normal(0, 1.0 / np.sqrt(self.effect_features.shape[1]),
                               (self.effect_features.shape[1], self.effect_rank)).astype(np.float32)
            features = self.effect_features @ proj
            features = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-8)
            self.F = features.astype(np.float32)
            self.A = (rng.normal(0, np.sqrt(2.0 / self.dims[-2] * 0.01),
                                 (self.dims[-2], self.effect_rank))).astype(np.float32)
            params.append(self.A)
        moments = [np.zeros_like(p) for p in params]
        velocities = [np.zeros_like(p) for p in params]
        step = 0
        total_steps = max(1, int(np.ceil(n / self.batch_size)) * self.epochs)
        for epoch in range(1, self.epochs + 1):
            perm = rng.permutation(n)
            loss_sum = 0.0
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                xb, yb = x[idx], y[idx]
                bs = len(idx)
                if self.label_smoothing > 0:
                    yb = yb * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
                if sample_weight is not None:
                    sw = sample_weight[idx].astype(np.float32)
                    sw = sw / (sw.mean() + 1e-8)
                else:
                    sw = None
                acts = [xb]
                masks = []
                pre_bn = []
                h = xb
                for i in range(len(self.Ws)):
                    z = h @ self.Ws[i] + self.bs[i]
                    if i < len(self.Ws) - 1:
                        if self.bns[i] is not None:
                            pre_bn.append(z)
                            z = self.bns[i].forward(z, True)
                        h = np.maximum(z, 0)
                        if self.dropout > 0:
                            mask = (rng.random(h.shape) > self.dropout).astype(np.float32) / (1 - self.dropout)
                            h = h * mask
                            masks.append(mask)
                        else:
                            masks.append(None)
                        acts.append(h)
                    else:
                        logits = z
                if self.A is not None:
                    hidden = acts[-1]
                    logits = logits + self.effect_scale * (hidden @ self.A) @ self.F.T
                p = np.clip(sigmoid(logits), 1e-7, 1 - 1e-7)
                ce = -(yb * np.log(p) + (1 - yb) * np.log(1 - p))
                if sw is None:
                    loss = ce.mean()
                    grad = (p - yb) / (bs * yb.shape[1])
                else:
                    weight = sw[:, None]
                    loss = (ce * weight).mean()
                    grad = (p - yb) * weight / (bs * yb.shape[1])
                loss_sum += loss * bs
                grads = [None] * len(params)
                p_idx = len(params) - 1
                if self.A is not None:
                    hidden = acts[-1]
                    grad_hidden_extra = None
                    logits_grad = grad
                    if self.A is not None:
                        # dL/dA = H^T (grad @ F)
                        grads[p_idx] = hidden.T @ (logits_grad @ self.F)
                        p_idx -= 1
                        grad_hidden_extra = (logits_grad @ self.F) @ self.A.T
                    g = logits_grad
                else:
                    g = grad
                for i in reversed(range(len(self.Ws))):
                    grads[p_idx] = g.sum(axis=0)
                    p_idx -= 1
                    grads[p_idx] = acts[i].T @ g
                    p_idx -= 1
                    if i == 0:
                        break
                    gh = g @ self.Ws[i].T
                    if self.A is not None and i == len(self.Ws) - 1:
                        gh = gh + grad_hidden_extra
                    if masks[i - 1] is not None:
                        gh = gh * masks[i - 1]
                    gh = gh * (acts[i] > 0)
                    if self.bns[i - 1] is not None:
                        gh, d_gamma, d_beta = self.bns[i - 1].backward(gh)
                        grads[p_idx] = d_beta
                        p_idx -= 1
                        grads[p_idx] = d_gamma
                        p_idx -= 1
                    g = gh
                step += 1
                current_lr = 0.5 * self.lr * (1 + np.cos(np.pi * step / total_steps))
                for k in range(len(params)):
                    grad_k = grads[k] + self.weight_decay * params[k]
                    moments[k] = 0.9 * moments[k] + 0.1 * grad_k
                    velocities[k] = 0.999 * velocities[k] + 0.001 * grad_k * grad_k
                    m_hat = moments[k] / (1 - 0.9 ** step)
                    v_hat = velocities[k] / (1 - 0.999 ** step)
                    params[k] -= (current_lr * m_hat / (np.sqrt(v_hat) + 1e-8)).astype(np.float32)
            self.history.append(loss_sum / n)
            if verbose and (epoch % 10 == 0 or epoch == 1):
                print('  epoch %3d loss %.5f' % (epoch, self.history[-1]), flush=True)
        return self

    # ------------------------------------------------------------------ 推理
    def score(self, x):
        h = x
        for i in range(len(self.Ws)):
            z = h @ self.Ws[i] + self.bs[i]
            if i < len(self.Ws) - 1:
                if self.bns[i] is not None:
                    z = self.bns[i].forward(z, False)
                h = np.maximum(z, 0)
            else:
                logits = z
        if self.A is not None:
            logits = logits + self.effect_scale * (h @ self.A) @ self.F.T
        return logits
