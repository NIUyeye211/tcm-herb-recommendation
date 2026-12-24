"""评测指标：按记录宏平均的 F1@5（与平台口径一致）。"""
import numpy as np


def f1_at_5(scores, truth, k=5):
    """scores: [n, n_items] 打分矩阵；truth: [n, n_items] 0/1 标签矩阵。"""
    scores = np.asarray(scores)
    if scores.ndim != 2 or scores.shape != truth.shape:
        raise ValueError('scores 与 truth 形状不一致')
    # 同分按药品 ID 升序：对 -scores 做稳定排序
    order = np.argsort(-scores, axis=1, kind='stable')[:, :k]
    total = 0.0
    for row in range(scores.shape[0]):
        hits = int(truth[row, order[row]].sum())
        size = int(truth[row].sum())
        if size == 0:
            raise ValueError('真实处方不能为空')
        total += 2.0 * hits / (k + size)
    return total / scores.shape[0]


def per_record_f1(scores, truth, k=5):
    """返回逐记录的 F1@5，便于分群统计。"""
    scores = np.asarray(scores)
    order = np.argsort(-scores, axis=1, kind='stable')[:, :k]
    out = np.zeros(scores.shape[0], dtype=np.float64)
    for row in range(scores.shape[0]):
        hits = int(truth[row, order[row]].sum())
        size = int(truth[row].sum())
        out[row] = 2.0 * hits / (k + size)
    return out


def top_k(scores, k=5):
    """取每条记录的 Top-k 药品 ID（降序、同分按 ID 升序）。"""
    return np.argsort(-np.asarray(scores), axis=1, kind='stable')[:, :k]
