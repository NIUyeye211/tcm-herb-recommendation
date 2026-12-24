"""补充实验：药—药共现图传播与症状—中药矩阵低秩截断（报告 4.4 节讨论用）。

两者都尝试给"统计先验"引入结构先验，但在本数据上都没有带来收益。
运行：python extra_experiments.py
输出：extra_results.json
"""
import json
from pathlib import Path

import numpy as np

from data_utils import build_labels, load_dataset, split_ids
from metrics import f1_at_5
from models import ConditionalPrior

ROOT = Path(__file__).resolve().parent


def main():
    data = load_dataset()
    train_ids, val_ids = split_ids(data['train_ids'], 0.1, 2026)
    truth = build_labels(val_ids, data['labels'], len(data['herbs']))
    prior = ConditionalPrior(3.0).fit([data['features'][uid] for uid in train_ids],
                                      [data['labels'][uid] for uid in train_ids],
                                      len(data['symptoms']), len(data['herbs']))

    matrix = np.zeros((len(val_ids), len(data['symptoms'])), dtype=np.float32)
    for row, uid in enumerate(val_ids):
        matrix[row, data['features'][uid]] = 1.0
    base = prior.score(matrix)
    result = {'prior': float(f1_at_5(base, truth)), 'graph_propagation': [], 'low_rank': []}

    # 药—药共现图传播：s <- s + λ·Â·s
    co = np.zeros((len(data['herbs']), len(data['herbs'])), dtype=np.float64)
    for uid in train_ids:
        items = sorted(data['labels'][uid])
        for left in items:
            for right in items:
                if left != right:
                    co[left, right] += 1.0
    co_norm = co / (np.linalg.norm(co, axis=1, keepdims=True) + 1e-9)
    for lam in (0.05, 0.1, 0.2, 0.3, 0.5):
        score = base + lam * (base @ co_norm)
        result['graph_propagation'].append({'lambda': lam, 'f1_at_5': float(f1_at_5(score, truth))})

    # 低秩截断：P ≈ U_k Σ_k V_k^T
    table = prior.counts / (prior.row_total[:, None] + prior.alpha)
    u, s, vt = np.linalg.svd(table, full_matrices=False)
    for k in (10, 20, 40, 80, 160, 320):
        approx = (u[:, :k] * s[:k]) @ vt[:k]
        for lam in (0.2, 0.5, 1.0):
            score = (1 - lam) * base + lam * (matrix @ approx / np.maximum(matrix.sum(1, keepdims=True), 1))
            result['low_rank'].append({'k': k, 'lambda': lam, 'f1_at_5': float(f1_at_5(score, truth))})

    best_graph = max(result['graph_propagation'], key=lambda item: item['f1_at_5'])
    best_low = max(result['low_rank'], key=lambda item: item['f1_at_5'])
    result['summary'] = {'best_graph': best_graph, 'best_low_rank': best_low}
    (ROOT / 'extra_results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print('先验 = %.5f' % result['prior'])
    print('药—药图传播最优：lambda=%.2f -> %.5f' % (best_graph['lambda'], best_graph['f1_at_5']))
    print('低秩截断最优：k=%d, lambda=%.1f -> %.5f' % (best_low['k'], best_low['lambda'], best_low['f1_at_5']))


if __name__ == '__main__':
    main()
