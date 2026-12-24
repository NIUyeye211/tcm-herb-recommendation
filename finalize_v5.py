"""v5 汇总：重建得分为 0.191 的 v3 配方（3 个 T0 种子 + 1 个 T_ld 种子），
并额外给出几个可选候选（热度混合、不同知识先验权重）供线上 A/B。

输出：
  submission.csv                  主提交（v3 配方 + 知识先验 β=0.03）
  candidate_pop005.csv            集成打分 + 0.05·标准化 log(热度)
  candidate_pop015.csv            集成打分 + 0.15·标准化 log(热度)
  candidate_beta0.csv             集成打分（不含知识先验）
"""
import csv
import json
from pathlib import Path

import numpy as np

from data_utils import load_dataset
from metrics import top_k

ROOT = Path(__file__).resolve().parent
MEMBERS = ['_v4_full_t0_s0.npz', '_v4_full_t0_s1.npz', '_v4_full_t0_s2.npz', '_v4_full_ld_s0.npz']


def z(scores):
    return (scores - scores.mean(axis=1, keepdims=True)) / (scores.std(axis=1, keepdims=True) + 1e-9)


def write(path, data, scores):
    ranked = top_k(scores, 5)
    with (ROOT / path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['user_id', 'item_ids'])
        for row, uid in enumerate(data['test_ids']):
            writer.writerow([uid, json.dumps([int(i) for i in ranked[row]], separators=(',', ':'))])
    print('wrote', path)


def main():
    data = load_dataset()
    scores = []
    for name in MEMBERS:
        out = np.load(ROOT / name)
        if out['ids'].tolist() != data['test_ids']:
            raise ValueError('%s 顺序不一致' % name)
        scores.append(out['plain'])
    ens = sum(scores) / len(scores)

    know = np.load(ROOT / 'knowledge.npz')
    test_matrix = np.zeros((len(data['test_ids']), len(data['symptoms'])), dtype=np.float32)
    for row, uid in enumerate(data['test_ids']):
        test_matrix[row, data['features'][uid]] = 1.0
    prior = test_matrix @ know['symptom_herb_prior'] / np.maximum(test_matrix.sum(axis=1, keepdims=True), 1)

    zen = z(ens)
    write('submission.csv', data, 0.97 * zen + 0.03 * z(prior))
    write('candidate_beta0.csv', data, zen)

    # 训练集热度
    freq = np.zeros(len(data['herbs']), dtype=np.float64)
    for uid in data['train_ids']:
        for item in data['labels'][uid]:
            freq[item] += 1.0
    lf = np.log(freq + 1.0)
    lf = (lf - lf.mean()) / lf.std()
    write('candidate_pop005.csv', data, zen + 0.05 * lf[None, :])
    write('candidate_pop015.csv', data, zen + 0.15 * lf[None, :])

    summary = {'members': MEMBERS, 'knowledge_beta': 0.03,
               'candidates': ['submission.csv', 'candidate_beta0.csv', 'candidate_pop005.csv', 'candidate_pop015.csv']}
    (ROOT / 'summary_v5.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
