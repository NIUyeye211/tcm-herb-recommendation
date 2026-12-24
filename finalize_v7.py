"""v7 后处理 A/B：用重建的 v3 配方 4 成员打分，生成热度收缩 gamma 扫描候选。
同时把主 submission.csv 还原为线上 0.191 的 v3 配方版本。
"""
import csv
import json
from pathlib import Path

import numpy as np

from data_utils import load_dataset
from metrics import top_k

ROOT = Path(__file__).resolve().parent
MEMBERS = ['_v4_full_t0_s0.npz', '_v4_full_t0_s1.npz', '_v4_full_t0_s2.npz', '_v4_full_ld_s0.npz']
GAMMAS = [0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25]


def z(scores):
    return (scores - scores.mean(axis=1, keepdims=True)) / (scores.std(axis=1, keepdims=True) + 1e-9)


def write(path, data, scores):
    ranked = top_k(scores, 5)
    with (ROOT / path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['user_id', 'item_ids'])
        for row, uid in enumerate(data['test_ids']):
            writer.writerow([uid, json.dumps([int(i) for i in ranked[row]], separators=(',', ':'))])


def main():
    data = load_dataset()
    scores = []
    for name in MEMBERS:
        out = np.load(ROOT / name)
        if out['ids'].tolist() != data['test_ids']:
            raise ValueError(name)
        scores.append(out['plain'])
    ens = sum(scores) / len(scores)
    zen = z(ens)

    know = np.load(ROOT / 'knowledge.npz')
    test_matrix = np.zeros((len(data['test_ids']), len(data['symptoms'])), dtype=np.float32)
    for row, uid in enumerate(data['test_ids']):
        test_matrix[row, data['features'][uid]] = 1.0
    prior = test_matrix @ know['symptom_herb_prior'] / np.maximum(test_matrix.sum(axis=1, keepdims=True), 1)

    # 主提交：v3 配方 + 知识先验（线上 0.191 版）
    write('submission.csv', data, 0.97 * zen + 0.03 * z(prior))
    write('candidate_beta0.csv', data, zen)

    freq = np.zeros(len(data['herbs']), dtype=np.float64)
    for uid in data['train_ids']:
        for item in data['labels'][uid]:
            freq[item] += 1.0
    lf = np.log(freq + 1.0)
    lf = (lf - lf.mean()) / lf.std()
    for g in GAMMAS:
        write('candidate_pop%03d.csv' % round(g * 100), data, zen + g * lf[None, :])

    print('wrote submission.csv (v3 recipe) and gammas', GAMMAS)


if __name__ == '__main__':
    main()
