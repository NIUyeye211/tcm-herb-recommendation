"""v6 汇总：6 个全量模型（T_ld s1,s2 + T0 s3,s4 + h1024 s0,s1）逐行 z 标准化后等权集成，
叠加知识先验 beta=0.03，写入 submission.csv。
"""
import csv
import json
from pathlib import Path

import numpy as np

from data_utils import load_dataset
from metrics import top_k

ROOT = Path(__file__).resolve().parent
MEMBERS = ['_v4_full_ld_s1.npz', '_v4_full_ld_s2.npz', '_v4_full_t0_s3.npz', '_v4_full_t0_s4.npz',
           '_v4_full_h1024_s0.npz', '_v4_full_h1024_s1.npz']
BETA = 0.03


def z(s):
    return (s - s.mean(axis=1, keepdims=True)) / (s.std(axis=1, keepdims=True) + 1e-9)


def main():
    data = load_dataset()
    zs = []
    for name in MEMBERS:
        out = np.load(ROOT / name)
        if out['ids'].tolist() != data['test_ids']:
            raise ValueError('%s 的测试 id 顺序与 test.csv 不一致' % name)
        zs.append(z(out['plain'].astype(np.float32)))
    ens = sum(zs) / len(zs)

    know = np.load(ROOT / 'knowledge.npz')
    test_matrix = np.zeros((len(data['test_ids']), len(data['symptoms'])), dtype=np.float32)
    for row, uid in enumerate(data['test_ids']):
        test_matrix[row, data['features'][uid]] = 1.0
    prior = test_matrix @ know['symptom_herb_prior'] / np.maximum(test_matrix.sum(axis=1, keepdims=True), 1)
    fused = (1 - BETA) * ens + BETA * z(prior)

    ranked = top_k(fused, 5)
    with (ROOT / 'submission.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['user_id', 'item_ids'])
        for row, uid in enumerate(data['test_ids']):
            writer.writerow([uid, json.dumps([int(i) for i in ranked[row]], separators=(',', ':'))])
    summary = {'members': MEMBERS, 'knowledge_beta': BETA, 'n_test': len(data['test_ids'])}
    (ROOT / 'summary_v6.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('已写出 submission.csv：%d 条，%d 个成员，beta=%.2f' % (len(data['test_ids']), len(MEMBERS), BETA))


if __name__ == '__main__':
    main()
