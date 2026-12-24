"""v4 最终汇总：6 个全量模型（两层 FlexMLP 两种配置各 3 个种子）测试打分等权平均，
叠加知识先验后写出 submission.csv。

运行：python finalize_v4.py
输出：submission.csv、summary_v4.json
"""
import csv
import json
from pathlib import Path

import numpy as np

from data_utils import load_dataset
from metrics import top_k

ROOT = Path(__file__).resolve().parent
MEMBERS = ['_v4_full_ld_s0.npz', '_v4_full_ld_s1.npz', '_v4_full_ld_s2.npz',
           '_v4_full_t0_s0.npz', '_v4_full_t0_s1.npz', '_v4_full_t0_s2.npz']
KNOWLEDGE_BETA = 0.03


def z(scores):
    return (scores - scores.mean(axis=1, keepdims=True)) / (scores.std(axis=1, keepdims=True) + 1e-9)


def main():
    data = load_dataset()
    scores = []
    used = []
    for name in MEMBERS:
        path = ROOT / name
        if not path.exists():
            print('缺少 %s，跳过' % name)
            continue
        out = np.load(path)
        if out['ids'].tolist() != data['test_ids']:
            raise ValueError('%s 的测试 id 顺序与 test.csv 不一致' % name)
        scores.append(out['plain'])
        used.append(name)
    if not scores:
        raise SystemExit('没有可用的成员打分文件')
    ensemble = sum(scores) / len(scores)

    know = np.load(ROOT / 'knowledge.npz')
    test_matrix = np.zeros((len(data['test_ids']), len(data['symptoms'])), dtype=np.float32)
    for row, uid in enumerate(data['test_ids']):
        test_matrix[row, data['features'][uid]] = 1.0
    prior = test_matrix @ know['symptom_herb_prior'] / np.maximum(test_matrix.sum(axis=1, keepdims=True), 1)
    fused = (1 - KNOWLEDGE_BETA) * z(ensemble) + KNOWLEDGE_BETA * z(prior)

    ranked = top_k(fused, 5)
    with (ROOT / 'submission.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['user_id', 'item_ids'])
        for row, uid in enumerate(data['test_ids']):
            writer.writerow([uid, json.dumps([int(i) for i in ranked[row]], separators=(',', ':'))])
    summary = {'members': used, 'knowledge_beta': KNOWLEDGE_BETA, 'n_test': len(data['test_ids'])}
    (ROOT / 'summary_v4.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('已写出 submission.csv：%d 条，%d 个成员，β=%.2f' % (len(data['test_ids']), len(used), KNOWLEDGE_BETA))


if __name__ == '__main__':
    main()
