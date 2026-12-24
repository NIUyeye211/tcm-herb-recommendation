"""v2 最终汇总：把 6 个全量模型的测试打分做等权集成，叠加外部功效知识先验，写出提交文件。

运行：python finalize_v2.py
输出：submission.csv、summary_v2.json
"""
import csv
import json
from pathlib import Path

import numpy as np

from data_utils import load_dataset
from metrics import top_k

ROOT = Path(__file__).resolve().parent
MEMBERS = ['A_s0', 'B_s0', 'C_s0', 'C_s1', 'C_s2', 'C_s0_eff']
FILES = {
    'A_s0': '_v2_full_A_s0.npz',
    'B_s0': '_v2_full_B_s0.npz',
    'C_s0': '_v2_full_C_s0.npz',
    'C_s1': '_v2_full_C_s1.npz',
    'C_s2': '_v2_full_C_s2.npz',
    'C_s0_eff': '_v2_full_C_s0_eff.npz',
}
KNOWLEDGE_BETA = 0.03


def z(scores):
    return (scores - scores.mean(axis=1, keepdims=True)) / (scores.std(axis=1, keepdims=True) + 1e-9)


def main():
    data = load_dataset()
    scores = []
    for name in MEMBERS:
        path = ROOT / FILES[name]
        if not path.exists():
            raise FileNotFoundError(
                '缺少成员打分文件 %s；请先按 README 的命令用 train_v2.py --split full 训练 6 个成员。' % path.name)
        out = np.load(path)
        ids = out['ids'].tolist()
        if ids != data['test_ids']:
            raise ValueError('%s 的测试 id 顺序与 test.csv 不一致' % name)
        scores.append(out['scores'])
    ensemble = sum(scores) / len(scores)

    # 外部功效知识先验：症状名与功效词条匹配得到的 0/1 关联矩阵，按症状平均
    know = np.load(ROOT / 'knowledge.npz')
    prior_matrix = know['symptom_herb_prior']
    test_matrix = np.zeros((len(data['test_ids']), len(data['symptoms'])), dtype=np.float32)
    for row, uid in enumerate(data['test_ids']):
        test_matrix[row, data['features'][uid]] = 1.0
    prior = test_matrix @ prior_matrix / np.maximum(test_matrix.sum(axis=1, keepdims=True), 1)
    fused = (1 - KNOWLEDGE_BETA) * z(ensemble) + KNOWLEDGE_BETA * z(prior)

    ranked = top_k(fused, 5)
    predictions = {uid: ranked[row].tolist() for row, uid in enumerate(data['test_ids'])}
    with (ROOT / 'submission.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['user_id', 'item_ids'])
        for uid in data['test_ids']:
            writer.writerow([uid, json.dumps([int(i) for i in predictions[uid]], separators=(',', ':'))])
    summary = {
        'members': MEMBERS,
        'member_files': [FILES[m] for m in MEMBERS],
        'knowledge_beta': KNOWLEDGE_BETA,
        'n_test': len(data['test_ids']),
        'submission': str(ROOT / 'submission.csv'),
    }
    (ROOT / 'summary_v2.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('已写出 submission.csv：%d 条记录，%d 个集成成员，知识先验权重 %.2f' % (
        len(data['test_ids']), len(MEMBERS), KNOWLEDGE_BETA))


if __name__ == '__main__':
    main()
