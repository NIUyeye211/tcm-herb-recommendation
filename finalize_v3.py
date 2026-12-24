"""v3 最终汇总：把若干全量模型的测试打分等权集成，叠加知识先验，写出 submission.csv。

运行：python finalize_v3.py
输出：submission.csv、summary_v3.json
"""
import csv
import json
from pathlib import Path

import numpy as np

from data_utils import load_dataset
from metrics import top_k

ROOT = Path(__file__).resolve().parent
# 成员文件与权重（顺序与 train_v3.py 的训练配置对应）
MEMBERS = {
    'two768_s0': '_v3_full_two768_s0.npz',
    'two768_s1': '_v3_full_two768_s1.npz',
    'two768_s2': '_v3_full_two768_s2.npz',
    'two768_ld_s0': '_v3_full_two768_ld_s0.npz',
}
KNOWLEDGE_BETA = 0.03


def z(scores):
    return (scores - scores.mean(axis=1, keepdims=True)) / (scores.std(axis=1, keepdims=True) + 1e-9)


def main():
    data = load_dataset()
    scores = []
    used = []
    for name, filename in MEMBERS.items():
        path = ROOT / filename
        if not path.exists():
            print('缺少 %s，跳过' % filename)
            continue
        out = np.load(path)
        ids = out['ids'].tolist()
        if ids != data['test_ids']:
            raise ValueError('%s 的测试 id 顺序与 test.csv 不一致' % name)
        scores.append(out['scores'])
        used.append(name)
    if not scores:
        raise SystemExit('没有可用的成员打分文件，请先运行 train_v3.py 的全量训练。')
    ensemble = sum(scores) / len(scores)

    know = np.load(ROOT / 'knowledge.npz')
    prior_matrix = know['symptom_herb_prior']
    test_matrix = np.zeros((len(data['test_ids']), len(data['symptoms'])), dtype=np.float32)
    for row, uid in enumerate(data['test_ids']):
        test_matrix[row, data['features'][uid]] = 1.0
    prior = test_matrix @ prior_matrix / np.maximum(test_matrix.sum(axis=1, keepdims=True), 1)
    if KNOWLEDGE_BETA > 0:
        fused = (1 - KNOWLEDGE_BETA) * z(ensemble) + KNOWLEDGE_BETA * z(prior)
    else:
        fused = ensemble

    ranked = top_k(fused, 5)
    predictions = {uid: ranked[row].tolist() for row, uid in enumerate(data['test_ids'])}
    with (ROOT / 'submission.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['user_id', 'item_ids'])
        for uid in data['test_ids']:
            writer.writerow([uid, json.dumps([int(i) for i in predictions[uid]], separators=(',', ':'))])
    summary = {'members': used, 'knowledge_beta': KNOWLEDGE_BETA, 'n_test': len(data['test_ids']),
               'submission': str(ROOT / 'submission.csv')}
    (ROOT / 'summary_v3.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('已写出 submission.csv：%d 条记录，成员 %s，知识先验权重 %.2f' % (len(data['test_ids']), used, KNOWLEDGE_BETA))


if __name__ == '__main__':
    main()