"""在已保存的验证集打分上测试外部知识（中药功效）能否带来增益。"""
import json
import sys

import numpy as np

from data_utils import build_labels, load_dataset
from metrics import f1_at_5


def zscore(scores):
    return (scores - scores.mean(axis=1, keepdims=True)) / (scores.std(axis=1, keepdims=True) + 1e-9)


def main():
    names = sys.argv[1:] or ['bn768_ls01']
    data = load_dataset()
    know = np.load('knowledge.npz')
    herb_tfidf = know['herb_tfidf']
    symptom_prior = know['symptom_herb_prior']
    sim = herb_tfidf @ herb_tfidf.T
    np.fill_diagonal(sim, 0.0)
    sim = np.maximum(sim, 0.0)
    # 只保留每个中药最相似的 top-20 邻居并做行归一化
    k = 20
    if sim.shape[0] > k:
        threshold = np.partition(sim, -k, axis=1)[:, -k][:, None]
        sim = np.where(sim >= threshold, sim, 0.0)
    sim_norm = sim / (sim.sum(axis=1, keepdims=True) + 1e-9)

    for name in names:
        out = np.load('_v2_%s.npz' % name)
        scores = out['scores']
        val_ids = out['val_ids'].tolist()
        truth = build_labels(val_ids, data['labels'], len(data['herbs']))
        base = f1_at_5(scores, truth)
        print('=== %s  base=%.5f ===' % (name, base))
        results = {'base': base, 'smoothing': [], 'prior_blend': []}
        for lam in (0.02, 0.05, 0.1, 0.2, 0.3):
            s = scores + lam * (scores @ sim_norm)
            f = f1_at_5(s, truth)
            results['smoothing'].append({'lambda': lam, 'f1': f})
            print('  effect-smoothing lam=%.2f  %.5f' % (lam, f))
        # 知识先验：症状—功效词条匹配得到的 0/1 关联
        val_matrix = np.zeros((len(val_ids), len(data['symptoms'])), dtype=np.float32)
        for row, uid in enumerate(val_ids):
            val_matrix[row, data['features'][uid]] = 1.0
        prior = val_matrix @ symptom_prior / np.maximum(val_matrix.sum(axis=1, keepdims=True), 1)
        zs, zp = zscore(scores), zscore(prior)
        for beta in (0.05, 0.1, 0.2, 0.3):
            f = f1_at_5((1 - beta) * zs + beta * zp, truth)
            results['prior_blend'].append({'beta': beta, 'f1': f})
            print('  knowledge-prior blend beta=%.2f  %.5f' % (beta, f))
        json.dump(results, open('_v2_know_%s.json' % name, 'w'), indent=1)


if __name__ == '__main__':
    main()
