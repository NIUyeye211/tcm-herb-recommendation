"""在顺序验证集上评估：多模型集成 + 外部知识（功效平滑 / 知识先验）。"""
import itertools
import json

import numpy as np

from data_utils import build_labels, load_dataset
from metrics import f1_at_5


def z(scores):
    return (scores - scores.mean(axis=1, keepdims=True)) / (scores.std(axis=1, keepdims=True) + 1e-9)


data = load_dataset()
vals = {}
for name in ['v1_plain', 'bn768_ls0', 'bn768_ls01', 'bn768_ls01_nw']:
    try:
        out = np.load('_v2_%s.npz' % name)
    except Exception as e:
        print('skip', name, e)
        continue
    vals[name] = out['scores']
val_ids = np.load('_v2_bn768_ls01.npz')['val_ids'].tolist()
truth = build_labels(val_ids, data['labels'], len(data['herbs']))

know = np.load('knowledge.npz')
herb_tfidf = know['herb_tfidf']
symptom_prior = know['symptom_herb_prior']
sim = herb_tfidf @ herb_tfidf.T
np.fill_diagonal(sim, 0.0)
sim = np.maximum(sim, 0.0)
k = 20
threshold = np.partition(sim, -k, axis=1)[:, -k][:, None]
sim = np.where(sim >= threshold, sim, 0.0)
sim = sim / (sim.sum(axis=1, keepdims=True) + 1e-9)

matrix = np.zeros((len(val_ids), len(data['symptoms'])), dtype=np.float32)
for row, uid in enumerate(val_ids):
    matrix[row, data['features'][uid]] = 1.0
prior = matrix @ symptom_prior / np.maximum(matrix.sum(axis=1, keepdims=True), 1)

def evaluate(scores, label):
    f = f1_at_5(scores, truth)
    print('%-46s %.5f' % (label, f), flush=True)
    return f

for name, s in vals.items():
    evaluate(s, name)

best = None
for r in (2, 3, 4):
    for combo in itertools.combinations(vals, r):
        ens = sum(vals[c] for c in combo) / len(combo)
        f = evaluate(ens, 'ENS ' + '+'.join(combo))
        if best is None or f > best[0]:
            best = (f, combo)
print('best ensemble', best[1], best[0])
ens = sum(vals[c] for c in best[1]) / len(best[1])
ze, zp = z(ens), z(prior)
res = {}
for lam in (0.0, 0.02, 0.05, 0.08, 0.1, 0.15):
    base = ens + lam * (ens @ sim)
    for beta in (0.0, 0.03, 0.05, 0.08, 0.1, 0.15):
        s = (1 - beta) * z(base) + beta * zp
        f = evaluate(s, 'lam=%.2f beta=%.2f' % (lam, beta))
        res[(lam, beta)] = f
