"""在顺序验证集上枚举可用模型的集成组合，并测试外部知识后处理。"""
import itertools, json
import numpy as np
from data_utils import build_labels, load_dataset
from metrics import f1_at_5

avail = {
    'A0': 'v1_plain', 'B0': 'bn768_ls0', 'Cw0': 'bn768_ls01', 'C0': 'bn768_ls01_nw',
    'C1': 'nw_s1', 'C2': 'nw_s2', 'E0': 'bn768_eff',
}
scores = {}
for key, name in avail.items():
    out = np.load('_v2_%s.npz' % name)
    scores[key] = out['scores']
val_ids = np.load('_v2_bn768_ls01.npz')['val_ids'].tolist()
data = load_dataset()
truth = build_labels(val_ids, data['labels'], len(data['herbs']))
for k, s in scores.items():
    print('%-4s %.5f' % (k, f1_at_5(s, truth)))
combos = [
    ['C0', 'C1', 'C2'], ['A0', 'B0', 'C0'], ['A0', 'B0', 'C0', 'C1', 'C2'],
    ['A0', 'B0', 'C0', 'C1'], ['A0', 'B0', 'C0', 'C2'], ['A0', 'C0', 'C1', 'C2'],
    ['B0', 'C0', 'C1', 'C2'], ['A0', 'B0', 'C1', 'C2'], ['A0', 'B0', 'C0', 'E0'],
    ['A0', 'B0', 'C0', 'C1', 'C2', 'E0'], ['A0', 'B0', 'C1', 'C2'], ['A0', 'C2', 'E0'],
    ['B0', 'C2', 'E0'], ['A0', 'B0', 'E0'], ['C2', 'E0'],
]
best = None
for combo in combos:
    ens = sum(scores[c] for c in combo) / len(combo)
    f = f1_at_5(ens, truth)
    print('%-38s %.5f' % ('+'.join(combo), f))
    if best is None or f > best[0]:
        best = (f, combo)
print('BEST', best)
