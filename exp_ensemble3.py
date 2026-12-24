"""比较不同集成聚合方式（raw / z-score / rank）对顺序验证集的影响。"""
import numpy as np
from data_utils import build_labels, load_dataset
from metrics import f1_at_5

avail = {'A0': 'v1_plain', 'B0': 'bn768_ls0', 'C0': 'bn768_ls01_nw', 'C1': 'nw_s1', 'C2': 'nw_s2', 'E0': 'bn768_eff'}
scores = {k: np.load('_v2_%s.npz' % v)['scores'] for k, v in avail.items()}
val_ids = np.load('_v2_bn768_ls01.npz')['val_ids'].tolist()
data = load_dataset()
truth = build_labels(val_ids, data['labels'], len(data['herbs']))

def z(s): return (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)
def rank(s):
    order = np.argsort(np.argsort(s, axis=1), axis=1).astype(np.float32)
    return order / (s.shape[1] - 1)

combos = {
    'all6': ['A0','B0','C0','C1','C2','E0'],
    'A+B+C012': ['A0','B0','C0','C1','C2'],
    'A+B+C0': ['A0','B0','C0'],
    'C012+E': ['C0','C1','C2','E0'],
    'A+B+C012+E': ['A0','B0','C0','C1','C2','E0'],
    'ABC0E': ['A0','B0','C0','E0'],
}
for name, combo in combos.items():
    for agg, fn in [('raw', lambda s: s), ('z', z), ('rank', rank)]:
        ens = sum(fn(scores[c]) for c in combo) / len(combo)
        print('%-12s %-5s %.5f' % (name, agg, f1_at_5(ens, truth)))
