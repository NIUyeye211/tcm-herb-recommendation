
import csv, ast, collections
import numpy as np
from data_utils import load_dataset
data = load_dataset()
rows = list(csv.reader(open('external_kdhr/data_prescript_1195.csv', encoding='utf-8')))[1:]
ks = [ast.literal_eval(r[0]) for r in rows]; kh = [ast.literal_eval(r[1]) for r in rows]
kc = np.bincount([x for s in ks for x in s], minlength=390).astype(np.int64)
allids = data['train_ids'] + data['test_ids']
oc = np.bincount([x for u in allids for x in data['features'][u]], minlength=390).astype(np.int64)
print('sorted equal?', np.array_equal(np.sort(kc), np.sort(oc)))
print('kc sum', kc.sum(), 'oc', oc.sum())
a = np.sort(kc); b = np.sort(oc)
print(a[:20], b[:20]); print(a[-20:], b[-20:])
print('diff max', np.abs(a-b).max())
# value multiplicities
ca = collections.Counter(kc.tolist()); cb = collections.Counter(oc.tolist())
print('multiset equal', ca==cb, 'unique values', len(ca), 'tied groups', sum(1 for v in ca.values() if v>1))
