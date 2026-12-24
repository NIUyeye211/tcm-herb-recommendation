
import csv, ast, collections, pickle
import numpy as np
from data_utils import load_dataset
data = load_dataset()
rows = list(csv.reader(open('external_kdhr/data_prescript_1195.csv', encoding='utf-8')))[1:]
ks = [ast.literal_eval(r[0]) for r in rows]
our_sets = [set(data['features'][u]) for u in data['train_ids'] + data['test_ids']]
ns=390
kco = np.zeros((ns,ns), np.int32)
for s in ks:
    for i in s: kco[i, list(s)] += 1
oco = np.zeros((ns,ns), np.int32)
for s in our_sets:
    for i in s: oco[i, list(s)] += 1
sigma = pickle.load(open('_sigma_partial.pkl','rb'))
mk = sorted(sigma)
rem = [k for k in range(ns) if k not in sigma]
print('remaining counts', np.diag(kco)[rem].tolist())
for k in rem[:15]:
    cands=[j for j in range(ns) if j not in sigma.values() and oco[j,j]==kco[k,k]]
    good=[j for j in cands if np.array_equal(oco[j,[sigma[m] for m in mk]], kco[k,mk])]
    print('kd',k,'cnt',kco[k,k],'cands',len(cands),'exact-profile-matches',len(good))
