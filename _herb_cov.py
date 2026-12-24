
import csv, ast, collections, pickle
import numpy as np
from data_utils import load_dataset
data = load_dataset()
rows = list(csv.reader(open('external_kdhr/data_prescript_1195.csv', encoding='utf-8')))[1:]
ks = [ast.literal_eval(r[0]) for r in rows]
kh = [set(x-390 for x in ast.literal_eval(r[1])) for r in rows]
sigma = pickle.load(open('_sigma_partial.pkl','rb'))
assigned, rem = pickle.load(open('_herb_map_progress.pkl','rb'))
mapped_targets = set(sigma.values())
our_by_set = collections.defaultdict(list)
for u in data['train_ids'] + data['test_ids']:
    our_by_set[frozenset(x for x in data['features'][u] if x in mapped_targets)].append(u)

full = 0; part = 0; test_matched = 0
hsizes = []
for i, s in enumerate(ks):
    sm = frozenset(sigma[k] for k in s if k in sigma)
    if len(sm) != len(s): continue
    us = our_by_set.get(sm, [])
    if len(us) != 1: continue
    u = us[0]
    if u in data['labels']: continue
    test_matched += 1
    hk = kh[i]
    cov = sum(1 for x in hk if x in assigned)
    if cov == len(hk): full += 1
    else: part += 1
    hsizes.append((len(hk), cov))
print('test matched', test_matched, 'fully mapped herbs', full, 'partial', part)
print('avg herb size', np.mean([a for a,b in hsizes]), 'avg covered', np.mean([b for a,b in hsizes]))
# coverage overall for test records
allh = [x for s in ks for x in s]
print('herb occurrences covered by assigned', np.mean([x in assigned for x in allh]))
