
import csv, ast, collections, pickle
import numpy as np
from data_utils import load_dataset
data = load_dataset()
rows = list(csv.reader(open('external_kdhr/data_prescript_1195.csv', encoding='utf-8')))[1:]
ks = [ast.literal_eval(r[0]) for r in rows]
sigma = pickle.load(open('_sigma_partial.pkl','rb'))
mapped_targets = set(sigma.values())
allids = data['train_ids'] + data['test_ids']
kcnt = collections.Counter(frozenset(sigma[k] for k in s if k in sigma) for s in ks)
ocnt = collections.Counter(frozenset(x for x in data['features'][u] if x in mapped_targets) for u in allids)
print('multiset equal:', kcnt == ocnt, 'kd distinct', len(kcnt), 'our distinct', len(ocnt))
if kcnt != ocnt:
    d1 = kcnt - ocnt; d2 = ocnt - kcnt
    print('kd-only', sum(d1.values()), 'our-only', sum(d2.values()))
    for k in list(d1)[:5]: print('kd-only ex', sorted(k), d1[k])
    for k in list(d2)[:5]: print('our-only ex', sorted(k), d2[k])
# how many test records contain unmapped symptoms
bad = [u for u in data['test_ids'] if any(x not in mapped_targets for x in data['features'][u])]
print('test records with unmapped symptom:', len(bad), '/', len(data['test_ids']))
badtr = [u for u in data['train_ids'] if any(x not in mapped_targets for x in data['features'][u])]
print('train records with unmapped symptom:', len(badtr), '/', len(data['train_ids']))
