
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
allids = data['train_ids'] + data['test_ids']

our_by_sm = collections.defaultdict(list)
for u in allids:
    sm = frozenset(x for x in data['features'][u] if x in mapped_targets)
    our_by_sm[sm].append(u)
kd_by_sm = collections.defaultdict(list)
for i, s in enumerate(ks):
    sm = frozenset(sigma[k] for k in s if k in sigma)
    kd_by_sm[sm].append(i)

print('groups', len(our_by_sm), len(kd_by_sm), 'equal keys', set(our_by_sm)==set(kd_by_sm))

# classify test users by group
cnt_unique = 0; cnt_amb = 0; cnt_nokd = 0
amb_groups = []
for sm, us in our_by_sm.items():
    tst = [u for u in us if u not in data['labels']]
    if not tst: continue
    tr = [u for u in us if u in data['labels']]
    kdl = kd_by_sm[sm]
    if len(tst) == 1 and len(kdl) == len(us):
        cnt_unique += 1
    else:
        cnt_amb += 1
print('test groups unique-record:', cnt_unique, 'ambiguous groups:', cnt_amb)
from collections import Counter
print(Counter(len([u for u in us if u not in data['labels']]) for us in our_by_sm.values() if any(u not in data['labels'] for u in us)).most_common(10))
