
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
for u in allids: our_by_sm[frozenset(x for x in data['features'][u] if x in mapped_targets)].append(u)
kd_by_sm = collections.defaultdict(list)
for i, s in enumerate(ks): kd_by_sm[frozenset(sigma[k] for k in s if k in sigma)].append(i)

sizes_equal = sum(1 for sm in our_by_sm if len(our_by_sm[sm]) == len(kd_by_sm[sm]))
print('groups size equal', sizes_equal, '/', len(our_by_sm))

full_trans = 0; part_trans = 0
for i in range(len(rows)):
    if all(h in assigned for h in kh[i]): full_trans += 1
    else: part_trans += 1
print('kd rows fully translatable', full_trans, 'partial', part_trans)

# how many train label sets equal translated kd sets
match_train = 0; unmatched = 0
for sm, us in our_by_sm.items():
    tr = [u for u in us if u in data['labels']]
    if not tr: continue
    counter = collections.Counter(frozenset(int(x) for x in data['labels'][u]) for u in tr)
    for i in kd_by_sm[sm]:
        if any(h not in assigned for h in kh[i]): continue
        H = frozenset(assigned[h] for h in kh[i])
        if counter[H] > 0:
            counter[H] -= 1; match_train += 1
        else: unmatched += 1
print('train matched kd rows', match_train, 'unmatched after consume', unmatched)
