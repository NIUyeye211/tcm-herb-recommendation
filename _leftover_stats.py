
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

leftover_stats = collections.Counter()
bad = 0
for sm, us in our_by_sm.items():
    tr = [u for u in us if u in data['labels']]
    tst = [u for u in us if u not in data['labels']]
    counter = collections.Counter(frozenset(int(x) for x in data['labels'][u]) for u in tr)
    left = []
    for i in kd_by_sm[sm]:
        if all(h in assigned for h in kh[i]):
            H = frozenset(assigned[h] for h in kh[i])
            if counter[H] > 0: counter[H] -= 1
            else: left.append(i)
        else: left.append(i)
    if tst:
        leftover_stats[len(left) - len(tst)] += 1
        if len(left) != len(tst): bad += 1
print('leftover - test count distribution:', leftover_stats.most_common(10))
print('bad groups', bad)
