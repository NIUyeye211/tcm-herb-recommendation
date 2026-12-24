
import csv, ast, collections, pickle
import numpy as np
from data_utils import load_dataset
data = load_dataset()
rows = list(csv.reader(open('external_kdhr/data_prescript_1195.csv', encoding='utf-8')))[1:]
ks = [ast.literal_eval(r[0]) for r in rows]
kh = [set(x-390 for x in ast.literal_eval(r[1])) for r in rows]
sigma = pickle.load(open('_sigma_partial.pkl','rb'))
mapped_targets = set(sigma.values())
allids = data['train_ids'] + data['test_ids']
our_by_set = collections.defaultdict(list)
for u in allids:
    our_by_set[frozenset(x for x in data['features'][u] if x in mapped_targets)].append(u)

pairs_train = []; pairs_unknown = 0; nmatch_train = 0
for i, s in enumerate(ks):
    sm = frozenset(sigma[k] for k in s if k in sigma)
    if len(sm) != len(s): continue
    us = our_by_set.get(sm, [])
    if len(us) != 1: continue
    u = us[0]
    if u in data['labels']:
        pairs_train.append((i,u))
    else: pairs_unknown += 1
print('uniquely matched rows -> our train:', len(pairs_train), 'test:', pairs_unknown)

# use these pairs to derive herb mapping constraints
eq = collections.defaultdict(set)   # kd local herb -> candidate our herbs
conflict = 0
for i,u in pairs_train:
    A = kh[i]; B = set(int(x) for x in data['labels'][u])
    if len(A) != len(B): conflict += 1; continue
    for a in A:
        if a in eq: eq[a] &= B
        else: eq[a] = set(B)
print('conflict', conflict, 'kd herbs touched', len(eq))
# propagate sizes
for a in list(eq)[:10]: print(a, len(eq[a]), sorted(eq[a])[:20])
cnt = collections.Counter(len(v) for v in eq.values())
print('candidate set sizes', cnt.most_common(10))
pickle.dump({k:set(v) for k,v in eq.items()}, open('_herb_eq.pkl','wb'))