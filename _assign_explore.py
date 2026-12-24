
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

def try_match(group_kd, group_train):
    adj = {}
    for i in group_kd:
        H = {assigned[h] for h in kh[i] if h in assigned}
        nunk = len(kh[i]) - len(H)
        adj[i] = [u for u in group_train if H <= set(int(x) for x in data['labels'][u]) and len(data['labels'][u]) == len(H) + nunk]
    matchU = {}
    def dfs(i, seen):
        for u in adj[i]:
            if u in seen: continue
            seen.add(u)
            if u not in matchU or dfs(matchU[u], seen):
                matchU[u] = i; return True
        return False
    for i in group_kd: dfs(i, set())
    return set(matchU.values())

leftover = {}
for sm, us in our_by_sm.items():
    tst = [u for u in us if u not in data['labels']]
    if not tst: continue
    tr = [u for u in us if u in data['labels']]
    kd = kd_by_sm[sm]
    mi = try_match(kd, tr)
    leftover[sm] = [i for i in kd if i not in mi]

# stats
k1 = sum(1 for sm,l in leftover.items() if len(l)==1)
sets_ident = 0; diff = 0; users_ident = 0; users_diff = 0
for sm,l in leftover.items():
    if len(l)<=1: continue
    sets = [frozenset(assigned[h] for h in kh[i] if h in assigned) for i in l]
    if len(set(sets)) == 1: sets_ident += 1; users_ident += len(l)
    else: diff += 1; users_diff += len(l)
print('groups k=1:', k1, 'multi-groups identical sets:', sets_ident, 'users', users_ident, '; differing groups', diff, 'users', users_diff)
# how many leftover rows involuntarily partial
part = sum(1 for l in leftover.values() for i in l if any(h not in assigned for h in kh[i]))
print('partial leftovers', part, 'of', sum(len(l) for l in leftover.values()))
# the one bad group
for sm,l in leftover.items():
    if len(l)!=len([u for u in our_by_sm[sm] if u not in data['labels']]):
        print('bad group size test', len([u for u in our_by_sm[sm] if u not in data['labels']]), 'left', len(l), 'setsizes', [len(kh[i]) for i in l])
