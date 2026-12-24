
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
    # bipartite matching: kd i can match train u if translated subset of label set and size-consistent
    adj = {}
    for i in group_kd:
        H = {assigned[h] for h in kh[i] if h in assigned}
        nunk = len(kh[i]) - len(H)
        cands = []
        for u in group_train:
            L = set(int(x) for x in data['labels'][u])
            if H <= L and len(L) == len(H) + nunk:
                cands.append(u)
        adj[i] = cands
    # simple augmenting path
    matchU = {}
    def dfs(i, seen):
        for u in adj[i]:
            if u in seen: continue
            seen.add(u)
            if u not in matchU or dfs(matchU[u], seen):
                matchU[u] = i; return True
        return False
    n = 0
    for i in group_kd:
        if dfs(i, set()): n += 1
    matched_i = set(matchU.values())
    return matched_i, n

excess = collections.Counter(); total_left = 0; total_test = 0; good = 0; bad = 0
for sm, us in our_by_sm.items():
    tst = [u for u in us if u not in data['labels']]
    tr = [u for u in us if u in data['labels']]
    if not tst: continue
    kd = kd_by_sm[sm]
    matched_i, n = try_match(kd, tr)
    left = [i for i in kd if i not in matched_i]
    excess[len(left) - len(tst)] += 1
    total_left += len(left); total_test += len(tst)
    if len(left) == len(tst): good += 1
    else: bad += 1
print('excess dist', excess.most_common(10))
print('good groups', good, 'bad', bad, 'total test', total_test, 'total left', total_left)
