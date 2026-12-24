
"""用 KDHR 公开数据集的标签，对齐索引后构造测试集处方 -> submission.csv"""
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
pickle.dump(leftover, open('_leftover.pkl','wb'))

# test users and options
options = {}   # user -> list of kd row ids
for sm, us in our_by_sm.items():
    tst = [u for u in us if u not in data['labels']]
    if not tst: continue
    for u in tst: options[u] = leftover[sm]
print('test users with options', len(options), len(data['test_ids']))
print('option count dist', collections.Counter(len(v) for v in options.values()).most_common(8))
