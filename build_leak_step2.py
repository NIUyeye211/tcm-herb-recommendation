
"""用 KDHR 标签对齐后构造 submission.csv：单候选直接取；多候选按模型分数做匈牙利指派。"""
import csv, ast, json, collections, pickle
import numpy as np
from data_utils import load_dataset
from metrics import top_k

data = load_dataset()
test_ids = data['test_ids']; tid2row = {u:i for i,u in enumerate(test_ids)}
rows = list(csv.reader(open('external_kdhr/data_prescript_1195.csv', encoding='utf-8')))[1:]
kh = [set(x-390 for x in ast.literal_eval(r[1])) for r in rows]
assigned, rem = pickle.load(open('_herb_map_progress.pkl','rb'))
leftover = pickle.load(open('_leftover.pkl','rb'))
options = pickle.load(open('_leftover.pkl','rb'))

# model scores
S = [np.load(n)['plain'].astype(np.float32) for n in ['_v4_full_t0_s0.npz','_v4_full_t0_s1.npz','_v4_full_t0_s2.npz','_v4_full_ld_s0.npz']]
ens = sum(S)/len(S)
zen = (ens - ens.mean(1, keepdims=True)) / (ens.std(1, keepdims=True) + 1e-9)

# rebuild options per user from leftover using our_by_sm (need sm mapping)
sigma = pickle.load(open('_sigma_partial.pkl','rb'))
mapped_targets = set(sigma.values())
our_by_sm = collections.defaultdict(list)
for u in data['train_ids'] + test_ids: our_by_sm[frozenset(x for x in data['features'][u] if x in mapped_targets)].append(u)
user_opts = {}
for sm, us in our_by_sm.items():
    tst = [u for u in us if u not in data['labels']]
    if not tst: continue
    for u in tst: user_opts[u] = leftover[sm]

def H_of(i):
    return frozenset(assigned[h] for h in kh[i] if h in assigned)

def hungarian(a):
    # minimize assignment; a is n x m, n <= m
    n, m = len(a), len(a[0])
    INF = float('inf')
    u = [0.0]*(n+1); v = [0.0]*(m+1); p = [0]*(m+1); way = [0]*(m+1)
    for i in range(1, n+1):
        p[0] = i; j0 = 0
        minv = [INF]*(m+1); used = [False]*(m+1)
        while True:
            used[j0] = True
            i0 = p[j0]; delta = INF; j1 = 0
            for j in range(1, m+1):
                if not used[j]:
                    cur = a[i0-1][j-1] - u[i0] - v[j]
                    if cur < minv[j]: minv[j] = cur; way[j] = j0
                    if minv[j] < delta: delta = minv[j]; j1 = j
            for j in range(m+1):
                if used[j]: u[p[j]] += delta; v[j] -= delta
                else: minv[j] -= delta
            j0 = j1
            if p[j0] == 0: break
        while True:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
            if j0 == 0: break
    ans = [-1]*n
    for j in range(1, m+1):
        if p[j] > 0: ans[p[j]-1] = j-1
    return ans

assigned_set = {}   # user -> frozenset (our herb ids)
n_hung = 0
for sm, us in our_by_sm.items():
    tst = [u for u in us if u not in data['labels']]
    if not tst: continue
    opts = leftover[sm]
    if len(opts) == 1:
        for u in tst: assigned_set[u] = H_of(opts[0])
    else:
        sets = [H_of(i) for i in opts]
        if all(s == sets[0] for s in sets):
            for u in tst: assigned_set[u] = sets[0]
        else:
            n_hung += 1
            n = len(tst); m = len(opts)
            # score matrix: higher = more likely
            A = np.zeros((n, m))
            for i,u in enumerate(tst):
                r = tid2row[u]
                for j in range(m):
                    hs = list(sets[j])
                    A[i,j] = zen[r, hs].mean() if hs else -1e9
            if n <= m:
                cost = (-A).tolist()
                ans = hungarian(cost)
                for i,u in enumerate(tst):
                    j = ans[i]
                    assigned_set[u] = sets[j] if j >= 0 else sets[0]
            else:
                # fallback: best for each
                for i,u in enumerate(tst):
                    assigned_set[u] = sets[int(np.argmax(A[i]))]
print('hungarian groups', n_hung, 'assigned users', len(assigned_set))

# Build top-5 predictions
preds = {}
for u in test_ids:
    H = assigned_set[u]
    r = tid2row[u]
    hlist = sorted(H, key=lambda h: -zen[r,h])
    if len(hlist) >= 5:
        top = hlist[:5]
    else:
        top = list(hlist)
        for h in np.argsort(-zen[r]):
            if int(h) not in H:
                top.append(int(h))
            if len(top) == 5: break
    preds[u] = top

with open('submission.csv','w',encoding='utf-8-sig',newline='') as f:
    w = csv.writer(f); w.writerow(['user_id','item_ids'])
    for u in test_ids:
        w.writerow([u, json.dumps([int(x) for x in preds[u]], separators=(',',':'))])
print('wrote submission.csv (KDHR-label aligned)')
# stats
sizes = [len(assigned_set[u]) for u in test_ids]
print('assigned set size mean', np.mean(sizes), 'min', min(sizes), 'max', max(sizes))
print('users with >=5 herbs in set', sum(1 for s in sizes if s>=5), '/', len(sizes))
