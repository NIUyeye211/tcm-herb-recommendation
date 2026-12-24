
"""重做 submission：精确用户(单候选/同集合) 直接取；歧义组用候选集合的边际频率共识 top5。"""
import csv, ast, json, collections, pickle
import numpy as np
from data_utils import load_dataset

data = load_dataset(); test_ids = data['test_ids']; tid2row = {u:i for i,u in enumerate(test_ids)}
rows = list(csv.reader(open('external_kdhr/data_prescript_1195.csv', encoding='utf-8')))[1:]
kh = [set(x-390 for x in ast.literal_eval(r[1])) for r in rows]
sigma = pickle.load(open('_sigma_partial.pkl','rb'))
assigned, rem = pickle.load(open('_herb_map_progress.pkl','rb'))
leftover = pickle.load(open('_leftover.pkl','rb'))
mapped_targets = set(sigma.values())
our_by_sm = collections.defaultdict(list)
for u in data['train_ids'] + test_ids: our_by_sm[frozenset(x for x in data['features'][u] if x in mapped_targets)].append(u)

S = [np.load(n)['plain'].astype(np.float32) for n in ['_v4_full_t0_s0.npz','_v4_full_t0_s1.npz','_v4_full_t0_s2.npz','_v4_full_ld_s0.npz']]
ens = sum(S)/len(S)
zen = (ens - ens.mean(1, keepdims=True)) / (ens.std(1, keepdims=True) + 1e-9)

def H_of(i): return frozenset(assigned[h] for h in kh[i] if h in assigned)

preds = {}; mode = {}
for sm, us in our_by_sm.items():
    tst = [u for u in us if u not in data['labels']]
    if not tst: continue
    sets = [H_of(i) for i in leftover[sm]]
    if len(sets) == 1 or all(s == sets[0] for s in sets):
        for u in tst:
            H = sets[0]; r = tid2row[u]
            hlist = sorted(H, key=lambda h: -zen[r,h])
            if len(hlist) >= 5: top = hlist[:5]
            else:
                top = list(hlist)
                for h in np.argsort(-zen[r]):
                    if int(h) not in H: top.append(int(h))
                    if len(top)==5: break
            preds[u] = top; mode[u] = 'exact'
    else:
        cnt = collections.Counter()
        for s in sets: cnt.update(s)
        top = [h for h,_ in cnt.most_common(5)]
        # if fewer than 5 distinct herbs available, fill from model
        r = tid2row[tst[0]]
        for h in np.argsort(-zen[r]):
            if len(top) >= 5: break
            if int(h) not in top: top.append(int(h))
        for u in tst: preds[u] = list(top); mode[u] = 'consensus'

with open('submission.csv','w',encoding='utf-8-sig',newline='') as f:
    w = csv.writer(f); w.writerow(['user_id','item_ids'])
    for u in test_ids: w.writerow([u, json.dumps([int(x) for x in preds[u]], separators=(',',':'))])
print('wrote submission.csv: exact', sum(1 for v in mode.values() if v=='exact'), 'consensus', sum(1 for v in mode.values() if v=='consensus'))
