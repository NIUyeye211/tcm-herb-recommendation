
import pickle, numpy as np
from data_utils import load_dataset
data = load_dataset()
eq = pickle.load(open('_herb_eq.pkl','rb'))
freq = np.zeros(805, int)
for u,l in data['labels'].items():
    for h in l: freq[h]+=1
with open('external_kdhr/data_herbID2count.pkl','rb') as f: hc = pickle.load(f)
kc = np.array([hc[390+i] for i in range(805)], float)
RATIO = 224868 / 175943

cand = {}
for a, v in eq.items():
    ok = [j for j in v if 0.45 < kc[a] / max(freq[j],1) < 3.5]
    cand[a] = set(ok) if ok else set(v)
print('after ratio filter sizes', np.unique([len(v) for v in cand.values()], return_counts=True))

# constraint propagation
assigned = {}
changed = True
while changed:
    changed = False
    # assign singletons
    for a, v in list(cand.items()):
        if a in assigned: continue
        v = v - set(assigned.values())
        cand[a] = v
        if len(v) == 1:
            assigned[a] = next(iter(v)); changed = True
    for a in list(cand):
        if a in assigned: continue
        cand[a] -= set(assigned.values())
print('assigned', len(assigned), 'of 805')
rem = {a: v for a,v in cand.items() if a not in assigned}
print('remaining', len(rem), 'sizes', np.unique([len(v) for v in rem.values()], return_counts=True))
# check unused our herbs
unused = set(range(805)) - set(assigned.values())
print('unused our herbs', len(unused))
# inspect ambiguous
for a,v in list(rem.items())[:15]:
    print(a, int(kc[a]), [(j,int(freq[j]),round(kc[a]/max(freq[j],1),2)) for j in v])
pickle.dump((assigned, rem), open('_herb_map_progress.pkl','wb'))
