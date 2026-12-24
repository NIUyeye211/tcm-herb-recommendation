
import csv, ast, collections
import numpy as np
from data_utils import load_dataset

data = load_dataset()
rows = list(csv.reader(open('external_kdhr/data_prescript_1195.csv', encoding='utf-8')))[1:]
ks = [ast.literal_eval(r[0]) for r in rows]
kh = [ast.literal_eval(r[1]) for r in rows]
ns = 390
allids = data['train_ids'] + data['test_ids']
our_sets = [set(data['features'][u]) for u in allids]

kco = np.zeros((ns, ns), dtype=np.int32)
for s in ks:
    ss = list(s)
    for i in ss: kco[i, ss] += 1
oco = np.zeros((ns, ns), dtype=np.int32)
for s in our_sets:
    ss = list(s)
    for i in ss: oco[i, ss] += 1

kfreq = np.diag(kco); ofreq = np.diag(oco)
kmap = collections.defaultdict(list); omap = collections.defaultdict(list)
for i,v in enumerate(kfreq): kmap[int(v)].append(i)
for i,v in enumerate(ofreq): omap[int(v)].append(i)

sigma = {}
for v, kl in kmap.items():
    if len(kl) == 1:
        sigma[kl[0]] = omap[v][0]
print('unique mapped', len(sigma), 'of', ns)

changed = True
while changed:
    changed = False
    mk = sorted(sigma)  # kd indices mapped
    for v, kl in kmap.items():
        unm = [k for k in kl if k not in sigma]
        if not unm: continue
        for k in unm:
            cands = [j for j in omap[v] if j not in sigma.values()]
            if len(cands) == 1:
                sigma[k] = cands[0]; changed = True; continue
            vk = kco[k, mk]
            good = [j for j in cands if np.array_equal(oco[j, [sigma[m] for m in mk]], vk)]
            if len(good) == 1:
                sigma[k] = good[0]; changed = True
        if changed: break  # recompute mk

print('mapped after propagation', len(sigma), 'remaining', ns - len(sigma))
left = [k for k in range(ns) if k not in sigma]
print('unmapped', left[:50])
print('their counts', kfreq[left][:20] if left else None)
import pickle
pickle.dump(sigma, open('_sigma_partial.pkl','wb'))
