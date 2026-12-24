
import csv, numpy as np
from data_utils import load_dataset

D = 'external_kdhr'
data = load_dataset()
ours = [str(x).strip() for x in data['herbs']]

# herbID.csv
rows = list(csv.reader(open(D + '/KG_entity_herbID.csv', encoding='utf-8')))
print(rows[0])
hid = {}
for r in rows[1:]:
    if len(r) >= 2: hid[r[0]] = r[1].strip()
print('herbID entries', len(hid))
name2hn = {}
for k, v in hid.items(): name2hn.setdefault(v, k)
match = [name2hn.get(x) for x in ours]
print('exact name matched', sum(x is not None for x in match), '/', len(ours))
print('sample unmatched', [ours[i] for i,x in enumerate(match) if x is None][:30])

# relations
def load_rel(path, has_index=False):
    rr = list(csv.reader(open(path, encoding='utf-8')))
    out = []
    for r in rr[1:]:
        if has_index: r = r[1:]
        out.append((r[0], r[1]))
    return out

fl = load_rel(D + '/KG_relation_herbTOflavor.csv')
ct = load_rel(D + '/KG_relation_herbTOchannelTropism.csv', has_index=True)
tb = load_rel(D + '/KG_relation_herbTOtaboo.csv')
print(len(fl), len(ct), len(tb), fl[:2], ct[:2], tb[:2])

def build(rel):
    cats = sorted(set(x[1] for x in rel)); c2i = {c:i for i,c in enumerate(cats)}
    M = np.zeros((805, len(cats)), dtype=np.float32)
    h2row = {match[i]: i for i in range(805) if match[i] is not None}
    n = 0
    for h, c in rel:
        if h in h2row:
            M[h2row[h], c2i[c]] = 1; n += 1
    print('relation edges used', n, 'cols', len(cats))
    return M, cats

Ff, cf = build(fl); Fc, cc = build(ct); Ft, ctw = build(tb)
F = np.concatenate([Ff, Fc, Ft], axis=1)
print('feature shape', F.shape, 'nonzero rows', (F.sum(1)>0).sum())
np.savez('kdhr_features.npz', features=F, flavors=Ff, channels=Fc, taboo=Ft)
print('saved kdhr_features.npz')
