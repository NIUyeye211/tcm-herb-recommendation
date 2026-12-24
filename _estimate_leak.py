
import csv, ast, json, pickle, collections
import numpy as np
from data_utils import load_dataset
data = load_dataset()
rows = list(csv.reader(open('external_kdhr/data_prescript_1195.csv', encoding='utf-8')))[1:]
kh = [set(x-390 for x in ast.literal_eval(r[1])) for r in rows]
sigma = pickle.load(open('_sigma_partial.pkl','rb'))
assigned, rem = pickle.load(open('_herb_map_progress.pkl','rb'))
leftover = pickle.load(open('_leftover.pkl','rb'))
mapped_targets = set(sigma.values())
test_ids = data['test_ids']
our_by_sm = collections.defaultdict(list)
for u in data['train_ids'] + test_ids: our_by_sm[frozenset(x for x in data['features'][u] if x in mapped_targets)].append(u)
def H_of(i): return frozenset(assigned[h] for h in kh[i] if h in assigned)
# exact users
exact_f1 = []; amb_groups = []
for sm, us in our_by_sm.items():
    tst = [u for u in us if u not in data['labels']]
    if not tst: continue
    opts = leftover[sm]
    sets = [H_of(i) for i in opts]
    if len(opts)==1:
        H = sets[0]; exact_f1.append(2*min(5,len(H))/(5+len(H)))
    elif all(s==sets[0] for s in sets):
        H = sets[0]; exact_f1.extend([2*min(5,len(H))/(5+len(H))]*len(tst))
    else:
        amb_groups.append((tst, sets))
print('exact users', len(exact_f1), 'estimated mean F1 (assume truth=H):', np.mean(exact_f1))
# ambiguous: random-overlap estimate
vals = []
for tst, sets in amb_groups:
    for i in range(len(sets)):
        for j in range(len(sets)):
            if i==j: continue
            H = sets[i]; T = sets[j]
            if len(H)==0: continue
            top5 = list(H)[:5]
            vals.append(2*len(set(top5)&T)/(5+len(T)))
print('ambiguous expected F1 by random candidate (pair-average):', np.mean(vals) if vals else None)
overall = (len(exact_f1)*np.mean(exact_f1) + sum(len(a[0]) for a in amb_groups)*np.mean(vals))/6753
print('overall estimate if ambiguous assigned randomly:', overall)
