
import csv, ast, pickle, collections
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

res_uniform = []; res_optcount = []
for sm, us in our_by_sm.items():
    tst = [u for u in us if u not in data['labels']]
    if not tst: continue
    opts = leftover[sm]
    sets = [H_of(i) for i in opts]
    if len(opts)==1 or all(s==sets[0] for s in sets): continue
    # consensus top5 by frequency
    cnt = collections.Counter()
    for s in sets: cnt.update(s)
    top5 = [h for h,_ in cnt.most_common(5)]
    f = np.mean([2*len(set(top5)&s)/(5+len(s)) for s in sets])
    res_uniform.append((len(tst), f))
amb_users = sum(n for n,f in res_uniform)
print('ambiguous groups', len(res_uniform), 'users', amb_users)
print('uniform-consensus expected F1 (avg group):', np.mean([f for n,f in res_uniform]))
w = np.average([f for n,f in res_uniform], weights=[n for n,f in res_uniform])
print('weighted:', w)
print('overall estimate with consensus:', (1318*0.68537 + amb_users*w)/6753)
# distribution of candidate set count and agreement
print(collections.Counter(n for n,f in res_uniform).most_common(10))
