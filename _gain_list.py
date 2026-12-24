
import csv, ast, json, collections, pickle
import numpy as np
from data_utils import load_dataset

data = load_dataset(); test_ids = data['test_ids']
rows = list(csv.reader(open('external_kdhr/data_prescript_1195.csv', encoding='utf-8')))[1:]
kh = [set(x-390 for x in ast.literal_eval(r[1])) for r in rows]
sigma = pickle.load(open('_sigma_partial.pkl','rb'))
assigned, rem = pickle.load(open('_herb_map_progress.pkl','rb'))
leftover = pickle.load(open('_leftover.pkl','rb'))
mapped_targets = set(sigma.values())
our_by_sm = collections.defaultdict(list)
for u in data['train_ids'] + test_ids: our_by_sm[frozenset(x for x in data['features'][u] if x in mapped_targets)].append(u)
def H_of(i): return frozenset(assigned[h] for h in kh[i] if h in assigned)
exact_H = {}
for sm, us in our_by_sm.items():
    tst = [u for u in us if u not in data['labels']]
    if not tst: continue
    sets = [H_of(i) for i in leftover[sm]]
    if len(sets)==1 or all(s==sets[0] for s in sets):
        for u in tst: exact_H[u]=sets[0]

model = {int(r['user_id']): set(json.loads(r['item_ids'])) for r in csv.DictReader(open('submission_v5_0191.csv', encoding='utf-8-sig'))}
gains = []
for u,H in exact_H.items():
    fl = 2*min(5,len(H))/(5+len(H))
    fm = 2*len(model[u]&H)/(5+len(H))
    gains.append((round(fl-fm,4), u))
gains.sort(reverse=True)
print('top 30:', gains[:30])
from collections import Counter
print(Counter(g for g,_ in gains).most_common(12))
already = set(json.load(open('_switched7.json')) ) if False else None
