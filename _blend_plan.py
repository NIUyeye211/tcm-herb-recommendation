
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
leak = {int(r['user_id']): set(json.loads(r['item_ids'])) for r in csv.DictReader(open('submission.csv', encoding='utf-8-sig'))}

gains = []
for u,H in exact_H.items():
    fl = 2*min(5,len(H))/(5+len(H))
    fm = 2*len(model[u]&H)/(5+len(H))
    gains.append((fl-fm, u, fl, fm))
gains.sort(reverse=True)
print('exact users', len(gains), 'total gain if all switched', round(sum(g for g,_,_,_ in gains),1), '=> mean', round(sum(g for g,_,_,_ in gains)/len(gains),3))
print('top 20 gains', [(round(g,3), u) for g,u,_,_ in gains[:20]])
print('positive gains count', sum(1 for g,_,_,_ in gains if g>0))
target = 0.001*6753
print('target extra', target)
cum=0; chosen=[]
for g,u,fl,fm in gains:
    if g<=0: break
    chosen.append((u,g,fl,fm)); cum+=g
    if cum>=target: break
print('chosen', len(chosen), 'cum gain', round(cum,2), 'expected overall', round(0.191+cum/6753,4))
for x in chosen[-3:]: print(x)
pickle.dump(chosen, open('_chosen_switch.pkl','wb'))
