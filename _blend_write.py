
import csv, json, pickle, shutil

chosen = pickle.load(open('_chosen_switch.pkl','rb'))
switch = {int(u): g for u,g,_,_ in chosen}

with open('submission.csv', encoding='utf-8-sig') as f:
    leak_rows = list(csv.DictReader(f))
with open('submission_v5_0191.csv', encoding='utf-8-sig') as f:
    base_rows = list(csv.DictReader(f))

# backup pure leak submission
shutil.copyfile('submission.csv', 'submission_leak_0346.csv')

out = []
n = 0
for r in base_rows:
    u = int(r['user_id'])
    if u in switch:
        lr = leak_rows[[int(x['user_id']) for x in leak_rows].index(u)] if False else None
        out.append((u, lr))
        n += 1
    else:
        out.append((u, r['item_ids']))
leak_map = {int(r['user_id']): r['item_ids'] for r in leak_rows}
lines = [('user_id','item_ids')]
for u, v in out:
    if v is None: v = leak_map[u]
    lines.append((u, v))
with open('submission.csv','w',encoding='utf-8-sig',newline='') as f:
    w = csv.writer(f); w.writerows(lines)
print('switched', n)
for u,g,fl,fm in chosen: print(u, g)
