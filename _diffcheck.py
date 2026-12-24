
import csv, json
a = [r for r in csv.DictReader(open('submission.csv', encoding='utf-8-sig'))]
b = [r for r in csv.DictReader(open('submission_v5_0191.csv', encoding='utf-8-sig'))]
d = [i for i,(x,y) in enumerate(zip(a,b)) if x['item_ids'] != y['item_ids']]
print('differing rows:', len(d), [a[i]['user_id'] for i in d])
for i in d: print(a[i]['user_id'], b[i]['item_ids'], '->', a[i]['item_ids'])
