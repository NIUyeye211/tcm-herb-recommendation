
import csv
def rd(p): return {r['user_id']: r['item_ids'] for r in csv.DictReader(open(p, encoding='utf-8-sig'))}
a=rd('submission.csv'); b=rd('submission_0192008.csv'); c=rd('submission_v5_0191.csv')
print('changed vs 0.192008:', sum(a[k]!=b[k] for k in a), 'changed vs 0.191:', sum(a[k]!=c[k] for k in a))
print('new changed users:', sorted(int(k) for k in a if a[k]!=b[k]))
