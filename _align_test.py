
import csv, ast
from data_utils import load_dataset
data = load_dataset()
rows = list(csv.reader(open('external_kdhr/data_prescript_1195.csv', encoding='utf-8')))[1:]
print(len(rows), len(data['train_ids'])+len(data['test_ids']))
def parse(s): return set(ast.literal_eval(s))
for i in [0,1,2,100,27011,27012,27013,33764]:
    kd_s = parse(rows[i][0]); kd_h = {x-390 for x in parse(rows[i][1])}
    u = data['train_ids'][i] if i < 27012 else data['test_ids'][i-27012]
    # our data is indexed by user id; assume user id == row index
    our_s = set(data['features'].get(i, [])) if i in data['features'] else None
    print(i, 'kd_s', kd_s, 'our_s', our_s, 'kdh', sorted(kd_h)[:8], 'ourh', sorted(data['labels'].get(i, []))[:8] if i in data['labels'] else 'TEST')
