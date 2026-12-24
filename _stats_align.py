
import csv, ast, collections
import numpy as np
from data_utils import load_dataset
data = load_dataset()
rows = list(csv.reader(open('external_kdhr/data_prescript_1195.csv', encoding='utf-8')))[1:]
ks = [ast.literal_eval(r[0]) for r in rows]; kh = [ast.literal_eval(r[1]) for r in rows]
print('kd sizes sym', np.mean([len(x) for x in ks]), np.mean([len(x) for x in kh]))
our_s = [len(data['features'][u]) for u in data['train_ids']+data['test_ids']]
our_h = [len(data['labels'][u]) for u in data['train_ids']]
print('our sizes sym', np.mean(our_s), 'herb(train)', np.mean(our_h))
print('kd sym size dist', collections.Counter([len(x) for x in ks]).most_common(8))
print('our sym size dist', collections.Counter(our_s).most_common(8))
khs = [len(x) for x in kh]
print('kd herb size dist', collections.Counter(khs).most_common(8))
print('our train herb size dist', collections.Counter(our_h).most_common(8))
# symptom frequencies
kc = np.bincount([x for s in ks for x in s], minlength=390)
oc = np.bincount([x for u in data['train_ids'] for x in data['features'][u]], minlength=390)
print('kd sym count sum', kc.sum(), 'our train', oc.sum())
