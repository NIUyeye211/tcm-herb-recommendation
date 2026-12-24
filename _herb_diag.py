
import pickle, numpy as np
from data_utils import load_dataset
data = load_dataset()
eq = pickle.load(open('_herb_eq.pkl','rb'))
assigned, rem = pickle.load(open('_herb_map_progress.pkl','rb'))
with open('external_kdhr/data_herbID2count.pkl','rb') as f: hc = pickle.load(f)
kc = np.array([hc[390+i] for i in range(805)], float)
print('total', kc.sum(), 'eq-covered sum', sum(kc[a] for a in eq), 'assigned sum', sum(kc[a] for a in assigned))
print('assigned count', len(assigned), 'eq', len(eq))
print('top 20 kd herbs:', [ (int(a), int(kc[a]), a in eq, a in assigned) for a in np.argsort(-kc)[:20]])
# our freq compared to assignment mapping: check monotonic correlation
freq = np.zeros(805, int)
for u,l in data['labels'].items():
    for h in l: freq[h]+=1
pairs = [(kc[a], freq[j]) for a,j in assigned.items()]
print('corr assigned', np.corrcoef(np.array(pairs).T)[0,1])
print('sum our freq assigned', sum(freq[j] for j in assigned.values()), 'of', freq.sum())
print('sum kc assigned', sum(kc[a] for a in assigned))
