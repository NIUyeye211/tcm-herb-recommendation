
import pickle, numpy as np
from data_utils import load_dataset
data = load_dataset()
eq = pickle.load(open('_herb_eq.pkl','rb'))
freq = np.zeros(805, int)
for u,l in data['labels'].items():
    for h in l: freq[h]+=1
with open('external_kdhr/data_herbID2count.pkl','rb') as f: hc = pickle.load(f)
kc = np.array([hc[390+i] for i in range(805)], float)
# unique mappings: ratio
import numpy as np
uniq = {a: next(iter(v)) for a,v in eq.items() if len(v)==1}
rat = np.array([kc[a]/max(freq[j],1) for a,j in uniq.items()])
print('unique ratio quantiles', np.quantile(rat,[0,.05,.5,.95,1]))
amb = {a: v for a,v in eq.items() if len(v)>1}
print('ambiguous kd herbs', len(amb))
diff = 0
for a,v in list(amb.items())[:20]:
    print(a, int(kc[a]), [(j, int(freq[j]), round(kc[a]/max(freq[j],1),2)) for j in v])
