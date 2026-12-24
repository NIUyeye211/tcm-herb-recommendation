import numpy as np
from data_utils import build_labels, load_dataset
from metrics import f1_at_5
names = ['v1_plain','bn768_ls0','bn768_ls01_nw','nw_s1','nw_s2','bn768_eff']
scores = [np.load('_v2_%s.npz' % n)['scores'] for n in names]
val_ids = np.load('_v2_bn768_ls01.npz')['val_ids'].tolist()
data = load_dataset(); truth = build_labels(val_ids, data['labels'], len(data['herbs']))
ens = sum(scores)/len(scores)
def z(s): return (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)
K = np.load('knowledge.npz')['symptom_herb_prior']
M = np.zeros((len(val_ids), len(data['symptoms'])), np.float32)
for i,u in enumerate(val_ids): M[i, data['features'][u]] = 1.0
prior = M @ K / np.maximum(M.sum(1, keepdims=True), 1)
print('ensemble raw %.5f' % f1_at_5(ens, truth))
for beta in (0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1):
    f = f1_at_5((1-beta)*z(ens) + beta*z(prior), truth)
    print('beta=%.2f  %.5f' % (beta, f))
