"""v8 实验：weight decay / IDF 症状加权。"""
import sys, time
import numpy as np
from data_utils import build_features, build_labels, load_bge, load_dataset, order_split
from metrics import f1_at_5
from models_v3 import FlexMLP

BASE = dict(dims=[902, 768, 768, 805], epochs=80, batch_size=512, dropout=0.2,
            use_bn=True, label_smoothing=0.1, seed=0, label_dropout=0.1)


def main():
    name = sys.argv[1]
    data = load_dataset(); symptom_bge, _ = load_bge()
    fit_ids, val_ids = order_split(data['train_ids'], 0.8)
    idf = None
    if name == 'idf':
        counts = np.zeros(len(data['symptoms']))
        for uid in fit_ids:
            for s in data['features'][uid]:
                counts[s] += 1
        idf = (np.log((len(fit_ids) + 1.0) / (counts + 1.0)) + 1.0).astype(np.float32)
    x_fit = build_features(fit_ids, data['features'], len(data['symptoms']), idf=idf, symptom_bge=symptom_bge)
    x_val = build_features(val_ids, data['features'], len(data['symptoms']), idf=idf, symptom_bge=symptom_bge)
    y_fit = build_labels(fit_ids, data['labels'], len(data['herbs']))
    y_val = build_labels(val_ids, data['labels'], len(data['herbs']))
    cfg = dict(BASE)
    if name.startswith('wd'):
        cfg['weight_decay'] = float('1e-' + str(5 if name == 'wd1e5' else 4))
    t0 = time.time()
    m = FlexMLP(**cfg).fit(x_fit, y_fit)
    s = m.score(x_val)
    print('%-8s plain=%.5f (%.0fs) %s' % (name, f1_at_5(s, y_val), time.time() - t0,
          '' if name != 'idf' else 'idf range %.2f..%.2f' % (idf.min(), idf.max())), flush=True)
    np.savez('_v8_%s.npz' % name, scores=s.astype(np.float32), val_ids=np.array(val_ids))


if __name__ == '__main__':
    main()
