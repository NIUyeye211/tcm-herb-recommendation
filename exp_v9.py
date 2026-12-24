"""v9 实验：把 KDHR KG 的性味/归经/禁忌 二值特征（805x118）作为低秩输出头输入。"""
import time
import numpy as np
from data_utils import build_features, build_labels, load_bge, load_dataset, order_split
from metrics import f1_at_5
from models_v3 import FlexMLP

BASE = dict(dims=[902, 768, 768, 805], epochs=80, batch_size=512, dropout=0.2,
            use_bn=True, label_smoothing=0.1, seed=0, label_dropout=0.1)


def main():
    data = load_dataset(); symptom_bge, _ = load_bge()
    fit_ids, val_ids = order_split(data['train_ids'], 0.8)
    x_fit = build_features(fit_ids, data['features'], len(data['symptoms']), symptom_bge=symptom_bge)
    x_val = build_features(val_ids, data['features'], len(data['symptoms']), symptom_bge=symptom_bge)
    y_fit = build_labels(fit_ids, data['labels'], len(data['herbs']))
    y_val = build_labels(val_ids, data['labels'], len(data['herbs']))
    K = np.load('kdhr_features.npz')['features']
    cfg = dict(BASE); cfg['effect_features'] = K; cfg['effect_rank'] = 64
    t0 = time.time()
    m = FlexMLP(**cfg).fit(x_fit, y_fit)
    s = m.score(x_val)
    print('kdhr     plain=%.5f (%.0fs)' % (f1_at_5(s, y_val), time.time() - t0), flush=True)
    np.savez('_v9_kdhr.npz', scores=s.astype(np.float32), val_ids=np.array(val_ids))


if __name__ == '__main__':
    main()
