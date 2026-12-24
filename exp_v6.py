"""v6 实验：给两层 FlexMLP 增加线性 wide 旁路（logits += x W_wide）。"""
import json, sys, time
import numpy as np
from data_utils import build_features, build_labels, load_bge, load_dataset, order_split
from metrics import f1_at_5
from models_v3 import FlexMLP

BASE = dict(dims=[902, 768, 768, 805], epochs=80, batch_size=512, dropout=0.2,
            use_bn=True, label_smoothing=0.1, seed=0, label_dropout=0.1)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'wide'
    cfg = dict(BASE)
    if name == 'wide':
        cfg['wide'] = True
    elif name == 'wide_sd':
        cfg['wide'] = True; cfg['symptom_dropout'] = 0.1; cfg['multi_dim'] = 390
    data = load_dataset(); symptom_bge, _ = load_bge()
    fit_ids, val_ids = order_split(data['train_ids'], 0.8)
    x_fit = build_features(fit_ids, data['features'], len(data['symptoms']), symptom_bge=symptom_bge)
    x_val = build_features(val_ids, data['features'], len(data['symptoms']), symptom_bge=symptom_bge)
    y_fit = build_labels(fit_ids, data['labels'], len(data['herbs']))
    y_val = build_labels(val_ids, data['labels'], len(data['herbs']))
    t0 = time.time()
    model = FlexMLP(**cfg).fit(x_fit, y_fit)
    plain = model.score(x_val)
    print('%-8s plain=%.5f (%.0fs)' % (name, f1_at_5(plain, y_val), time.time() - t0), flush=True)
    np.savez('_v6_%s.npz' % name, scores=plain.astype(np.float32), val_ids=np.array(val_ids))


if __name__ == '__main__':
    main()
