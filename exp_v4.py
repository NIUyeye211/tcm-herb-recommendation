"""v4 实验：在顺序验证集上比较不同正则/容量配置，并评估 dropout-TTA 的增益。"""
import json
import sys
import time

import numpy as np

from data_utils import (build_features, build_labels, load_bge, load_dataset,
                        order_split)
from metrics import f1_at_5
from models_v3 import FlexMLP

BASE = dict(dims=[902, 768, 768, 805], epochs=80, batch_size=512, dropout=0.2,
            use_bn=True, label_smoothing=0.1, seed=0, label_dropout=0.1)

VARIANTS = {
    'ld': dict(),
    't0': dict(label_dropout=0.0),
    'ld_d03': dict(dropout=0.3),
    'ld_ls015': dict(label_smoothing=0.15),
    'ld_ls005': dict(label_smoothing=0.05),
    'ld_ld02': dict(label_dropout=0.2),
    'ld_e120': dict(epochs=120),
    '3layer': dict(dims=[902, 768, 768, 768, 805]),
    'h1024': dict(dims=[902, 1024, 1024, 805], dropout=0.3),
    'h512': dict(dims=[902, 512, 512, 805]),
}


def main():
    name = sys.argv[1]
    cfg = dict(BASE)
    cfg.update(VARIANTS[name])
    data = load_dataset()
    symptom_bge, _ = load_bge()
    fit_ids, val_ids = order_split(data['train_ids'], 0.8)
    x_fit = build_features(fit_ids, data['features'], len(data['symptoms']), symptom_bge=symptom_bge)
    x_val = build_features(val_ids, data['features'], len(data['symptoms']), symptom_bge=symptom_bge)
    y_fit = build_labels(fit_ids, data['labels'], len(data['herbs']))
    y_val = build_labels(val_ids, data['labels'], len(data['herbs']))
    t0 = time.time()
    model = FlexMLP(**cfg).fit(x_fit, y_fit)
    plain = model.score(x_val)
    tta = model.score_tta(x_val, passes=8)
    print('%-10s plain=%.5f  tta8=%.5f  (%.0fs)  %s' % (
        name, f1_at_5(plain, y_val), f1_at_5(tta, y_val), time.time() - t0,
        json.dumps({k: v for k, v in cfg.items() if k != 'dims'})), flush=True)
    np.savez('_v4_%s.npz' % name, scores=plain.astype(np.float32), tta=tta.astype(np.float32),
             val_ids=np.array(val_ids))


if __name__ == '__main__':
    main()