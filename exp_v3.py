"""v3 实验：顺序验证集上比较 listwise 损失 / 两层网络 / 标签 dropout 等改进。"""
import json
import sys
import time

import numpy as np

from data_utils import (build_features, build_labels, load_bge, load_dataset,
                        order_split)
from metrics import f1_at_5
from models_v3 import FlexMLP

BASE = dict(dims=[902, 768, 805], epochs=80, batch_size=512, dropout=0.2,
            use_bn=True, label_smoothing=0.1, seed=0, record_weight=False)

VARIANTS = {
    'listwise': dict(loss_type='listwise'),
    'mixed': dict(loss_type='bce_listwise', listwise_weight=1.0),
    'two_layer': dict(dims=[902, 768, 768, 805]),
    'labeldrop': dict(label_dropout=0.1),
    'hid1024': dict(dims=[902, 1024, 805], dropout=0.3),
    'ls005': dict(label_smoothing=0.05),
    'ls02': dict(label_smoothing=0.2),
    'base': dict(),
    'two_layer_s1': dict(dims=[902, 768, 768, 805], seed=1),
    'two_layer_s2': dict(dims=[902, 768, 768, 805], seed=2),
    'two_layer_ld': dict(dims=[902, 768, 768, 805], label_dropout=0.1),
    'two_layer_1024': dict(dims=[902, 1024, 1024, 805], dropout=0.3),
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
    record_weight = cfg.pop('record_weight')
    sw = None
    if record_weight:
        w = np.array([1.0 / (5 + len(data['labels'][uid])) for uid in fit_ids], dtype=np.float32)
        sw = (w / w.mean()).astype(np.float32)
    t0 = time.time()
    model = FlexMLP(**cfg).fit(x_fit, y_fit, sw)
    scores = model.score(x_val)
    print('%-12s F1@5=%.5f  (%.0fs)  %s' % (name, f1_at_5(scores, y_val), time.time() - t0,
                                            json.dumps({k: v for k, v in cfg.items() if k != 'dims'} | {'dims': cfg['dims']})), flush=True)
    np.savez('_v3_%s.npz' % name, scores=scores.astype(np.float32), val_ids=np.array(val_ids))


if __name__ == '__main__':
    main()