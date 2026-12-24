"""v2 实验：在顺序验证集上比较不同模型配置。"""
import json
import sys
import time

import numpy as np

from data_utils import (build_features, build_labels, load_bge, load_dataset,
                        order_split, split_ids)
from metrics import f1_at_5
from models_v2 import FlexMLP


def make_weights(ids, data):
    w = np.array([1.0 / (5 + len(data['labels'][uid])) for uid in ids], dtype=np.float32)
    return (w / w.mean()).astype(np.float32)


def run(name, cfg, data, symptom_bge, fit_ids, val_ids):
    x_fit = build_features(fit_ids, data['features'], len(data['symptoms']), symptom_bge=symptom_bge)
    x_val = build_features(val_ids, data['features'], len(data['symptoms']), symptom_bge=symptom_bge)
    y_fit = build_labels(fit_ids, data['labels'], len(data['herbs']))
    y_val = build_labels(val_ids, data['labels'], len(data['herbs']))
    sw = make_weights(fit_ids, data) if cfg.get('record_weight', True) else None
    effect = cfg.get('effect')
    if effect:
        effect = np.load('knowledge.npz')['herb_tfidf']
    t0 = time.time()
    model = FlexMLP(dims=[902, cfg['hidden'], len(data['herbs'])],
                    epochs=cfg['epochs'], lr=cfg.get('lr', 1e-3),
                    batch_size=cfg['batch_size'], weight_decay=cfg.get('wd', 0.0),
                    dropout=cfg['dropout'], use_bn=cfg['bn'], seed=cfg.get('seed', 0),
                    label_smoothing=cfg.get('ls', 0.0),
                    effect_features=effect, effect_rank=cfg.get('effect_rank', 64),
                    effect_scale=cfg.get('effect_scale', 1.0)).fit(x_fit, y_fit, sw)
    scores = model.score(x_val)
    f1 = f1_at_5(scores, y_val)
    print('%-26s F1@5=%.5f  (%.0fs)  %s' % (name, f1, time.time() - t0, json.dumps(cfg)), flush=True)
    np.savez('_v2_%s.npz' % name, scores=scores.astype(np.float32), fit_ids=np.array(fit_ids), val_ids=np.array(val_ids))


if __name__ == '__main__':
    which = sys.argv[1]
    data = load_dataset()
    symptom_bge, _ = load_bge()
    fit_ids, val_ids = order_split(data['train_ids'], 0.8)
    print('顺序切分: 训练 %d 验证 %d' % (len(fit_ids), len(val_ids)), flush=True)
    CONFIGS = {
        'v1_plain':      dict(hidden=512, epochs=60, batch_size=256, dropout=0.0, bn=False, ls=0.0, record_weight=True),
        'bn768_ls0':     dict(hidden=768, epochs=80, batch_size=512, dropout=0.2, bn=True, ls=0.0, record_weight=True),
        'bn768_ls01':    dict(hidden=768, epochs=80, batch_size=512, dropout=0.2, bn=True, ls=0.1, record_weight=True),
        'bn768_ls01_nw': dict(hidden=768, epochs=80, batch_size=512, dropout=0.2, bn=True, ls=0.1, record_weight=False),
        'nw_s1': dict(hidden=768, epochs=80, batch_size=512, dropout=0.2, bn=True, ls=0.1, record_weight=False, seed=1),
        'nw_s2': dict(hidden=768, epochs=80, batch_size=512, dropout=0.2, bn=True, ls=0.1, record_weight=False, seed=2),
        'bn768_eff': dict(hidden=768, epochs=80, batch_size=512, dropout=0.2, bn=True, ls=0.1, record_weight=False, effect=True, effect_rank=64, effect_scale=1.0),
    }
    run(which, CONFIGS[which], data, symptom_bge, fit_ids, val_ids)