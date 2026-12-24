"""v4b 实验：给症状侧加入 BGE 语义平滑的 soft multi-hot 特征。"""
import json
import sys
import time

import numpy as np

from data_utils import (build_features, build_labels, load_bge, load_dataset,
                        order_split)
from metrics import f1_at_5
from models_v3 import FlexMLP

NAMES = ['ld']


def smooth_matrix(symptom_bge, topk=5, threshold=0.6, alpha=0.3):
    sn = symptom_bge / (np.linalg.norm(symptom_bge, axis=1, keepdims=True) + 1e-9)
    sim = sn @ sn.T
    np.fill_diagonal(sim, -1.0)
    T = np.eye(sim.shape[0], dtype=np.float32)
    for i in range(sim.shape[0]):
        order = np.argsort(-sim[i])[:topk]
        for j in order:
            if sim[i, j] >= threshold:
                T[i, j] = alpha * sim[i, j]
    return T


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'concat'
    data = load_dataset()
    symptom_bge, _ = load_bge()
    fit_ids, val_ids = order_split(data['train_ids'], 0.8)
    ns = len(data['symptoms'])
    T = smooth_matrix(symptom_bge)

    def feats(ids):
        raw = build_features(ids, data['features'], ns, symptom_bge=symptom_bge)
        multi = raw[:, :ns]
        bge = raw[:, ns:]
        soft = multi @ T
        if mode == 'concat':
            return np.concatenate([multi, soft, bge], 1).astype(np.float32)
        if mode == 'replace':
            return np.concatenate([soft, bge], 1).astype(np.float32)
        raise ValueError(mode)

    x_fit = feats(fit_ids)
    x_val = feats(val_ids)
    y_fit = build_labels(fit_ids, data['labels'], len(data['herbs']))
    y_val = build_labels(val_ids, data['labels'], len(data['herbs']))
    dim = x_fit.shape[1]
    cfg = dict(dims=[dim, 768, 768, 805], epochs=80, batch_size=512, dropout=0.2,
               use_bn=True, label_smoothing=0.1, seed=0, label_dropout=0.1)
    t0 = time.time()
    model = FlexMLP(**cfg).fit(x_fit, y_fit)
    plain = model.score(x_val)
    tta = model.score_tta(x_val, passes=8)
    print('%-8s dim=%d plain=%.5f tta8=%.5f (%.0fs)' % (mode, dim, f1_at_5(plain, y_val), f1_at_5(tta, y_val), time.time() - t0), flush=True)
    np.savez('_v4_soft_%s.npz' % mode, scores=plain.astype(np.float32), tta=tta.astype(np.float32),
             val_ids=np.array(val_ids))


if __name__ == '__main__':
    main()
