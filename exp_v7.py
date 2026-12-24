"""v7 实验：
  pseudo    —— 测试时自适应/自训练：先用 80% 训练集训练，给余下 20%（当作无标签测试块）打伪标签，
               再把它们（权重 0.5）加入训练集重训，在验证块上评估。
  herbbge   —— 输出端增加以中药名称 BGE 为特征的秩 64 低秩头。
"""
import json, sys, time
import numpy as np
from data_utils import build_features, build_labels, load_bge, load_dataset, order_split
from metrics import f1_at_5
from models_v3 import FlexMLP

BASE = dict(dims=[902, 768, 768, 805], epochs=80, batch_size=512, dropout=0.2,
            use_bn=True, label_smoothing=0.1, seed=0, label_dropout=0.1)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def main():
    name = sys.argv[1]
    data = load_dataset(); symptom_bge, herb_bge = load_bge()
    fit_ids, val_ids = order_split(data['train_ids'], 0.8)
    x_fit = build_features(fit_ids, data['features'], len(data['symptoms']), symptom_bge=symptom_bge)
    x_val = build_features(val_ids, data['features'], len(data['symptoms']), symptom_bge=symptom_bge)
    y_fit = build_labels(fit_ids, data['labels'], len(data['herbs']))
    y_val = build_labels(val_ids, data['labels'], len(data['herbs']))

    if name == 'herbbge':
        cfg = dict(BASE); cfg['effect_features'] = herb_bge; cfg['effect_rank'] = 64
        t0 = time.time()
        m = FlexMLP(**cfg).fit(x_fit, y_fit)
        s = m.score(x_val)
        print('herbbge  plain=%.5f (%.0fs)' % (f1_at_5(s, y_val), time.time() - t0), flush=True)
        np.savez('_v7_herbbge.npz', scores=s.astype(np.float32), val_ids=np.array(val_ids))

    elif name == 'pseudo':
        t0 = time.time()
        base = FlexMLP(**BASE).fit(x_fit, y_fit)
        s0 = base.score(x_val)
        f0 = f1_at_5(s0, y_val)
        print('pseudo base  F1@5=%.5f (%.0fs)' % (f0, time.time() - t0), flush=True)
        p = sigmoid(s0).astype(np.float32)
        x_aug = np.concatenate([x_fit, x_val], axis=0)
        y_aug = np.concatenate([y_fit, p], axis=0)
        sw = np.concatenate([np.ones(len(fit_ids), dtype=np.float32),
                             0.5 * np.ones(len(val_ids), dtype=np.float32)])
        cfg = dict(BASE); cfg['seed'] = 1
        t1 = time.time()
        m = FlexMLP(**cfg).fit(x_aug, y_aug, sample_weight=sw)
        s1 = m.score(x_val)
        f1 = f1_at_5(s1, y_val)
        ens = f1_at_5(s0 + s1, y_val)
        print('pseudo retrain F1@5=%.5f  avg(base,retrain)=%.5f (%.0fs)' % (f1, ens, time.time() - t1), flush=True)
        np.savez('_v7_pseudo.npz', base=s0.astype(np.float32), scores=s1.astype(np.float32),
                 val_ids=np.array(val_ids))


if __name__ == '__main__':
    main()
