"""v5 实验：症状 drop、mixup、更深/更宽网络等。"""
import json, sys, time
import numpy as np
from data_utils import build_features, build_labels, load_bge, load_dataset, order_split
from metrics import f1_at_5
from models_v3 import FlexMLP

BASE = dict(dims=[902, 768, 768, 805], epochs=80, batch_size=512, dropout=0.2,
            use_bn=True, label_smoothing=0.1, seed=0, label_dropout=0.1)
VARIANTS = {
    'symdrop': dict(symptom_dropout=0.1, multi_dim=390),
    'mixup': dict(mixup_alpha=0.2),
    '3layer': dict(dims=[902, 768, 768, 768, 805]),
    'h1024': dict(dims=[902, 1024, 1024, 805], dropout=0.3),
    'h512': dict(dims=[902, 512, 512, 805]),
    'base': dict(),
    'lr5e4': dict(lr=5e-4, epochs=100),
    'lr2e3': dict(lr=2e-3),
    'bs256': dict(batch_size=256),
    'e100': dict(epochs=100),
}

def main():
    name = sys.argv[1]
    cfg = dict(BASE); cfg.update(VARIANTS[name])
    data = load_dataset(); symptom_bge, _ = load_bge()
    fit_ids, val_ids = order_split(data['train_ids'], 0.8)
    x_fit = build_features(fit_ids, data['features'], len(data['symptoms']), symptom_bge=symptom_bge)
    x_val = build_features(val_ids, data['features'], len(data['symptoms']), symptom_bge=symptom_bge)
    y_fit = build_labels(fit_ids, data['labels'], len(data['herbs']))
    y_val = build_labels(val_ids, data['labels'], len(data['herbs']))
    t0 = time.time()
    model = FlexMLP(**cfg).fit(x_fit, y_fit)
    plain = model.score(x_val)
    print('%-8s plain=%.5f (%.0fs) %s' % (name, f1_at_5(plain, y_val), time.time()-t0,
          json.dumps({k: v for k, v in cfg.items() if k != 'dims'})), flush=True)
    np.savez('_v5_%s.npz' % name, scores=plain.astype(np.float32), val_ids=np.array(val_ids))

if __name__ == '__main__':
    main()