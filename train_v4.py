"""v4 全量训练：在全部 27,012 条训练记录上重训一个成员，保存测试集的 plain / TTA 打分。

用法：python train_v4.py --variant ld --seed 0
"""
import argparse

import numpy as np

from data_utils import build_features, build_labels, load_bge, load_dataset
from exp_v4 import BASE, VARIANTS
from models_v3 import FlexMLP


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', default='ld')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--tta', type=int, default=8)
    args = parser.parse_args()
    cfg = dict(BASE)
    cfg.update(VARIANTS[args.variant])
    cfg['seed'] = args.seed
    data = load_dataset()
    symptom_bge, _ = load_bge()
    ids = data['train_ids']
    x = build_features(ids, data['features'], len(data['symptoms']), symptom_bge=symptom_bge)
    y = build_labels(ids, data['labels'], len(data['herbs']))
    model = FlexMLP(**cfg).fit(x, y)
    test_ids = data['test_ids']
    xt = build_features(test_ids, data['features'], len(data['symptoms']), symptom_bge=symptom_bge)
    plain = model.score(xt)
    tta = model.score_tta(xt, passes=args.tta) if args.tta > 0 else plain
    out = '_v4_full_%s_s%d.npz' % (args.variant, args.seed)
    np.savez(out, plain=plain.astype(np.float32), tta=tta.astype(np.float32),
             ids=np.array(test_ids))
    print('saved', out, flush=True)


if __name__ == '__main__':
    main()
