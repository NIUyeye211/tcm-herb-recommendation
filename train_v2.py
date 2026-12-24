"""v2 训练与打分（单个模型一个进程）。

用法：
    python train_v2.py --config C --seed 0 --split order   # 顺序验证，保存验证集打分
    python train_v2.py --config C --seed 0 --split full    # 全量训练，保存测试集打分
"""
import argparse
import time

import numpy as np

from data_utils import (build_features, build_labels, load_bge, load_dataset,
                        order_split)
from metrics import f1_at_5
from models_v2 import FlexMLP

CONFIGS = {
    # v1 的配置：无 BN、512 隐层、60 轮、batch 256、按 1/(5+|G|) 记录加权
    'A': dict(hidden=512, epochs=60, batch_size=256, dropout=0.0, bn=False, ls=0.0, record_weight=True),
    # 前次方案验证过的“BN + dropout + 余弦”配置
    'B': dict(hidden=768, epochs=80, batch_size=512, dropout=0.2, bn=True, ls=0.0, record_weight=True),
    # 在 B 上加入标签平滑、去掉记录加权（顺序验证最优）
    'C': dict(hidden=768, epochs=80, batch_size=512, dropout=0.2, bn=True, ls=0.1, record_weight=False),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', choices=list(CONFIGS), required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--split', choices=['order', 'full'], default='order')
    parser.add_argument('--effect', action='store_true')
    args = parser.parse_args()

    cfg = dict(CONFIGS[args.config])
    data = load_dataset()
    symptom_bge, _ = load_bge()
    if args.split == 'order':
        fit_ids, val_ids = order_split(data['train_ids'], 0.8)
    else:
        fit_ids, val_ids = data['train_ids'], data['test_ids']

    x_fit = build_features(fit_ids, data['features'], len(data['symptoms']), symptom_bge=symptom_bge)
    x_eval = build_features(val_ids, data['features'], len(data['symptoms']), symptom_bge=symptom_bge)
    y_fit = build_labels(fit_ids, data['labels'], len(data['herbs']))
    sw = None
    if cfg['record_weight']:
        w = np.array([1.0 / (5 + len(data['labels'][uid])) for uid in fit_ids], dtype=np.float32)
        sw = (w / w.mean()).astype(np.float32)
    effect = np.load('knowledge.npz')['herb_tfidf'] if args.effect else None

    model = FlexMLP(dims=[902, cfg['hidden'], len(data['herbs'])], epochs=cfg['epochs'],
                    batch_size=cfg['batch_size'], dropout=cfg['dropout'], use_bn=cfg['bn'],
                    seed=args.seed, label_smoothing=cfg['ls'], effect_features=effect).fit(x_fit, y_fit, sw)
    scores = model.score(x_eval)
    if args.split == 'order':
        truth = build_labels(val_ids, data['labels'], len(data['herbs']))
        print('config=%s seed=%d effect=%s order-val F1@5=%.5f' % (
            args.config, args.seed, args.effect, f1_at_5(scores, truth)), flush=True)
    else:
        print('config=%s seed=%d effect=%s 全量训练完成，已预测 %d 条测试记录' % (
            args.config, args.seed, args.effect, len(val_ids)), flush=True)
    np.savez('_v2_%s_%s_s%d%s.npz' % (args.split, args.config, args.seed, '_eff' if args.effect else ''),
             scores=scores.astype(np.float32), ids=np.array(val_ids))


if __name__ == '__main__':
    main()
