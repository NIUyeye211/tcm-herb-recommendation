"""v3 全量训练单个成员，保存测试集打分（供 finalize_v3.py 集成）。

用法：
    python train_v3.py --config two768 --seed 0
    python train_v3.py --config C --seed 0
"""
import argparse

import numpy as np

from data_utils import build_features, build_labels, load_bge, load_dataset
from models_v3 import FlexMLP

CONFIGS = {
    # 两层隐层（顺序验证 0.2315，v3 最佳单模型）
    'two768': dict(dims=[902, 768, 768, 805], epochs=80, batch_size=512, dropout=0.2,
                   use_bn=True, label_smoothing=0.1, record_weight=False),
    # 两层隐层 + 标签 dropout（顺序验证 0.2322，v3 最佳单模型）
    'two768_ld': dict(dims=[902, 768, 768, 805], epochs=80, batch_size=512, dropout=0.2,
                      use_bn=True, label_smoothing=0.1, record_weight=False, label_dropout=0.1),
    # v2 的单隐层配置（顺序验证 0.2298）
    'C': dict(dims=[902, 768, 805], epochs=80, batch_size=512, dropout=0.2,
              use_bn=True, label_smoothing=0.1, record_weight=False),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', choices=list(CONFIGS), required=True)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    cfg = dict(CONFIGS[args.config])
    seed = args.seed
    record_weight = cfg.pop('record_weight')
    data = load_dataset()
    symptom_bge, _ = load_bge()
    ids = data['train_ids']
    x = build_features(ids, data['features'], len(data['symptoms']), symptom_bge=symptom_bge)
    y = build_labels(ids, data['labels'], len(data['herbs']))
    sw = None
    if record_weight:
        w = np.array([1.0 / (5 + len(data['labels'][uid])) for uid in ids], dtype=np.float32)
        sw = (w / w.mean()).astype(np.float32)
    model = FlexMLP(**cfg, seed=seed).fit(x, y, sw)
    test_ids = data['test_ids']
    xt = build_features(test_ids, data['features'], len(data['symptoms']), symptom_bge=symptom_bge)
    scores = model.score(xt)
    out = '_v3_full_%s_s%d.npz' % (args.config, seed)
    np.savez(out, scores=scores.astype(np.float32), ids=np.array(test_ids))
    print('saved %s' % out, flush=True)


if __name__ == '__main__':
    main()