"""消融实验：在同一验证划分上比较各分支的贡献。

运行：python ablation.py --epochs 30 --seeds 3
输出：ablation_results.json（报告中的对比表由它生成）
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import train as pipeline
from data_utils import build_features, build_labels, load_bge, load_dataset, split_ids
from metrics import f1_at_5
from models import ConditionalPrior, bagged_predict, fuse
from train import DEFAULT_CONFIG, fit_neural, fit_prior, log, prior_matrix, search_weight


def popularity_scores(train_ids, data):
    counts = np.zeros(len(data['herbs']), dtype=np.float64)
    for uid in train_ids:
        counts[sorted(data['labels'][uid])] += 1.0
    return np.tile(counts, (1, 1))


def main():
    parser = argparse.ArgumentParser(description='SPM-Net 消融实验')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--hidden', type=int, default=512)
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--val-ratio', type=float, default=DEFAULT_CONFIG['val_ratio'])
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'ablation_results.json')
    args = parser.parse_args()

    config = dict(DEFAULT_CONFIG)
    config.update({'hidden': args.hidden, 'epochs': args.epochs})
    seeds = tuple(range(args.seeds))

    data = load_dataset()
    symptom_bge, _ = load_bge()
    train_ids, val_ids = split_ids(data['train_ids'], args.val_ratio, config['split_seed'])
    truth = build_labels(val_ids, data['labels'], len(data['herbs']))
    results = []

    def record(name, score, note, seconds=0.0):
        results.append({'model': name, 'f1_at_5': float(score), 'note': note,
                        'seconds': round(float(seconds), 1)})
        log('%-46s F1@5 = %.5f  %s' % (name, score, note))

    # 1) 全局流行度
    counts = np.zeros(len(data['herbs']), dtype=np.float64)
    for uid in train_ids:
        counts[sorted(data['labels'][uid])] += 1.0
    pop = np.tile(counts, (len(val_ids), 1))
    record('全局流行度（按训练集出现频次）', f1_at_5(pop, truth), '无个性化，参考下界')

    # 2) 统计先验分支
    t0 = time.time()
    prior = fit_prior(train_ids, data, config)
    prior_scores = prior_matrix(prior, val_ids, data)
    record('症状-中药条件共现先验（Prior）', f1_at_5(prior_scores, truth), 'Dirichlet 平滑，α=%.1f' % config['prior_alpha'], time.time() - t0)

    # 3) 神经分支：无 BGE
    t0 = time.time()
    config_nb = dict(config, use_bge=False)
    models_nb = fit_neural(train_ids, data, symptom_bge, config_nb, (0,))
    x_val = build_features(val_ids, data['features'], len(data['symptoms']))
    nb_scores = bagged_predict(models_nb, x_val)
    record('SPM-Net 神经分支（仅 multi-hot）', f1_at_5(nb_scores, truth), '单种子，无 BGE', time.time() - t0)

    # 4) 神经分支：含 BGE
    t0 = time.time()
    models_bge = fit_neural(train_ids, data, symptom_bge, config, (0,))
    x_val = build_features(val_ids, data['features'], len(data['symptoms']), symptom_bge=symptom_bge)
    bge_scores = bagged_predict(models_bge, x_val)
    record('SPM-Net 神经分支（multi-hot + BGE）', f1_at_5(bge_scores, truth), '单种子', time.time() - t0)

    # 5) 多种子 bagging
    t0 = time.time()
    models_bag = models_bge if args.seeds == 1 else fit_neural(train_ids, data, symptom_bge, config, seeds[1:])
    all_models = models_bag if args.seeds == 1 else models_bge + models_bag
    bag_scores = bagged_predict(all_models, x_val)
    record('SPM-Net 神经分支 + %d 种子 bagging' % args.seeds, f1_at_5(bag_scores, truth),
           '等权平均 logits', time.time() - t0)

    # 6) 先验 + 神经 融合
    weight, best, curve = search_weight(prior_scores, bag_scores, truth)
    record('SPM-Net 完整模型（先验 + 神经融合）', best, 'w=%.2f，验证集搜索' % weight)

    payload = {
        'validation': {'n_train': len(train_ids), 'n_val': len(val_ids),
                       'split_seed': config['split_seed'], 'val_ratio': args.val_ratio},
        'settings': {'epochs': args.epochs, 'hidden': args.hidden, 'seeds': args.seeds},
        'results': results,
        'fusion_curve': curve,
        'best_fusion_weight': weight,
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    log('消融结果已写入 %s' % args.output)


if __name__ == '__main__':
    main()
