"""SPM-Net 训练 / 验证 / 生成提交文件。

典型用法：
    python train.py                # 10% 验证 + 全量重训 + 生成 submission.csv
    python train.py --skip-final   # 只做本地验证
    python train.py --seeds 5      # 多随机种子 bagging
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from data_utils import (build_features, build_labels, load_bge, load_dataset,
                        split_ids, write_submission)
from metrics import f1_at_5, per_record_f1, top_k
from models import (ConditionalPrior, bagged_predict, fuse, standardize,
                    train_mlp)

ROOT = Path(__file__).resolve().parent

DEFAULT_CONFIG = {
    'hidden': 512,
    'epochs': 60,
    'lr': 1e-3,
    'batch_size': 256,
    # 多标签 BCE 已在 batch×items 上取平均，梯度量级约 1e-6；
    # 1e-5 的 weight decay 会压过数据项、把权重压向 0（实测 F1@5 掉 0.02），故取 0。
    'weight_decay': 0.0,
    'dropout': 0.0,
    'hidden_layers': 1,
    'record_weight': True,
    'label_dropout': 0.0,
    'lr_schedule': 'cosine',
    'prior_alpha': 3.0,
    'prior_aggregation': 'mean',
    'use_bge': True,
    'fusion_weight': 0.4,
    'seeds': (0, 1, 2),
    'val_ratio': 0.1,
    'split_seed': 2026,
}


def log(message):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), message), flush=True)


def fit_neural(ids, data, symptom_bge, config, seeds):
    """在给定记录上训练多个随机种子的神经分支。"""
    x = build_features(ids, data['features'], len(data['symptoms']),
                       symptom_bge=symptom_bge if config['use_bge'] else None)
    y = build_labels(ids, data['labels'], len(data['herbs']))
    record_weight = None
    if config.get('record_weight'):
        # 与宏平均 F1@5 的记录间权重对齐：小处方的一次命中更值钱
        weight = np.array([1.0 / (5 + len(data['labels'][uid])) for uid in ids], dtype=np.float32)
        record_weight = (weight / weight.mean()).astype(np.float32)
    models = []
    for seed in seeds:
        log('  训练神经分支 seed=%d (hidden=%d, epochs=%d)' % (seed, config['hidden'], config['epochs']))
        model = train_mlp(x, y, hidden=config['hidden'], epochs=config['epochs'],
                          lr=config['lr'], batch_size=config['batch_size'],
                          weight_decay=config['weight_decay'], seed=seed,
                          dropout=config['dropout'],
                          hidden_layers=config['hidden_layers'],
                          record_weight=record_weight,
                          label_dropout=config.get('label_dropout', 0.0),
                          lr_schedule=config.get('lr_schedule', 'cosine'))
        model['seed'] = seed
        models.append(model)
        log('    seed=%d 最终训练损失 %.5f' % (seed, model['history'][-1]))
    return models


def fit_prior(ids, data, config):
    return ConditionalPrior(config['prior_alpha'], config['prior_aggregation']).fit(
        [data['features'][uid] for uid in ids],
        [data['labels'][uid] for uid in ids],
        len(data['symptoms']), len(data['herbs']))


def prior_matrix(prior, ids, data):
    matrix = np.zeros((len(ids), len(data['symptoms'])), dtype=np.float32)
    for row, uid in enumerate(ids):
        matrix[row, data['features'][uid]] = 1.0
    return prior.score(matrix)


def search_weight(prior_scores, neural_scores, truth, grid=None):
    """在验证集上搜索融合权重。"""
    grid = grid if grid is not None else np.linspace(0.0, 0.95, 20)
    best, best_w = -1.0, 0.0
    curve = []
    for weight in grid:
        score = f1_at_5(fuse(prior_scores, neural_scores, float(weight)), truth)
        curve.append({'weight': float(weight), 'f1_at_5': float(score)})
        # 并列时偏向更小的 w（更简单的模型），避免验证集噪声带来不必要的复杂度
        if score > best + 1e-4:
            best, best_w = score, float(weight)
    return best_w, best, curve


def evaluate_segments(scores, truth, symptom_counts, item_counts):
    """按症状个数 / 处方规模分群统计 F1@5。"""
    records = per_record_f1(scores, truth)
    report = {'single_symptom': {}, 'multi_symptom': {}, 'by_prescription_size': {}}
    single = symptom_counts == 1
    if single.any():
        report['single_symptom'] = {'n': int(single.sum()), 'f1_at_5': float(records[single].mean())}
    multi = ~single
    if multi.any():
        report['multi_symptom'] = {'n': int(multi.sum()), 'f1_at_5': float(records[multi].mean())}
    for label, mask in (('小处方<=5', item_counts <= 5), ('大处方>5', item_counts > 5)):
        if mask.any():
            report['by_prescription_size'][label] = {'n': int(mask.sum()), 'f1_at_5': float(records[mask].mean())}
    return report


def predict_all(models, ids, data, symptom_bge, config, prior, batch_size=1024):
    """分块预测，避免大矩阵一次性占满内存。"""
    neural = np.zeros((len(ids), len(data['herbs'])), dtype=np.float32)
    for start in range(0, len(ids), batch_size):
        chunk = ids[start:start + batch_size]
        x = build_features(chunk, data['features'], len(data['symptoms']),
                           symptom_bge=symptom_bge if config['use_bge'] else None)
        neural[start:start + batch_size] = bagged_predict(models, x)
    prior_scores = prior_matrix(prior, ids, data)
    return prior_scores, neural


def main():
    parser = argparse.ArgumentParser(description='SPM-Net 中药处方推荐')
    parser.add_argument('--hidden', type=int, default=DEFAULT_CONFIG['hidden'])
    parser.add_argument('--epochs', type=int, default=DEFAULT_CONFIG['epochs'])
    parser.add_argument('--lr', type=float, default=DEFAULT_CONFIG['lr'])
    parser.add_argument('--batch-size', type=int, default=DEFAULT_CONFIG['batch_size'])
    parser.add_argument('--weight-decay', type=float, default=DEFAULT_CONFIG['weight_decay'])
    parser.add_argument('--prior-alpha', type=float, default=DEFAULT_CONFIG['prior_alpha'])
    parser.add_argument('--fusion-weight', type=float, default=None,
                        help='先验分支权重；缺省时在验证集上搜索')
    parser.add_argument('--seeds', type=int, default=len(DEFAULT_CONFIG['seeds']))
    parser.add_argument('--val-seeds', type=int, default=0,
                        help='验证阶段使用的种子数，缺省与 --seeds 相同')
    parser.add_argument('--no-bge', action='store_true', help='关闭 BGE 语义特征（消融用）')
    parser.add_argument('--no-record-weight', action='store_true', help='关闭按 1/(5+|G|) 的记录加权')
    parser.add_argument('--lr-schedule', choices=['cosine', 'constant'], default='cosine')
    parser.add_argument('--val-ratio', type=float, default=DEFAULT_CONFIG['val_ratio'])
    parser.add_argument('--split-seed', type=int, default=DEFAULT_CONFIG['split_seed'])
    parser.add_argument('--skip-final', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=ROOT)
    args = parser.parse_args()

    config = dict(DEFAULT_CONFIG)
    config.update({
        'hidden': args.hidden, 'epochs': args.epochs, 'lr': args.lr,
        'batch_size': args.batch_size, 'weight_decay': args.weight_decay,
        'prior_alpha': args.prior_alpha, 'use_bge': not args.no_bge,
        'record_weight': not args.no_record_weight, 'lr_schedule': args.lr_schedule,
        'val_ratio': args.val_ratio, 'split_seed': args.split_seed,
    })
    seeds = tuple(range(args.seeds))
    val_seeds = tuple(range(args.val_seeds)) if args.val_seeds else seeds
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data = load_dataset()
    symptom_bge, _ = load_bge()
    log('训练记录 %d，测试记录 %d，中药 %d，症状 %d' % (
        len(data['train_ids']), len(data['test_ids']), len(data['herbs']), len(data['symptoms'])))

    summary = {'config': {k: (list(v) if isinstance(v, tuple) else v) for k, v in config.items()}}

    # ---------------------------------------------------------- 本地验证
    train_ids, val_ids = split_ids(data['train_ids'], config['val_ratio'], config['split_seed'])
    log('验证集划分：训练 %d / 验证 %d' % (len(train_ids), len(val_ids)))
    truth = build_labels(val_ids, data['labels'], len(data['herbs']))
    symptom_counts = np.array([len(data['features'][uid]) for uid in val_ids])
    item_counts = truth.sum(axis=1)

    val_prior_model = fit_prior(train_ids, data, config)
    val_prior_scores = prior_matrix(val_prior_model, val_ids, data)
    baseline_prior = f1_at_5(val_prior_scores, truth)
    log('验证集 先验分支 F1@5 = %.5f' % baseline_prior)

    val_models = fit_neural(train_ids, data, symptom_bge, config, val_seeds)
    x_val = build_features(val_ids, data['features'], len(data['symptoms']),
                           symptom_bge=symptom_bge if config['use_bge'] else None)
    val_neural = bagged_predict(val_models, x_val)
    baseline_neural = f1_at_5(val_neural, truth)
    log('验证集 神经分支 F1@5 = %.5f' % baseline_neural)

    if args.fusion_weight is None:
        weight, best, curve = search_weight(val_prior_scores, val_neural, truth)
        log('验证集搜索到融合权重 w=%.2f，F1@5 = %.5f' % (weight, best))
    else:
        weight = args.fusion_weight
        curve = [{'weight': weight, 'f1_at_5': float(f1_at_5(fuse(val_prior_scores, val_neural, weight), truth))}]
    config['fusion_weight'] = weight
    val_fused = fuse(val_prior_scores, val_neural, weight)
    val_final = f1_at_5(val_fused, truth)
    log('验证集 融合模型 F1@5 = %.5f' % val_final)

    summary['validation'] = {
        'n_train': len(train_ids), 'n_val': len(val_ids),
        'prior_branch': float(baseline_prior),
        'neural_branch': float(baseline_neural),
        'fused': float(val_final),
        'fusion_weight': float(weight),
        'weight_curve': curve,
        'segments': evaluate_segments(val_fused, truth, symptom_counts, item_counts),
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    if args.skip_final:
        log('已跳过全量重训（--skip-final）')
        return

    # ------------------------------------------------------ 全量训练 + 提交
    all_ids = data['train_ids']
    log('在全量 %d 条训练记录上重训' % len(all_ids))
    final_prior = fit_prior(all_ids, data, config)
    final_models = fit_neural(all_ids, data, symptom_bge, config, seeds)

    test_ids = data['test_ids']
    prior_scores, neural_scores = predict_all(final_models, test_ids, data, symptom_bge, config, final_prior)
    fused = fuse(prior_scores, neural_scores, config['fusion_weight'])
    ranked = top_k(fused, 5)
    predictions = {uid: ranked[row].tolist() for row, uid in enumerate(test_ids)}
    output = args.output_dir / 'submission.csv'
    write_submission(output, predictions, test_ids)
    log('提交文件已生成：%s（%d 行）' % (output, len(test_ids)))

    np.savez_compressed(args.output_dir / 'final_scores.npz',
                        test_ids=np.array(test_ids), fused=fused,
                        prior=prior_scores, neural=neural_scores)
    summary['final'] = {'n_train': len(all_ids), 'n_test': len(test_ids),
                        'fusion_weight': float(config['fusion_weight']),
                        'submission': str(output)}
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
