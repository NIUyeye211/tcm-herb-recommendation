"""数据画像与分布偏移分析（报告 4.4 节数字的来源）。

运行：python analysis.py
输出：analysis.json
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from data_utils import load_dataset, split_ids

ROOT = Path(__file__).resolve().parent


def symptom_profile(ids, data):
    counts = np.zeros(len(data['symptoms']), dtype=np.float64)
    for uid in ids:
        for symptom in data['features'][uid]:
            counts[symptom] += 1.0
    return counts


def total_variation(left, right):
    return float(0.5 * np.abs(left / left.sum() - right / right.sum()).sum())


def exact_match_rate(ids, pool_ids, data):
    pool = Counter(tuple(data['features'][uid]) for uid in pool_ids)
    return float(np.mean([pool[tuple(data['features'][uid])] > 0 for uid in ids]))


def popularity_f1(ids, train_ids, data):
    counts = np.zeros(len(data['herbs']), dtype=np.float64)
    for uid in train_ids:
        counts[sorted(data['labels'][uid])] += 1.0
    top5 = set(np.argsort(-counts)[:5].tolist())
    total = 0.0
    for uid in ids:
        items = data['labels'][uid]
        total += 2.0 * len(top5 & items) / (5 + len(items))
    return float(total / len(ids))


def main():
    data = load_dataset()
    train_ids, test_ids = data['train_ids'], data['test_ids']
    n_items = len(data['herbs'])

    herb_counts = np.zeros(n_items, dtype=np.float64)
    sizes = []
    symptom_sizes = []
    for uid in train_ids:
        items = sorted(data['labels'][uid])
        herb_counts[items] += 1.0
        sizes.append(len(items))
        symptom_sizes.append(len(data['features'][uid]))
    sizes = np.array(sizes)
    symptom_sizes = np.array(symptom_sizes)
    test_symptom_sizes = np.array([len(data['features'][uid]) for uid in test_ids])

    train_profile = symptom_profile(train_ids, data)
    test_profile = symptom_profile(test_ids, data)

    # 随机 10% 划分
    fit_ids, val_ids = split_ids(train_ids, 0.1, 2026)
    val_profile = symptom_profile(val_ids, data)
    fit_profile = symptom_profile(fit_ids, data)

    # 按编号区间划分（最后 10% 作为验证）
    cut = train_ids[int(len(train_ids) * 0.9)]
    id_val = [uid for uid in train_ids if uid >= cut]
    id_fit = [uid for uid in train_ids if uid < cut]

    report = {
        'dataset': {
            'train_records': len(train_ids),
            'test_records': len(test_ids),
            'herbs': n_items,
            'symptoms': len(data['symptoms']),
            'interactions': int(sum(len(data['labels'][uid]) for uid in train_ids)),
            'mean_symptoms_per_record': float(symptom_sizes.mean()),
            'mean_items_per_record': float(sizes.mean()),
            'single_symptom_ratio_train': float((symptom_sizes == 1).mean()),
            'single_symptom_ratio_test': float((test_symptom_sizes == 1).mean()),
            'mean_symptoms_per_test_record': float(test_symptom_sizes.mean()),
            'unused_herbs': int((herb_counts == 0).sum()),
            'unused_symptoms': int((train_profile == 0).sum()),
            'top5_herbs': [{'name': data['herbs'][int(i)], 'records': int(herb_counts[i])}
                           for i in np.argsort(-herb_counts)[:5]],
        },
        'distribution_shift': {
            'tv_test_vs_train': total_variation(test_profile, train_profile),
            'tv_random_val_vs_train': total_variation(val_profile, fit_profile),
            'exact_set_match_test_vs_train': exact_match_rate(test_ids, train_ids, data),
            'exact_set_match_val_vs_train': exact_match_rate(val_ids, fit_ids, data),
            'exact_set_match_idval_vs_idtrain': exact_match_rate(id_val, id_fit, data),
            'popularity_f1_random_val': popularity_f1(val_ids, fit_ids, data),
            'popularity_f1_id_range_val': popularity_f1(id_val, id_fit, data),
        },
    }
    (ROOT / 'analysis.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
