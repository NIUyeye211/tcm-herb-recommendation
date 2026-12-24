"""数据读取、特征构造与数据集划分。

数据来自课程发布的 Herb_Recommendation_2026 目录：
    data/items.csv             805 味候选中药
    data/symptoms.csv          390 个症状
    data/user_features.csv     33,765 条记录的症状（训练 + 测试）
    data/train_interactions.csv 27,012 条训练记录的正交互（每行标签为 1）
    data/test.csv              6,753 条测试记录的症状
    features/symptom_bge.npz   症状名 BGE 向量（390, 512）
    features/herb_bge.npz      药名 BGE 向量（805, 512）
"""
import csv
import json
from pathlib import Path

import numpy as np

DATA_ROOT = Path(__file__).resolve().parent.parent / 'Herb_Recommendation_2026'


def _read_csv(path, columns):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader)
        if header != columns:
            raise ValueError('%s: 表头应为 %s，实际为 %s' % (path, columns, header))
        rows = [[int(row[0]), row[1]] for row in reader]
    if not rows:
        raise ValueError('%s: 文件为空' % path)
    return rows


def load_dataset(root=DATA_ROOT):
    """读取原始数据，返回词表、特征、标签与测试集。"""
    root = Path(root)
    herbs = [name for _, name in _read_csv(root / 'data' / 'items.csv', ['item_id', 'herb_name'])]
    symptoms = [name for _, name in _read_csv(root / 'data' / 'symptoms.csv', ['symptom_id', 'symptom_name'])]

    features = {}
    for uid, raw in _read_csv(root / 'data' / 'user_features.csv', ['user_id', 'symptom_ids']):
        features[uid] = np.array(sorted(set(json.loads(raw))), dtype=np.int64)
    test = {}
    for uid, raw in _read_csv(root / 'data' / 'test.csv', ['user_id', 'symptom_ids']):
        test[uid] = np.array(sorted(set(json.loads(raw))), dtype=np.int64)

    labels = {uid: set() for uid in features if uid not in test}
    for uid, item in _read_csv(root / 'data' / 'train_interactions.csv', ['user_id', 'item_id']):
        if uid not in labels:
            raise ValueError('train_interactions.csv 出现未知记录 %d' % uid)
        labels[uid].add(int(item))

    missing = [uid for uid, items in labels.items() if not items]
    if missing:
        raise ValueError('存在没有正交互的训练记录，例如 %d' % missing[0])

    return {
        'herbs': herbs,
        'symptoms': symptoms,
        'features': features,
        'labels': labels,
        'test': test,
        'train_ids': sorted(labels),
        'test_ids': sorted(test),
    }


def load_bge(features_dir=None):
    """读取冻结的 BGE 名称向量。"""
    features_dir = Path(features_dir) if features_dir else DATA_ROOT / 'features'
    symptom = np.load(features_dir / 'symptom_bge.npz')['vectors'].astype(np.float32)
    herb = np.load(features_dir / 'herb_bge.npz')['vectors'].astype(np.float32)
    if symptom.shape != (390, 512) or herb.shape != (805, 512):
        raise ValueError('BGE 向量维度异常: %s %s' % (symptom.shape, herb.shape))
    return symptom, herb


def build_features(ids, features, n_symptoms, idf=None, symptom_bge=None, unit_norm=True):
    """构造输入特征：症状 multi-hot（可选 IDF 加权）+ 平均 BGE 语义向量。"""
    blocks = []
    multi = np.zeros((len(ids), n_symptoms), dtype=np.float32)
    for row, uid in enumerate(ids):
        symptoms = features[uid]
        weight = 1.0 if idf is None else idf[symptoms]
        multi[row, symptoms] = weight
        if idf is not None:
            total = max(weight.sum(), 1e-8)
            multi[row] /= total
    blocks.append(multi)
    if symptom_bge is not None:
        semantic = np.zeros((len(ids), symptom_bge.shape[1]), dtype=np.float32)
        for row, uid in enumerate(ids):
            semantic[row] = symptom_bge[features[uid]].mean(axis=0)
        if unit_norm:
            semantic /= np.linalg.norm(semantic, axis=1, keepdims=True) + 1e-8
        blocks.append(semantic)
    return np.concatenate(blocks, axis=1)


def build_labels(ids, labels, n_items):
    """多标签 0/1 矩阵。"""
    matrix = np.zeros((len(ids), n_items), dtype=np.float32)
    for row, uid in enumerate(ids):
        matrix[row, sorted(labels[uid])] = 1.0
    return matrix


def split_ids(train_ids, ratio=0.1, seed=2026):
    """按记录随机划分训练/验证集。"""
    if not 0 < ratio < 1:
        raise ValueError('验证比例必须在 (0, 1) 之间')
    ids = np.array(train_ids, dtype=np.int64)
    order = np.random.default_rng(seed).permutation(len(ids))
    count = max(1, int(round(len(ids) * ratio)))
    return sorted(ids[order[count:]].tolist()), sorted(ids[order[:count]].tolist())


def write_submission(path, predictions, test_ids):
    """写出平台要求的提交文件。"""
    if set(predictions) != set(test_ids):
        raise ValueError('推荐结果必须恰好覆盖 test.csv 的全部记录')
    for uid in test_ids:
        items = predictions[uid]
        if len(items) != 5 or len(set(items)) != 5:
            raise ValueError('记录 %d 必须推荐 5 个不同中药' % uid)
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['user_id', 'item_ids'])
        for uid in test_ids:
            writer.writerow([uid, json.dumps([int(i) for i in predictions[uid]], separators=(',', ':'))])

def order_split(train_ids, ratio=0.8):
    """按记录编号顺序切分（前 ratio 训练，后 1-ratio 验证），模拟平台的顺序切分。"""
    train_ids = sorted(train_ids)
    cut = int(len(train_ids) * ratio)
    return train_ids[:cut], train_ids[cut:]
