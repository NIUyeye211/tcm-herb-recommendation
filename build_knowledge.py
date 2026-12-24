"""构建外部中药功效知识特征（来自公开仓库 Sporot/LAMGCN 的 clean_herbs_effect.txt）。

数据来源：
    https://github.com/Sporot/LAMGCN/blob/master/data/GCN_herb/clean_herbs_effect.txt
    该文件给出 806 味中药的功效/主治词条（如"补脾益气 清热解毒 祛痰止咳"），
    与赛题候选表 805 味中药有 734 味可直接按名称匹配，其余通过常见别名补全。

产物（knowledge.npz）：
    herb_tfidf  [805, V]   中药 × 功效词条 TF-IDF 矩阵（L2 归一化）
    terms       [V]        词条表
    symptom_herb_prior [390, 805]  症状名与功效词条匹配得到的症状—中药“软”关联矩阵
    coverage    [805]      是否匹配到外部知识的标记
"""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from data_utils import load_dataset

ROOT = Path(__file__).resolve().parent
KNOWLEDGE_FILE = ROOT / 'external' / 'clean_herbs_effect.txt'

# 赛题药名 -> 知识文件中的规范名（人工核对过别名）
ALIASES = {
    '藿香': '广藿香', '益智仁': '益智', '代赭石': '赭石', '杏仁': '苦杏仁',
    '麦门冬': '麦冬', '天门冬': '天冬', '白豆蔻': '豆蔻', '芙蓉叶': '木芙蓉叶',
    '白芥子': '芥子', '大戟': '红大戟', '茵陈蒿': '茵陈', '石莲子': '莲子',
    '鹿角霜': '鹿角', '贯众': '绵马贯众', '桑椹子': '桑椹', '人工牛黄': '牛黄',
    '鳖甲胶': '鳖甲', '榧': '榧子', '白果叶': '白果', '佛手花': '佛手',
    '夜交藤': '首乌藤', '凤眼草': '猫眼草', '扁豆衣': '白扁豆', '扁豆花': '白扁豆',
    '柿霜': '柿霜', '西瓜霜': '西瓜', '蚕豆花': '蚕豆', '韭子': '韭菜子',
    '沙参': '南沙参', '藏青果': '青果', '荸荠': '荸荠', '梨': '梨',
    '桃': '桃仁', '橘络': '橘络', '白石英': '白石英', '明矾': '白矾',
}


def load_effect_table():
    rows = [line.split('\t') for line in KNOWLEDGE_FILE.read_text(encoding='utf-8').splitlines() if line.strip()]
    table = {}
    for row in rows:
        name = row[0].strip()
        terms = ' '.join(x.strip() for x in row[1:] if x.strip()).split()
        table[name] = terms
    return table


def herb_terms(table, herbs):
    matched, coverage = {}, np.zeros(len(herbs), dtype=np.int32)
    for index, name in enumerate(herbs):
        key = name if name in table else ALIASES.get(name)
        if key in table:
            matched[index] = table[key]
            coverage[index] = 1
    return matched, coverage


def build_tfidf(matched, n_terms):
    vocab = sorted({t for terms in matched.values() for t in terms})
    index = {t: i for i, t in enumerate(vocab)}
    matrix = np.zeros((n_terms, len(vocab)), dtype=np.float32)
    for herb, terms in matched.items():
        for t in set(terms):
            matrix[herb, index[t]] = 1.0
    df = (matrix > 0).sum(axis=0)
    idf = np.log((1 + n_terms) / (1 + df)) + 1.0
    matrix *= idf.astype(np.float32)
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix /= np.maximum(norm, 1e-8)
    return matrix, vocab


def build_symptom_prior(matched, symptoms, herbs):
    """症状名与功效词条做（子串）匹配，得到症状 x 中药的 0/1 关联矩阵。"""
    n_sym, n_herb = len(symptoms), len(herbs)
    prior = np.zeros((n_sym, n_herb), dtype=np.float32)
    for s_index, symptom in enumerate(symptoms):
        if len(symptom) < 2:
            continue
        for h_index, terms in matched.items():
            for t in terms:
                if symptom in t or (len(t) >= 2 and t in symptom):
                    prior[s_index, h_index] = 1.0
                    break
    return prior


def main():
    data = load_dataset()
    herbs, symptoms = data['herbs'], data['symptoms']
    table = load_effect_table()
    matched, coverage = herb_terms(table, herbs)
    matrix, vocab = build_tfidf(matched, len(herbs))
    prior = build_symptom_prior(matched, symptoms, herbs)
    np.savez_compressed(ROOT / 'knowledge.npz', herb_tfidf=matrix,
                        terms=np.array(vocab), symptom_herb_prior=prior,
                        coverage=coverage)
    stats = {
        'knowledge_herbs': len(table),
        'matched_herbs': int(coverage.sum()),
        'coverage_ratio': float(coverage.mean()),
        'vocabulary': len(vocab),
        'symptom_herb_pairs': int(prior.sum()),
        'symptoms_with_any_prior': int((prior.sum(axis=1) > 0).sum()),
        'herbs_covered_by_prior': int((prior.sum(axis=0) > 0).sum()),
    }
    (ROOT / 'knowledge_stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
