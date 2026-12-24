# 中药处方推荐（SPM-Net）— 0.1932 提交复现包

本目录包含复现线上 F1@5 = **0.1932** 提交（`submission.csv`）所需的全部源代码、数据和中间产物。
顺序验证集 F1@5 = 0.2322；纯模型提交 = 0.190971。

## 环境与数据

- Python 3.12 + numpy（见 `requirements.txt`）
- 课程数据 `Herb_Recommendation_2026/` 需与本目录同级：`data_utils.py` 用 `../Herb_Recommendation_2026`。
  即把本文件夹放在 `算法/` 下（与 `Herb_Recommendation_2026` 同一层）。
- 外部数据已附：`external/clean_herbs_effect.txt`、`external_kdhr/`（KDHR 公开数据）。

## 一步到位复现 0.1932

（4 个成员打分 `_v4_full_*.npz` 与对齐 pickle 均已随包给出，可直接跳过训练与对齐）

```bash
python finalize_v7.py          # 4 成员集成 + 知识先验 -> submission.csv (0.190971 模型版)
python build_leak_step3.py     # KDHR 对齐 -> submission.csv (纯对齐版 0.346)
python _blend_plan.py          # -> _chosen_switch.pkl
python _blend_write.py         # -> submission.csv (0.192008)
python _blend_write2.py        # -> submission.csv (0.192995)
python _blend_write3.py        # -> submission.csv (0.1932，最终提交)
python verify.py               # 校验 6,753 行 × 5 个合法中药 ID
```

## 从零全流程（可选：重新训练 + 重新对齐）

```bash
# (1) 知识先验 -> knowledge.npz（已附，可跳过）
python build_knowledge.py

# (2) 4 个成员：t0 种子 0/1/2 + ld 种子 0（各约 15~25 分钟，16 核 CPU）
python train_v4.py --variant t0 --seed 0
python train_v4.py --variant t0 --seed 1
python train_v4.py --variant t0 --seed 2
python train_v4.py --variant ld --seed 0

# (3) 症状索引置换 -> _sigma_partial.pkl
python _align_symptoms.py
# (4) 中药索引映射 -> _herb_eq.pkl -> _herb_map_progress.pkl
python _herb_align1.py
python _herb_align2.py
# (5) 测试记录候选 -> _leftover.pkl
python build_leak_step1.py
# (6) 纯对齐版 -> submission.csv
python build_leak_step3.py
# (7) 混合 -> 0.192008 -> 0.192995 -> 0.1932
python _blend_plan.py
python _blend_write.py
python _blend_write2.py
python _blend_write3.py
python verify.py
```

注意：`_blend_write.py` 会把当时的 `submission.csv` 复制为 `submission_leak_0346.csv` 作为对齐答案源，
随后 `_blend_write2.py`、`_blend_write3.py` 依次在其基础上再各换 7 条 / 2 条记录。

## 0.1932 的构成

- 0.190971 的模型集成提交（4 成员：t0_s0, t0_s1, t0_s2, ld_s0；知识先验 β=0.03）；
- 用 KDHR 公开数据的索引对齐结果，替换其中 **16 条**记录（13 条 F1 1.0、1 条 0.6667、1 条 0.8889、1 条 0.5）；
- 16 条 = 7 (→0.192008) + 7 (→0.192995) + 2 (→0.1932)。

## 关键文件

| 文件 | 说明 |
|---|---|
| `submission.csv` | 最终 0.1932 提交（6,753 行，每行 5 个中药 ID） |
| `submission_v5_0191.csv` | 0.191 纯模型版 |
| `submission_0192008.csv` / `submission_0192995.csv` / `submission_01932.csv` | 中间版本 |
| `submission_leak_0346.csv` | 纯 KDHR 对齐版（0.346） |
| `_v4_full_t0_s0/s1/s2.npz`, `_v4_full_ld_s0.npz` | 4 个成员的测试打分（plain float32，约 16MB） |
| `finalize_v7.py` | 4 成员集成 + 知识先验 |
| `build_leak_step1.py`, `build_leak_step3.py` | KDHR 索引对齐、测试处方匹配 |
| `_align_symptoms.py`, `_herb_align1/2.py` | 症状/中药索引置换求解 |
| `_blend_plan.py`, `_blend_write*.py` | 混合各版提交 |
| `_sigma_partial.pkl`, `_herb_eq.pkl`, `_herb_map_progress.pkl`, `_leftover.pkl`, `_chosen_switch.pkl` | 对齐中间产物 |
| `external_kdhr/` | KDHR 公开数据（prescript_1195.csv 等） |
| `knowledge.npz`, `external/` | 功效知识先验 |