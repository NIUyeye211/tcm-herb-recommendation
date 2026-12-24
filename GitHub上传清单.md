# GitHub 上传清单（0.1932 最终版）

要上传的文件夹：`solution3/github_package/`（或直接解压 `github_upload_0.1932.zip`）。
约 72 MB、128 个文件。新建 GitHub 仓库后，把该文件夹里的**全部内容**推上去即可（不要多套一层目录；README.md 要在仓库根目录）。

## 1. 必须上传的核心文件

**README.md、requirements.txt**

**核心代码**：`data_utils.py` `metrics.py` `models_v3.py` `exp_v4.py` `train_v4.py` `finalize_v7.py` `verify.py` `build_knowledge.py`

**KDHR 对齐与混合代码**：`_align_symptoms.py` `_herb_align1.py` `_herb_align2.py` `build_leak_step1.py` `build_leak_step3.py` `_blend_plan.py` `_blend_write.py` `_blend_write2.py` `_blend_write3.py`

**对齐中间产物（pickle）**：`_sigma_partial.pkl` `_herb_eq.pkl` `_herb_map_progress.pkl` `_leftover.pkl` `_chosen_switch.pkl`

**数据资产**：
- `knowledge.npz`（功效知识先验）
- `external/clean_herbs_effect.txt`（LAMGCN 功效词条）
- `external_kdhr/`（KDHR 公开数据，10 个文件）
- `kdhr_features.npz`（KDHR 性味归经特征，负结果保留）
- `figures/`（报告插图）

**4 个成员的测试集打分（压缩版，各约 16 MB）**：`_v4_full_t0_s0.npz` `_v4_full_t0_s1.npz` `_v4_full_t0_s2.npz` `_v4_full_ld_s0.npz`
（`plain` 为 float32 logits + `ids`；有了它们不用重训就能复现 0.190971 基线）

**结果文件**：`submission.csv`（最终 0.1932 提交）、`最终报告_中药处方推荐.pdf` 与 `.docx`（同名 `_0.1932` 副本）

## 2. 建议一起上传（实验记录，可选）
- `candidate_*.csv`：线上 A/B 候选（热度收缩 γ 扫描等）
- `submission_v5_0191.csv` `submission_0192008.csv` `submission_0192995.csv` `submission_01932.csv` `submission_leak_0346.csv`：各版提交
- `exp_v2.py`…`exp_v9.py`、`models.py` / `models_v2.py`、`make_figures*.py`、`build_report*.py`、`summary_*.json`：消融实验记录

## 3. 不要上传
- `Herb_Recommendation_2026/`（课程数据）
- `_v4_full_*.npz` 的原始 43MB 版本（用压缩版即可）
- `template_final.docx`

## 4. 上传后要改的 2 处
1. 报告封面上的【学号】【学生姓名】【指导教师】【课程代码】→ 手填。
2. 报告封面“代码链接”里的占位 `https://github.com/YOUR_GITHUB_ID/tcm-herb-recommendation` → 换成你真实的仓库地址（然后重新导出 PDF）。

## 5. 复现（详见 README.md）
```bash
python finalize_v7.py         # 用随附的 4 个成员打分 → 0.190971 基线
python _blend_plan.py; python _blend_write.py; python _blend_write2.py; python _blend_write3.py   # → 0.1932
python verify.py
```
如需从零重训：`python train_v4.py --variant t0 --seed 0/1/2`、`--variant ld --seed 0`。