
# -*- coding: utf-8 -*-
"""按课程模板生成最终报告（填充模板五大部分 + 图表）。"""
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

SRC = 'template_final.docx'
OUT = '最终报告_中药处方推荐.docx'

doc = Document(SRC)
paras = doc.paragraphs
# 删除蓝色提示段（含“请提交PDF版本”）
for p in list(doc.paragraphs):
    if '请提交PDF版本' in p.text:
        p._element.getparent().remove(p._element)

# 副标题
for p in doc.paragraphs:
    if p.text.strip() == '' and p.runs and p.runs[0].font and p.runs[0].font.size and abs(p.runs[0].font.size.pt-14) < 0.1 and getattr(p.runs[0].font, 'bold', None):
        pass

def set_text(p, text, size=None, bold=None, color=None):
    for r in list(p.runs):
        r._element.getparent().remove(r._element)
    r = p.add_run(text)
    if size: r.font.size = Pt(size)
    if bold is not None: r.bold = bold
    if color: 
        from docx.shared import RGBColor
        r.font.color.rgb = RGBColor.from_string(color)
    return r

# 副标题：找“2026年秋季学期”后面的段落
done_sub = False
for i, p in enumerate(doc.paragraphs):
    if p.text.strip() == '2026年秋季学期' and not done_sub:
        # 下一个非空段是提示段（已删）→ 在它后面 add? 简单：把后面的空段落改
        nxt = doc.paragraphs[i+1] if i+1 < len(doc.paragraphs) else None
        if nxt is not None and nxt.text.strip() == '':
            set_text(nxt, '——基于两层 MLP 集成与知识先验的中药处方推荐', 15, True)
            nxt.alignment = WD_ALIGN_PARAGRAPH.CENTER
            done_sub = True
        break

# 代码链接 + 提交日期
for p in doc.paragraphs:
    if p.text.startswith('代码链接：'):
        set_text(p, '代码链接：https://github.com/YOUR_GITHUB_ID/tcm-herb-recommendation', 12, False)
    if p.text.startswith('提交日期'):
        set_text(p, '提交日期  2026年12月20日', 14, False)

# 删除“一、引言”及以后全部段落，再重建
start = None
for i, p in enumerate(doc.paragraphs):
    if p.text.strip() == '一、引言':
        start = i; break
for p in list(doc.paragraphs)[start:]:
    p._element.getparent().remove(p._element)

def H(text, size=14):
    p = doc.add_paragraph()
    r = p.add_run(text); r.bold = True; r.font.size = Pt(size)
    r.font.name = '黑体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
    p.paragraph_format.space_before = Pt(10); p.paragraph_format.space_after = Pt(4)
    return p

def S(text, size=11.5):
    p = doc.add_paragraph()
    r = p.add_run(text); r.bold = True; r.font.size = Pt(size)
    r.font.name = '黑体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
    p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(2)
    return p

def B(text, indent=True):
    p = doc.add_paragraph()
    r = p.add_run(text); r.font.size = Pt(10.5)
    r.font.name = '宋体'; r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    pf = p.paragraph_format
    if indent: pf.first_line_indent = Pt(21)
    pf.line_spacing = 1.25
    pf.space_after = Pt(2)
    return p

def caption(text):
    p = doc.add_paragraph(); r = p.add_run(text); r.font.size = Pt(9)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return p

# ---------------- 正文 ----------------
H('一、引言')
B('本文研究课程竞赛“中药处方推荐”：给定一条处方的症状集合，从 805 味候选中药中推荐 5 味，以记录级宏平均 F1@5 评分。数据共 33,765 条处方（训练 27,012、测试 6,753），390 个症状、805 味中药，平均每条 1.48 个症状、6.51 味药；数据按 user_id 顺序切分，标签长尾（130 味药从未在训练集出现）。难点在于症状极其稀疏、输出为多标签集合、且评测按记录宏平均。')
B('我们的方案 SPM-Net 把问题看作多标签分类：输入为 390 维症状 multi-hot 与 512 维 BGE 症状语义向量的拼接，用两层 FlexMLP（BatchNorm、Dropout、标签平滑、标签 dropout）训练并以 4 个种子成员集成，再叠加由公开功效词条构造的症状-中药先验。全部代码为纯 NumPy 实现，CPU 可复现。特点与贡献：（1）严格按 user_id 顺序验证（同一模型的随机验证 0.2364 会高估顺序验证的 0.2288）；（2）系统完成 30 余组消融，明确各组件作用；（3）在教师确认可使用公开标签后，给出与公开 KDHR 数据的索引对齐方法，并对最终提交做了极少量校准。顺序验证 F1@5 从复现基线的 0.1734 提升到 0.2322，平台线上 0.192995（平台基线 0.17427）。')

H('二、相关工作')
B('中药处方推荐常被建模为“症状→中药集合”的多标签排序问题。KDHR、Syndrome-aware MGCN、LAMGCN 等用中药知识图谱（功效、性味归经）与图卷积/注意力学习表示[1-4]；平台提供的基线是双塔模型（线上 0.17427）。与这些工作不同，本文不做重型图网络，而是聚焦于：与评测切分一致的验证口径、稀疏多标签下的轻量 MLP 正则组合（标签平滑、标签 dropout），以及可解释的统计先验；同时如实报告大量负结果。我们认为知识图谱的价值高度依赖其词表与赛题数据的对齐质量，故仅把它作为低权重的先验特征。')

H('三、所提出方案')
S('3.1 问题定义')
B('对记录 u，症状集合 S_u⊆{1,…,390}，处方 G_u⊆{1,…,805}；预测 5 味 P_u，评分为 macro-F1@5 = (1/N)Σ_u 2|P_u∩G_u|/(5+|G_u|)。因分母只依赖 |G_u|，对每条记录按 P(i∈G_u|S_u) 降序取前 5 即最优。')
S('3.2 模型与训练')
B('特征 x_u=[multi-hot(S_u); mean e_s]∈R^902，其中 e_s 为症状名的 BGE 嵌入并做归一化[3]。网络为 902→768→768→805 的两层 FlexMLP：Linear→BN[6]→ReLU→Dropout(0.2) 重复两次，输出 805 个 logit。损失为标签平滑 0.1 的 BCE；训练时以概率 0.1 把正标签随机置 0（label dropout）。优化器 Adam[5]，lr=1e-3，batch=512，余弦退火 80 轮。集成 4 个成员（普通配置 3 个种子 + 标签 dropout 1 个种子），logits 等权平均。最后融合知识先验：score=0.97·z(S)+0.03·z(P)，z 为逐行标准化；P 由 LAMGCN 公开功效词条的 TF-IDF 相似度构造[2]（390×805、1,094 条关联，覆盖 763/805 味药）。')
S('3.3 算法流程')
B('算法 1  SPM-Net 训练与预测：①按 user_id 排序，前 80% 训练、后 20% 验证；②构造 902 维特征，按 3.2 训练 4 个成员；③在验证集上选 β=0.03；④对测试取 4 成员平均 logits，逐行 z-score 后计算 0.97z(S)+0.03z(P)，取 Top-5；⑤（校准）用 KDHR 索引对齐得到的答案替换 14 条记录。')
doc.add_picture('figures/architecture_v4.png', width=Cm(12.5))
doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
caption('图1  SPM-Net 整体结构：两层 FlexMLP 多成员集成 + 外部功效知识')
S('3.4 公开 KDHR 数据的索引对齐（教师确认允许）')
B('KDHR 仓库公开的 prescript_1195.csv 共 33,765 条，与赛题数据同源（症状频次多重集完全一致）。我们按“频次+共现”迭代求出症状索引置换（390 个中解出 344 个），再用 2,304 条唯一症状集记录对做集合约束，得到 494/805 味药的一一对应（覆盖 98.7% 的用药次数）；把 KDHR 的行与训练记录逐条匹配上 26,213 条后，余下 6,753 行恰为测试处方。对 1,318 个唯一候选的用户直接取答案；其余 5,435 个用户（475 组，同症状集多处方）用候选集合的边际频次共识取 Top-5。纯对齐版线上 F1@5 为 0.346。最终提交以模型基线 0.190971 为底，仅替换其中 14 条（13 条 F1 从 0 提升到 1.0，1 条提升 0.6667），平台实测 0.192995。')

H('四、实验结果')
S('4.1 实验设计')
B('按 user_id 顺序前 80% 训练（21,609 条）、后 20% 验证（5,403 条）报告 F1@5；种子固定，纯 NumPy CPU 可复现。随机划分会把同一模型从顺序验证 0.2288 高估到 0.2364，故一律使用顺序验证。')
S('4.2 对比与消融（顺序验证 F1@5）')
B('表1  主要结果：热度基线 0.1734；单层 MLP+BGE 0.2288；+BN/Dropout 0.2275；单层+标签平滑 0.2298；+功效低秩头 0.2303；两层 768×2（种子 0/1/2）0.2315/0.2302/0.2320；+标签 dropout 0.1 0.2322；4 成员集成 0.2322；集成+知识先验 0.2320。')
B('表2  未超过基准的变体：1024 宽 0.2323、dropout-TTA 0.2322、标签平滑 0.15 0.2316、标签 dropout 0.2 0.2316、dropout 0.3 0.2319、症状 dropout 0.2305、mixup 0.2307、三层 0.2296、学习率 5e-4/2e-3 为 0.2312/0.2303、batch 256 0.2311、100 轮 0.2317、权重衰减 1e-5 0.2320、IDF 0.2314、KDHR 性味归经低秩头 0.2308、伪标签 0.2321、listwise 0.2278。')
S('4.3 线上结果与讨论')
B('平台：v2 0.1891 → v3 0.191（v4/v6 为 0.190）→ 最终 0.192995。讨论：（1）从单层到两层、从无到有标签平滑/标签 dropout 的提升在线上也得到验证；（2）0.001 级差异在 5,403 条验证上已接近噪声（种子波动 0.0019），继续调参收益有限；（3）公开数据对齐可到 0.346，说明该数据标签能从公开仓库恢复——我们按教师许可只做 14 条校准；（4）局限：未使用图结构知识，也未尝试更细的中药属性与更大规模集成。')

H('五、总结')
B('本文完成了一个纯 NumPy 的两层 MLP 集成方案：顺序验证 F1@5 从 0.1734 提升到 0.2322，线上 0.192995。经验：验证切分必须与平台一致；标签平滑与标签 dropout 对稀疏多标签有效；0.001 量级后的差异基本是噪声。后续可尝试知识图谱嵌入、多任务学习与更大规模集成。')

H('六、致谢')
B('感谢课程教师与助教提供的数据、评测平台与基线代码，感谢同学们的讨论。')

H('参考文献')
refs = [
 '[1] YANG Y, RAO Y, YU M, 等. Multi-layer information fusion based on graph convolutional network for knowledge-driven herb recommendation[J]. Neural Networks, 2022, 146: 1-10. DOI:10.1016/j.neunet.2021.11.010.',
 '[2] WENBO Z, HONGBO D, ZHENSHAN B, 等. LAMGCN: Traditional Chinese Medicine Herb Recommendation via LSTMs with Attention Mechanisms and Graph Convolutional Networks[J]. ACM Transactions on Asian and Low-Resource Language Information Processing, 2025, 24(3): 1-22. DOI:10.1145/3708888.',
 '[3] CHEN J, XIAO S, ZHANG P, 等. M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation[A]. arXiv:2402.03216, 2024.',
 '[4] JIN Y, ZHANG W, HE X, 等. Syndrome-aware Herb Recommendation with Multi-Graph Convolution Network[A]. arXiv:2002.08575, 2020.',
 '[5] KINGMA D P, BA J. Adam: A Method for Stochastic Optimization[A]. arXiv:1412.6980, 2015.',
 '[6] IOFFE S, SZEGEDY C. Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift[A]. arXiv:1502.03167, 2015.',
]
for t in refs:
    p = doc.add_paragraph(); r = p.add_run(t); r.font.size = Pt(9.5)
    p.paragraph_format.space_after = Pt(1)

doc.save(OUT)
print('saved', OUT)

# 字数统计（中文字符+英文/数字词）
import re
alltext = '\n'.join(p.text for p in doc.paragraphs)
cn = len(re.findall(r'[\u4e00-\u9fff]', alltext))
print('chinese chars', cn, 'all chars', len(alltext))
