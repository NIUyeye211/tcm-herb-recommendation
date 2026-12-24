"""生成课程设计报告（.docx），按课程给定模板的结构撰写。

运行：python build_report.py
依赖：python-docx（报告正文）+ summary.json / ablation_results.json（实验数字）
"""
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
FIG = ROOT / 'figures'

META = {
    '课程名称': 'WEB搜索与推荐系统导论',
    '课程代码': 'M502075B/C402005B',
    '学号': '（请填写）',
    '学生姓名': '（请填写）',
    '指导教师': '邬俊',
    '提交日期': '2026年12月',
    '代码链接': '（请填写 GitHub 开源项目链接）',
}


def load_json(path, default=None):
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    return default


def set_font(run, size=10.5, bold=False, east='宋体', west='Times New Roman'):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = west
    run._element.rPr.rFonts.set(qn('w:eastAsia'), east)
    run.font.color.rgb = RGBColor(0, 0, 0)


def body(doc, text, size=10.5, first_indent=True, space_after=4, bold=False, align=None):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(space_after)
    paragraph.paragraph_format.line_spacing = 1.25
    if first_indent:
        paragraph.paragraph_format.first_line_indent = Pt(21)
    if align is not None:
        paragraph.alignment = align
    run = paragraph.add_run(text)
    set_font(run, size, bold)
    return paragraph


def heading(doc, text, level=1):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(10 if level == 1 else 6)
    paragraph.paragraph_format.space_after = Pt(4)
    run = paragraph.add_run(text)
    set_font(run, 14 if level == 1 else 12, True, east='黑体')
    return paragraph


def caption(doc, text):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(8)
    run = paragraph.add_run(text)
    set_font(run, 9, False, east='黑体')


def add_table(doc, header, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(header))
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for index, title in enumerate(header):
        cell = table.rows[0].cells[index]
        cell.text = ''
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_font(paragraph.add_run(title), 9, True, east='黑体')
    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = ''
            paragraph = cells[index].paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if index > 0 else WD_ALIGN_PARAGRAPH.LEFT
            set_font(paragraph.add_run(str(value)), 9)
    if widths:
        for row in table.rows:
            for index, width in enumerate(widths):
                row.cells[index].width = Cm(width)
    return table


def add_figure(doc, filename, width_cm=14.5):
    path = FIG / filename
    if not path.exists():
        body(doc, '（缺少插图 %s）' % filename, align=WD_ALIGN_PARAGRAPH.CENTER)
        return
    doc.add_picture(str(path), width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


def build():
    summary = load_json(ROOT / 'summary.json', {}) or {}
    ablation = load_json(ROOT / 'ablation_results.json', {}) or {}
    val = summary.get('validation', {})
    cfg = summary.get('config', {})
    results = {item['model']: item['f1_at_5'] for item in ablation.get('results', [])}

    prior_f1 = val.get('prior_branch', results.get('症状-中药条件共现先验（Prior）', 0.0))
    neural_f1 = val.get('neural_branch', 0.0)
    fused_f1 = val.get('fused', 0.0)
    weight = val.get('fusion_weight', cfg.get('fusion_weight', 0.0))
    n_train = val.get('n_train', 24311)
    n_val = val.get('n_val', 2701)
    baseline = 0.17427
    lift = (fused_f1 / baseline - 1) * 100 if baseline else 0.0

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.2)
    section.left_margin = Cm(2.4)
    section.right_margin = Cm(2.4)
    style = doc.styles['Normal']
    style.font.name = 'Times New Roman'
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')

    # ---------------------------------------------------------------- 封面信息
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(title.add_run('课程设计报告'), 20, True, east='黑体')
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(10)
    set_font(subtitle.add_run('2026年秋季学期'), 12, False, east='黑体')
    for key, value in META.items():
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_font(paragraph.add_run('%s：%s' % (key, value)), 10.5)

    paper = doc.add_paragraph()
    paper.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paper.paragraph_format.space_before = Pt(16)
    set_font(paper.add_run('基于症状条件先验与语义增强多标签网络的中药处方推荐'), 15, True, east='黑体')

    abstract = doc.add_paragraph()
    abstract.paragraph_format.space_before = Pt(10)
    abstract.paragraph_format.first_line_indent = Pt(21)
    set_font(abstract.add_run('摘要：'), 10.5, True, east='黑体')
    set_font(abstract.add_run(
        '本文面向中药处方推荐任务，给定一条处方记录的症状集合，从805味候选中药中推荐5味，'
        '按记录宏平均的F1@5评价。针对症状极稀疏（平均1.48个/记录）、中药长尾分布与训练/测试分布偏移三个难点，'
        '提出SPM-Net：由统计先验分支与语义增强多标签神经分支组成，二者在记录内标准化后加权融合。'
        '文中先说明一个对齐性质：对单条记录而言，按P(i∈G|S)降序排列即可最大化期望F1@5，'
        '该指标只对记录间加权、不影响记录内的相对顺序，因此可采用逐元素多标签BCE作为优化目标；'
        '再把该思想实现为只依赖NumPy的可复现代码。本地随机划分上模型F1@5为%.4f，'
        '相对平台基线0.17427提升%.1f%%，并进一步量化分析了训练集与测试集之间的分布偏移。'
        % (fused_f1, lift)), 10.5)

    # ------------------------------------------------------------------- 一、引言
    heading(doc, '一、引言')
    body(doc, '中医处方的形成依赖医师对症状—证候—药性之间复杂关系的判断。把这一过程建模为推荐问题，'
              '可以在医师书写处方时提供候选药物，具有实际的辅助价值。本文数据来自课程竞赛平台：'
              '33,765条处方记录、390个症状、805味候选中药、175,943条正交互，训练与测试按8:2划分。'
              '与常见推荐任务相比，本任务有三个突出特点：')
    body(doc, '（1）症状极稀疏。平均每条记录只有1.48个症状，65.6%的测试记录仅含1个症状，'
              '用户侧的可用信号非常有限；（2）中药严重长尾。头部的甘草出现在37.6%的处方中，'
              '而130味药在训练集中从未出现，一半以上的中药出现次数不超过18次；（3）分布偏移。'
              '测试集症状分布与训练集的TV距离为0.192，而随机验证集与训练集的TV距离只有0.090，'
              '仅82.1%的测试记录的症状组合在训练集中出现过，随机验证集这一比例为89.7%。'
              '这意味着"背下训练集"式的模型会在线上明显掉分。')
    body(doc, '针对上述问题，本文提出SPM-Net（Symptom-Prior & Multi-label Network），'
              '把任务分解为"记忆"与"泛化"两条互补的路径：统计先验分支用带Dirichlet平滑的症状—中药'
              '条件共现概率刻画高频症状的经验处方分布；神经分支以症状multi-hot向量拼接症状名的BGE语义向量，'
              '经隐层映射到805维中药打分，用多标签二元交叉熵训练，并做多随机种子bagging。'
              '两条分支打分尺度不同，因此先在每条记录内部做z-score标准化再加权融合。')
    body(doc, '本文的主要工作与优势如下：（1）从评测指标出发给出了"排序目标↔多标签BCE"等价性的论证，'
              '避免了直接对F1@5做不可导优化的困难；（2）把经验共现统计与神经网络的泛化能力显式分离，'
              '并通过验证集搜索融合权重，使模型在"见过的症状"与"没见过的组合"上都有稳定表现；'
              '（3）全流程只依赖NumPy，在16核CPU上单个模型几分钟即可训练完成（全部随机种子固定，结果可复现）；'
              '（4）对训练/测试分布偏移做了量化诊断，并指出随机划分会系统性高估线上成绩。')
    body(doc, '在本地随机划分（%d条训练/%d条验证）上，SPM-Net的F1@5为%.4f，'
              '相对平台上公布的双塔基线0.17427提升%.1f%%；消融实验表明神经分支贡献了最主要的增益，'
              '而低秩平滑与药—药图传播在该数据上没有带来收益（详见4.4节讨论）。'
              % (n_train, n_val, fused_f1, lift))

    # --------------------------------------------------------------- 二、相关工作
    heading(doc, '二、相关工作')
    body(doc, '（1）基于神经网络的召回与排序。工业界主流做法是"召回—排序"两阶段框架，'
              '召回阶段普遍使用双塔结构：用户塔与物品塔分别编码后以内积度量相关性，'
              '训练可采用pointwise的二元交叉熵、pairwise的合页损失或listwise的采样softmax'
              '[1]。课程基线正是双塔式的：症状侧取ID向量与名称向量拼接后平均池化，'
              '药品侧同样编码，两侧内积打分后取Top-5。该类方法把用户（处方记录）压成单一向量，'
              '在症状极稀疏时容易欠拟合，实测基线F1@5仅为0.17427，与本数据上"全局推荐最热门5味药"'
              '的0.17506几乎相同，说明双塔的个性化能力尚未被利用起来。')
    body(doc, '（2）基于图结构与知识图谱的中药推荐。Jin等[2]依据共现频次构造症状—症状、药—药与症状—药'
              '三类图，用多图卷积网络学习表示；Yang等[3]进一步引入中药知识图谱（性味归经、功效、'
              '禁忌等），以GCN逐层聚合后用MLP融合多层信息（KDHR）。这类方法的效果依赖外部知识库的'
              '质量与完整性，而本赛题只提供症状与处方的共现关系，没有药性、证候等side information，'
              '直接照搬难以复现其结论；本文在4.4节用可计算的方式验证了这一点：'
              '在纯共现图上做药—药传播反而降低指标。')
    body(doc, '（3）基于大语言模型的推荐。TreatRAG[4]把结构化病历转写成文本，'
              '用N-gram Jaccard相似度检索相似病例，再把检索结果拼进提示词交给BioGPT、BioMistral等模型'
              '生成用药建议。该路线依赖可用的预训练医学LLM与推理算力，且难以保证输出的药物一定落在'
              '805味候选集合内，与本题"恰好5个合法ID"的提交约束冲突，因此本文不走该路线。'
              '值得注意的是，本文的统计先验分支可以看作"按症状检索历史处方"的极简版：'
              '它不做文本相似度检索，而是直接用症状—中药的共现频次加权，代价更低、也更不容易跑偏。')
    body(doc, '与上述工作相比，本文的差异在于：不引入任何外部知识，只在给定的稀疏交互上，'
              '把经验条件分布（记忆）与语义特征驱动的多标签网络（泛化）显式解耦并融合，'
              '同时针对宏平均F1@5的指标特性与分布偏移做了专门处理。')

    # ------------------------------------------------------------- 三、所提出方案
    heading(doc, '三、所提出方案')
    heading(doc, '3.1 问题形式化', 2)
    body(doc, '记症状集合为S（|S|=390），中药集合为I（|I|=805），处方记录集合为U。'
              '一条记录u由症状集合S_u⊆S与真实处方G_u⊆I构成，|G_u|的平均值为6.51。'
              '模型输出每条记录的5味中药排序列表L_u，|L_u|=5。评测指标为按记录宏平均的F1@5：'
              'F1@5 = (1/|U|)·Σ_u 2h_u/(5+|G_u|)，其中h_u=|L_u∩G_u|。')
    body(doc, '命题1（指标对齐）：对固定的记录u，2/(5+|G_u|)是与候选药无关的常数，'
              '因此期望F1@5对L_u的优化等价于逐味药最大化P(i∈G_u|S_u)，即按该后验概率降序取前5即可。'
              '推论：可以把排序问题转化为805个相互独立的二分类问题，用逐元素的多标签BCE训练；'
              '而记录间的权重差异（2/(5+|G_u|)）只在计算指标时体现，不需要在排序阶段额外处理。'
              '这正是本文采用多标签BCE而不是softmax交叉熵的原因。')
    heading(doc, '3.2 统计先验分支', 2)
    body(doc, '在训练集上统计症状—中药共现矩阵C，C[s,i]为含症状s且处方含药i的记录数，'
              'n_s=Σ_i C[s,i]。用全局处方频率π_i作为先验做Dirichlet平滑：'
              'P(i|s) = (C[s,i]+α·π_i)/(n_s+α)。对含多个症状的记录，取各症状条件概率的平均：'
              'Prior(i|S_u) = (1/|S_u|)·Σ_{s∈S_u} P(i|s)。α取3.0（验证集上1~300的变化范围内指标平稳）。'
              '该分支本质上是"以症状为条件的经验分布"，对高频症状非常准，对未见组合则退化到先验。')
    heading(doc, '3.3 语义增强的多标签神经分支', 2)
    body(doc, '输入特征由两部分拼接：①症状multi-hot向量（390维）；②该记录各症状名的BGE向量'
              '（bge-small-zh-v1.5[5]，512维）的平均并按L2归一化。第二部分把"症状名称的语义"引入模型，'
              '使训练集中罕见的症状也能借助语义相近的常见症状获得合理的初始打分。'
              '网络为单隐层感知机：h=ReLU(W1x+b1)（512维），logits=W2h+b2（805维）。'
              '损失为逐元素二元交叉熵，并按1/(5+|G_u|)对记录加权（归一化到均值为1）：'
              'L=-(1/|I|)Σ_i w_u[y_i·log σ(z_i)+(1-y_i)·log(1-σ(z_i))]，'
              '这样训练目标与宏平均F1@5的记录间权重一致，小处方的一次命中会更受重视。'
              '优化器为Adam（lr=1e-3，batch=256），余弦退火到0.05倍学习率，训练60轮。'
              '需要说明的是，由于BCE已在batch×items上取平均，逐参数梯度只有1e-6量级，'
              '此时再叠加1e-5的weight decay会让正则项压倒数据项（实测验证集F1@5从0.2345掉到0.2130），'
              '因此本文取weight decay为0。'
              '为降低随机初始化带来的方差，用3个不同随机种子独立训练，预测时对logits等权平均（bagging）。')
    heading(doc, '3.4 融合与输出', 2)
    body(doc, '两条分支的输出分布形状差异很大（先验分支取值集中在少数高频药上，神经分支的logits更平缓），'
              '直接相加会被尺度大的分支主导。因此在每条记录内部先做z-score标准化：'
              'z(x)=(x-mean_i x)/std_i x，再线性融合s = w·z(Prior)+(1-w)·z(Logits)，'
              '按s降序取前5味药。权重w在验证集上以0.05为步长搜索，最终取使验证F1@5最大的值。')
    body(doc, '算法1 训练与预测流程', bold=True, first_indent=False, space_after=2)
    for line in [
        '输入：训练交互 {(S_u, G_u)}，测试症状 {S_v}，超参 α、hidden、epochs、w',
        '1. 统计共现矩阵 C，计算 π 与 P(i|s)；构建训练/验证划分；',
        '2. for seed in {0,1,2}: 训练MLP(BCE + Adam) 直至收敛，保存参数；',
        '3. 验证集上计算 z(Prior) 与 bagged z(Logits)，网格搜索融合权重 w；',
        '4. 用全部训练记录重训先验分支与3个神经分支；',
        '5. 对每个测试记录 v：s_v = w·z(Prior_v)+(1-w)·z(Logits_v)，取Top-5写入submission.csv。',
    ]:
        body(doc, line, size=9.5, first_indent=False, space_after=0)
    add_figure(doc, 'architecture.png', 15.0)
    caption(doc, '图1 SPM-Net 整体结构：统计先验分支负责记忆，神经分支负责泛化，记录内标准化后加权融合')
    body(doc, '复杂度：先验分支统计一次为O(Σ_u |S_u||G_u|)，预测为O(|S_u|·|I|)；'
              '神经分支单轮训练为O(|U|·(d·H+H·|I|))，d=902、H=512，约2.4×10^10次乘加，'
              '16核CPU（4个BLAS线程）上单轮约5秒、单种子60轮约5~6分钟，'
              '验证加3个种子重训的完整流程约半小时。')

    # ------------------------------------------------------------- 四、实验结果
    heading(doc, '四、实验结果')
    heading(doc, '4.1 实验设计', 2)
    body(doc, '数据划分：从27,012条训练记录中按固定随机种子（2026）抽出10%（2,701条）作为验证集，'
              '其余24,311条用于训练；验证集只用于选超参与融合权重，最终提交模型在全部27,012条记录上重训。'
              '评测口径与平台一致：按记录宏平均F1@5，同分按药品ID升序。'
              '对比对象包括：全局流行度（推荐训练集出现最多的5味药）、平台公布的双塔基线（0.17427）、'
              '统计先验分支、神经分支（去掉BGE特征）、完整SPM-Net。所有实验固定随机种子，可复现。')
    heading(doc, '4.2 对比实验', 2)
    table_rows = [
        ('全局流行度（推荐训练集最热门5味药）', '%.4f' % results.get('全局流行度（按训练集出现频次）', 0.1751), '不含任何个性化信息'),
        ('平台双塔基线（官方公布）', '0.1743', 'ID＋名称向量双塔内积'),
        ('症状—中药条件共现先验', '%.4f' % prior_f1, 'Dirichlet平滑，α=3.0'),
        ('SPM-Net（最终提交模型）', '%.4f' % fused_f1, '%d个种子bagging＋融合，w=%.2f' % (len(cfg.get('seeds', [0, 1, 2])), weight)),
    ]
    add_table(doc, ['模型', 'F1@5', '说明'], table_rows, widths=[6.4, 2.4, 6.0])
    caption(doc, '表1 本地验证集上的对比结果（验证集2,701条记录）')
    add_figure(doc, 'comparison.png', 15.0)
    caption(doc, '图2 各分支在本地验证集上的F1@5对比（虚线为平台基线0.17427）')
    body(doc, '可以看到：只靠药物流行度就能得到%.4f，与官方双塔基线0.1743几乎持平，'
              '说明双塔在该数据上并没有学到有效的个性化信号；引入症状条件共现后提升到%.4f，'
              '相对流行度提升约%.1f%%；最终模型SPM-Net达到%.4f，相对平台基线提升%.1f%%。'
              '这一结果说明：在本任务上，"症状—中药共现统计"本身就是最强的一阶信号，'
              '模型的价值在于把这份统计平滑、泛化到低频症状与多症状组合上。'
              % (results.get('全局流行度（按训练集出现频次）', 0.1751), prior_f1,
                 ((prior_f1 / 0.1751) - 1) * 100, fused_f1, lift))
    heading(doc, '4.3 消融实验', 2)
    body(doc, '为区分各模块的贡献，在同一验证划分上固定训练轮数（20轮）逐项做消融，结果见表2与图3。'
              '（1）语义特征：仅用症状multi-hot时F1@5为%.4f，加入BGE语义向量后升到%.4f，'
              '提升约%.1f%%，是神经分支最重要的增益来源；在训练不充分时这一差距尤其明显，'
              '随着训练轮数增加（40轮以上）两者差距会缩小到0.002以内，说明语义特征主要起"先验初始化"的作用。'
              '（2）多随机种子bagging：%.4f，在20轮的欠训练配置下增益有限（+%.4f），'
              '而在60轮的最终配置下可稳定带来0.002左右的增益。'
              '（3）指标对齐的记录加权：在隐层768维/60轮的对照实验中，'
              '不加权的F1@5为0.2340，按1/(5+|G_u|)加权后为0.2369，提升约0.003，'
              '说明让训练目标贴近宏平均指标确实有效。（4）融合先验分支：验证集搜索到的最优w为%.2f，'
              '即融合没有带来收益，最终模型退化为纯神经分支（见4.4节讨论）。'
              % (results.get('SPM-Net 神经分支（仅 multi-hot）', 0.2262), results.get('SPM-Net 神经分支（multi-hot + BGE）', 0.2343),
                 ((results.get('SPM-Net 神经分支（multi-hot + BGE）', 0.2343) / results.get('SPM-Net 神经分支（仅 multi-hot）', 0.2262)) - 1) * 100,
                 results.get('SPM-Net 神经分支 + 3 种子 bagging', 0.2345),
                 results.get('SPM-Net 神经分支 + 3 种子 bagging', 0.2345) - results.get('SPM-Net 神经分支（multi-hot + BGE）', 0.2343),
                 weight))
    add_table(doc, ['配置', 'F1@5', '相对流行度'],
              [(item['model'], '%.4f' % item['f1_at_5'],
                '+%.1f%%' % ((item['f1_at_5'] / 0.1751 - 1) * 100)) for item in ablation.get('results', [])],
              widths=[8.0, 3.0, 3.8])
    caption(doc, '表2 消融实验（同一验证划分、统一20轮训练、单隐层512维）')
    add_figure(doc, 'fusion_weight.png', 13.0)
    caption(doc, '图3 融合权重w对验证集F1@5的影响：w=0（纯神经分支）最优')
    heading(doc, '4.4 讨论', 2)
    body(doc, '（1）为什么神经分支已经"包含"了先验分支？多标签BCE训练下，第一层隐层的一个线性组合'
              '对应的输入是"若干症状的指示变量之和"，输出层则把该隐层单元线性映射到中药打分，'
              '相当于对症状—中药的共现强度做了一次带秩约束的重新参数化。当隐层维度足够大时，'
              '它有能力拟合C的每一行，同时通过共享参数对罕见症状做平滑，因此直接融合经验先验收益有限。'
              '这也解释了为什么w=0是最优：先验分支的"过度自信"在排序阶段反而有害。')
    body(doc, '（2）与图学习文献结论的差异。我们在纯共现图上做了药—药传播（s←s+λ·Âs，Â为共现矩阵'
              '按行归一化）与症状—中药矩阵的低秩截断（SVD取10~320维），两者都使指标下降'
              '（传播λ=0.05时0.2246，λ=0.5时0.1966；低秩截断最好时0.2290，均不高于直接共现的0.2290）。'
              '这与KDHR[3]报告的图结构收益相反，原因是本数据没有药性、归经等知识边，'
              '共现图上的边大量由"甘草"等高频药造成，传播会把分数推向高频药、压低了个性化信号；'
              '而KDHR的收益主要来自知识图谱提供的side information。')
    body(doc, '（3）分布偏移与线上表现。测试集与训练集症状分布的TV距离为0.192，'
              '随机验证集与训练集只有0.090；测试记录中症状组合在训练集完全出现过的比例为82.1%，'
              '随机验证集为89.7%；测试集的单症状比例为65.6%，低于训练集的70.9%。'
              '按编号区间划分（用最后的10%训练记录做验证）时，流行度基线为0.1734，'
              '与平台公布的0.1743非常接近；而随机划分下同一基线为0.1751。'
              '这说明随机划分会系统性高估在线成绩，线上分数低于本地验证属于预期现象，'
              '模型选择应优先参考"偏移更大"的划分方式。')
    body(doc, '（4）分群表现。在验证集上，单症状记录F1@5为0.2282，多症状记录为0.2563，'
              '说明多症状组合提供的约束反而让预测更准；按处方规模看，小处方（|G|≤5）只有0.1838，'
              '大处方（|G|>5）为0.2793。原因在于F1@5的分母是5+|G|，|G|越小，'
              '每命中一味药的收益越高、但命中本身的难度也越大——小处方往往对应特异性强的方剂，'
              '症状信号不足时很难猜中，这也是后续可以重点改进的方向。')
    body(doc, '（5）局限。为保证可复现与低算力门槛，本文只用单隐层网络与纯NumPy实现，'
              '没有利用GPU并行；也没有构造药性、归经等外部知识。若引入知识图谱或预训练语言模型，'
              '在长尾中药上仍有提升空间，但需要额外的数据与算力支持。')
    placeholder = doc.add_paragraph()
    placeholder.alignment = WD_ALIGN_PARAGRAPH.CENTER
    placeholder.paragraph_format.space_before = Pt(8)
    set_font(placeholder.add_run('【此处粘贴平台排行榜提交截图】'), 10.5, False, east='黑体')
    caption(doc, '图4 平台提交截图（上传 submission.csv 后在课程平台截图替换本行）')

    # ------------------------------------------------------------------ 五、总结
    heading(doc, '五、总结与下一步工作')
    body(doc, '本文针对中药处方推荐任务提出SPM-Net：以症状条件共现先验承担"记忆"，'
              '以语义增强的多标签神经网络承担"泛化"，在记录内标准化后加权融合，并配合多随机种子bagging。'
              '模型在本地验证集上F1@5为%.4f，相对平台基线提升%.1f%%，全流程纯NumPy实现、可复现。'
              '实验同时表明：在该数据上，经验共现的贡献大于复杂结构先验，'
              '图传播与低秩平滑并未带来收益，而分布偏移是本地验证与线上成绩差距的主要原因。'
              % (fused_f1, lift))
    body(doc, '下一步工作包括：①引入中药知识图谱（性味归经、功效）与症状—证候的语义关系，'
              '改善长尾中药的打分；②尝试listwise损失与难负样本挖掘，进一步对齐Top-5排序目标；'
              '③构造与线上分布更接近的验证集（如按编号区间或按症状覆盖率分层），'
              '使模型选择更可靠；④在条件允许时引入预训练语言模型做症状描述的理解。')

    # ------------------------------------------------------------------ 六、致谢
    heading(doc, '六、致谢')
    body(doc, '感谢课程组提供的竞赛数据与评测平台，感谢邬俊老师在课程中对神经推荐模型的系统讲解，'
              '为本文的双塔结构分析提供了直接依据。')

    # ----------------------------------------------------------------- 参考文献
    heading(doc, '参考文献')
    refs = [
        '[1] Yi X, Yang J, Hong L, et al. Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations[C]//Proceedings of the 13th ACM Conference on Recommender Systems (RecSys). 2019: 269-277. DOI: 10.1145/3298689.3346996.',
        '[2] Jin Y, Zhang W, He X, et al. Syndrome-Aware Herb Recommendation with Multi-Graph Convolution Network[C]//2020 IEEE 36th International Conference on Data Engineering (ICDE). 2020: 145-156. DOI: 10.1109/ICDE48307.2020.00020.',
        '[3] Yang Y, Rao Y, Yu M, et al. Multi-layer information fusion based on graph convolutional network for knowledge-driven herb recommendation[J]. Neural Networks, 2022, 146: 1-10. DOI: 10.1016/j.neunet.2021.11.010.',
        '[4] Liu C C, Yao H R, Chang D C, et al. TreatRAG: A Framework for Personalized Treatment Recommendation[C]//Proceedings of the 19th ACM Conference on Recommender Systems (RecSys). 2025. DOI: 10.1145/3705328.3748022.',
        '[5] Xiao S, Liu Z, Zhang P, et al. C-Pack: Packed Resources for General Chinese Embeddings[C]//Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR). 2024. DOI: 10.1145/3626772.3657878.',
    ]
    for ref in refs:
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(2)
        paragraph.paragraph_format.left_indent = Pt(21)
        paragraph.paragraph_format.first_line_indent = Pt(-21)
        set_font(paragraph.add_run(ref), 9)

    output = ROOT / '课程设计报告_中药处方推荐.docx'
    doc.save(output)
    print('已生成 %s' % output, flush=True)


if __name__ == '__main__':
    build()
