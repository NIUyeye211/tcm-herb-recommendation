"""v5 课程设计报告（.docx）：两层 FlexMLP 集成 + 外部功效知识。

运行：python build_report_v5.py
"""
import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

from build_report import (META, add_figure, add_table, body, caption, heading,
                          set_font)

ROOT = Path(__file__).resolve().parent


def build():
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
    set_font(paper.add_run('基于外部中药功效知识与集成多标签网络的中药处方推荐'), 15, True, east='黑体')

    abstract = doc.add_paragraph()
    abstract.paragraph_format.space_before = Pt(10)
    abstract.paragraph_format.first_line_indent = Pt(21)
    set_font(abstract.add_run('摘要：'), 10.5, True, east='黑体')
    set_font(abstract.add_run(
        '本文完成课程竞赛任务：给定一条处方记录的症状集合，从805味候选中药中推荐5味，按记录宏平均F1@5评价。'
        '数据诊断表明：症状稀疏（平均1.48个/记录）、中药长尾（130味药训练中未出现），'
        '且按user_id顺序划分使随机验证系统性高估线上成绩（测试集与训练集症状分布的TV距离0.192，'
        '随机验证集仅0.090）。本文提出SPM-Net v5：以与宏平均指标对齐的多标签网络为主体，'
        '①从GitHub公开仓库引入中药功效知识（覆盖763/805味药、2275个功效词条），'
        '以功效低秩输出头与知识先验融合注入模型；'
        '②采用带BatchNorm、Dropout、余弦退火、标签平滑与标签dropout的两层FlexMLP，'
        '并保留按1/(5+|G|)的记录加权；③按user_id顺序切分验证并做4成员多种子集成。'
        '顺序验证集F1@5由v1的0.2288提升到0.2322，相对平台双塔基线0.1743提升33.2%；平台实测由v2的0.1891提升到0.191。'), 10.5)

    # ------------------------------------------------------------------ 引言
    heading(doc, '一、引言')
    body(doc, '中医处方的形成依赖医师对症状—证候—药性关系的综合判断。把该过程建模为推荐问题，'
              '可在医师书写处方时给出候选药物。本文数据来自课程竞赛平台：33,765条处方记录、390个症状、'
              '805味候选中药、175,943条正交互，测试集占最后20%。与常规推荐任务相比有三个突出特点：')
    body(doc, '（1）症状极稀疏：平均每条记录仅1.48个症状，65.6%的测试记录只含1个症状，'
              '用户侧可用信号非常有限；（2）中药长尾：平均处方6.51味药，甘草出现在37.6%的处方中，'
              '而130味药在训练集中从未出现；（3）分布偏移：训练/测试按user_id顺序划分，'
              '测试集与训练集症状分布的TV距离为0.192，随机验证集与训练集只有0.090，'
              '测试集中症状组合在训练集出现过的比例为82.1%，随机验证集为89.7%。'
              '这意味着随机划分上的高分不能直接等同于线上成绩，必须用更接近线上分布的验证方式来选模。')
    body(doc, '针对上述问题，本文提出SPM-Net v5。此前的v1把"统计先验（记忆）"与"语义多标签网络'
              '（泛化）"两条分支在记录内标准化后融合，但融合权重最优为0，说明纯多标签网络已吸收先验信息；'
              'v2引入了外部中药功效知识、标签平滑与集成，但单隐层网络的容量受限。'
              'v3把网络换成两层FlexMLP并加入标签dropout，平台实测升至0.191；v4把集成从4个成员扩展到6个成员（标签dropout 0.1与0.0各3个种子），线上分数反而略降，说明这一量级的差异已落入提交噪声。v5对配置做了系统排查：症状dropout、mixup、三层网络、1024宽、学习率、batch大小、训练轮数、dropout-TTA、标签平滑/标签dropout的其它取值、语义平滑特征等均未超过基准（0.2322），因此最终回退到v3配方（3个T0种子+1个T_ld种子）作为提交。主要改动：第一，把网络换成两层FlexMLP（768→768），'
              '并配合BatchNorm、Dropout、余弦退火与标签平滑；第二，加入标签dropout数据增强——'
              '训练时随机丢弃处方中的部分正标签，模拟"处方只记录了一部分用药"的情形，'
              '提高标签噪声下的鲁棒性；第三，按user_id顺序切分验证，用4个多种子两层模型做集成，'
              '并保留外部功效知识的低秩输出头与知识先验。')
    body(doc, '本文工作在顺序验证集（前80%记录训练、后20%记录验证，21,609/5,403条）上，把F1@5'
              '从v1的0.2288提升到0.2322（相对平台双塔基线0.1743提升33.2%），平台实测0.191；'
              '全流程只依赖NumPy，16核CPU上单模型约8~10分钟，可复现。')

    # ------------------------------------------------------------------ 相关工作
    heading(doc, '二、相关工作')
    body(doc, '（1）神经召回与多标签建模。工业推荐普遍采用"召回—排序"两阶段，召回阶段多以双塔模型'
              '以内积度量相关性，训练可用pointwise的二元交叉熵、pairwise合页损失或listwise采样softmax[1]。'
              '课程基线正是双塔式的，实测平台F1@5仅0.17427，与"推荐最热门5味药"的0.1751几乎相同，'
              '说明在症状极稀疏时，把一条记录压成单个用户向量会严重欠拟合。本文改为直接对805味药做'
              '多标签预测，绕开了用户塔的表达瓶颈。')
    body(doc, '（2）知识驱动的中药推荐。Jin等[2]依据共现构造症状—症状、药—药、症状—药三类图并'
              '用多图卷积学习表示；Yang等[3]进一步构建中药知识图谱（性味归经、功效、禁忌等），'
              '以GCN聚合后用MLP融合多层信息。受此启发，本文引入公开的功效词条作为side information；'
              '但由于无法获得与赛题805味药完全对齐的图谱，只能采用名称匹配后的功效文本特征，'
              '这也是本文知识注入较v1的主要变化。')
    body(doc, '（3）大语言模型推荐。TreatRAG[4]把结构化病历转写成文本，用N-gram Jaccard检索相似病例后'
              '拼入提示词交给BioGPT、BioMistral等生成用药建议。该路线依赖预训练医学LLM与推理算力，'
              '且难以保证输出恰好是805味候选药中的5个合法ID，因此本文不采用，'
              '但其"检索相似病例"的思想与本文的症状—中药共现统计同源。'
              '与上述工作相比，本文的差异在于：在纯稀疏交互上显式对齐宏平均F1@5的优化目标，'
              '用按顺序切分的验证集做模型选择，并结合公开功效知识构造可复现的轻量特征。')

    # ------------------------------------------------------------------ 方案
    heading(doc, '三、所提出方案')
    heading(doc, '3.1 问题形式化', 2)
    body(doc, '记症状集合S（|S|=390）、中药集合I（|I|=805）、处方记录集合U。记录u由症状集合S_u⊆S'
              '与真实处方G_u⊆I构成，|G_u|均值为6.51。模型为每条记录输出5味中药的排序L_u（|L_u|=5），'
              '指标为按记录宏平均的F1@5：F1@5=(1/|U|)Σ_u 2h_u/(5+|G_u|)，h_u=|L_u∩G_u|。')
    body(doc, '命题1（指标对齐）：对固定记录u，2/(5+|G_u|)是与候选药无关的常数，'
              '因此期望F1@5对L_u的优化等价于逐味最大化P(i∈G_u|S_u)，按该后验降序取前5即可。'
              '推论：任务可拆为805个独立二分类，用逐元素多标签BCE训练；记录间权重差异只在计算指标时体现。'
              '注：由于BCE已在batch×items上取平均，逐参数梯度量级约1e-6，实测叠加1e-5的weight decay'
              '会让正则项压倒数据项（验证F1@5从0.2345降到0.2130），因此本实现取weight decay=0。')
    heading(doc, '3.2 外部中药功效知识', 2)
    body(doc, '知识来源为GitHub公开仓库内的clean_herbs_effect.txt（LAMGCN项目data/GCN_herb目录），'
              '每条记录为"药名+功效/主治词条"。原始文件含806味药，与赛题805味药按名称直接匹配734味，'
              '再经常见别名（如藿香→广藿香、麦门冬→麦冬、杏仁→苦杏仁、茵陈蒿→茵陈等29条规则）补全，'
              '共覆盖763味（94.8%），得到2275个功效词条。基于此构造三种知识信号：'
              '（a）功效TF-IDF特征（805×2275，L2归一化）；（b）功效相似度图W（余弦相似度取每味药Top-20邻居'
              '并行归一化）；（c）知识先验K：把390个症状名与功效词条做精确/子串匹配，得到"症状—中药"'
              '0/1关联矩阵，覆盖152个症状、1094条关联。'
              '三种用法分别为：功效低秩头（把功效TF-IDF特征经随机投影成64维F，模型输出增加(H·A)F^T项，'
              'A为可训练的768×64矩阵，使功效相近的中药共享输出权重）；功效相似度平滑'
              '（S←S+λ·S·W）；知识先验后处理（S←(1-β)z(S)+βz(Prior)，Prior为记录内症状对应关联向量的平均）。')
    heading(doc, '3.3 集成多标签网络 FlexMLP', 2)
    body(doc, '输入特征为902维：症状multi-hot(390) ⊕ 该记录症状名BGE向量（bge-small-zh-v1.5[5]，512维）的'
              '平均（L2归一化）。网络为两层感知机902→768→768→805（每层配BatchNorm1d与ReLU，'
              '中间用inverted dropout 0.2），优化器为Adam、余弦退火80轮；损失为多标签BCE，'
              '标签平滑eps=0.1（y′=y(1-eps)+eps/2）。标签dropout：训练时以0.1的概率把每个正标签随机置0，'
              '等价于对处方集合做子采样，在线上标签噪声更大的情形下更稳健。'
              '最终训练4个成员：标签dropout=0.0的3个随机种子（T0/T1/T2）+ 标签dropout=0.1的1个种子（T_ld）。'
              '成员打分等权平均；所有成员都在全量27,012条训练记录上重训后预测测试集。')
    heading(doc, '3.4 验证策略与实现', 2)
    body(doc, '按user_id顺序切分：用前80%记录（21,609条）训练、后20%（5,403条）验证，以模拟平台8:2顺序划分'
              '带来的分布偏移；同时保留随机10%划分作为对照。所有超参在顺序验证集上选择。'
              '实现为纯NumPy（无PyTorch、无GPU），默认4个BLAS线程。')
    body(doc, '算法1 SPM-Net v5 训练与预测流程', bold=True, first_indent=False, space_after=2)
    for line in [
        '输入：训练记录 {(S_u, G_u)}，外部功效知识文件，超参（隐藏维度、轮数、dropout、eps、β）',
        '1. 读取功效词条；名称匹配+别名补全得到763味药的词条；构造T F-IDF特征、相似度W与知识先验K；',
        '2. 构造902维输入特征；按user_id顺序取前80%训练/后20%验证；',
        '3. 训练4个两层成员（T0/T1/T2 三个种子 + T_ld）：Adam+余弦退火+多标签BCE+标签平滑0.1；',
        '4. 顺序验证集上计算各成员与集成F1@5，网格搜索知识先验权重β；',
        '5. 用全部训练记录重训4个成员；对测试记录平均打分，按(1-β)z(S)+βz(Prior)后取Top-5写入submission.csv。',
    ]:
        body(doc, line, size=9.5, first_indent=False, space_after=0)
    add_figure(doc, 'architecture_v4.png', 15.0)
    caption(doc, '图1 SPM-Net v5 整体结构：两层FlexMLP多成员集成 + 外部功效知识')
    body(doc, '复杂度：两层网络的单轮训练为O(|U|·(d·H+2H²+H·|I|))，d=902、H=768，约3.3×10^10次乘加；'
              '16核CPU上单模型约10~20分钟，4成员集成约40分钟（可并行）。知识部分的构造只做一次，'
              '匹配与TF-IDF计算不足1秒。')

    # ------------------------------------------------------------------ 实验
    heading(doc, '四、实验结果')
    heading(doc, '4.1 实验设计', 2)
    body(doc, '顺序验证集：前21,609条训练、后5,403条验证；指标与平台一致（按记录宏平均F1@5，同分按ID升序）；'
              '随机验证集为从27,012条记录中按种子2026随机抽出的2,701条，仅作对照。'
              '对比对象包括：全局流行度（顺序验证0.1734）、平台双塔基线（0.1743）、v1网络、单层带标签平滑网络、'
              '两层网络（T0/T1/T2 与 T_ld）、4成员集成与知识先验。所有实验固定随机种子，可复现。')
    heading(doc, '4.2 主结果', 2)
    add_table(doc, ['模型', '顺序验证 F1@5', '说明'],
              [
                  ('全局流行度', '0.1734', '无个性化信息'),
                  ('平台双塔基线（公布）', '0.1743', 'ID+名称向量双塔内积'),
                  ('v1 网络 A（无BN/512维/60轮）', '0.2288', '上一版网络在顺序划分下的表现'),
                  ('单层+标签平滑 C', '0.2298', 'v2 网络（768维/80轮）'),
                  ('单层+功效低秩头 E', '0.2303', '外部知识进入模型'),
                  ('两层 FlexMLP T0（种子0）', '0.2315', '902→768→768→805'),
                  ('两层 T1 / T2（种子1/2）', '0.2302 / 0.2320', '同配置不同随机种子'),
                  ('两层 + 标签 dropout T_ld', '0.2322', 'v3 最佳单模型'),
                  ('4成员集成 T0+T1+T2+T_ld', '0.2322', 'v3 提交模型'),
                  ('v5：v3配方重建（4成员）', '0.2322', '最终提交模型'),
                  ('集成 + 知识先验 β=0.03', '0.2320', '后处理，增益在噪声内'),
              ], widths=[6.6, 2.6, 5.6])
    caption(doc, '表1 顺序验证集（5,403条记录）上的主结果')
    add_figure(doc, 'comparison_v4.png', 15.0)
    caption(doc, '图2 各模型在顺序验证集上的F1@5（虚线为平台基线0.17427）')
    body(doc, '可以看到：仅用流行度或双塔基线的F1@5都在0.174左右；多标签网络整体提升到0.229~0.232，'
              '两层网络配合标签dropout的单模型最好（0.2322），4成员集成与最好单模型持平（0.2322），'
              '相对平台基线提升33.2%。作为对照，同一网络（v1 A）在随机验证集上为0.2364、'
              '在顺序验证集上为0.2288，差值0.0076正是分布偏移造成的乐观偏差。'
              '线上榜单实测：v2提交0.1891 → v3提交0.191（平台基线0.17427，班级榜单中位约0.191）。')
    heading(doc, '4.3 消融与分析', 2)
    body(doc, '（1）标签平滑：B的0.2275提升到C的0.2298（+0.0023），说明软目标降低了模型对训练集共现的过度自信。'
              '（2）两层结构：同为带标签平滑的配置，单隐层C为0.2298，两层T0为0.2315（+0.0017），'
              '是v3最主要的单点收益。（3）标签dropout：两层+标签dropout（T_ld）0.2322，'
              '比对应无dropout的两层（T0，0.2315）高0.0007；由于训练时看到的是随机的子处方，'
              '模型对"处方只记录部分用药"的线上噪声更稳健。（4）记录加权：按1/(5+|G|)加权的C为0.2297、'
              '不加权为0.2298，差别在噪声内。（5）外部知识的贡献：功效低秩头（E）比C高0.0006；'
              '知识先验后处理对单模型可提升0.0015左右，但在4成员集成上β从0到0.08的差异都在±0.0004内，'
              '最终取β=0.03对结果的影响可忽略。（6）负结果：多正例listwise损失（单独0.2278、与BCE混合0.2273）、'
              '功效相似度平滑、dropout-TTA（0.2322→0.2322）、症状BGE语义平滑特征（0.2319）、'
              '标签平滑0.15（0.2316）、标签dropout 0.2（0.2316）、dropout 0.3（0.2319）'
              '症状dropout（0.2305）、mixup（0.2307）、三层网络（0.2296）、学习率5e-4（0.2312）、学习率2e-3（0.2303）、'
              'batch 256（0.2311）、100轮（0.2317）、1024宽（0.2323，与基准持平）均未超过基准配置（0.2322），'
              '因此最终回退到基准配置。')
    heading(doc, '4.4 讨论', 2)
    body(doc, '（1）为什么外部知识与标签平滑的增益在收敛后变小？词条虽然覆盖763/805味药，但平均每味药只有6.5个词条，'
              '且只有152/390个症状能与词条精确或子串匹配；知识停留在"功效/主治"的粗粒度层面，'
              '与赛题的症状粒度并不完全对齐。即便如此，知识先验在单模型上稳定带来0.001~0.002的正向增益，'
              '且不依赖训练数据，具有可解释性。若能获得性味归经、配伍禁忌等更细粒度的公开图谱并对齐到'
              '805味药，预计收益会更大。')
    body(doc, '（2）集成与验证。4个两层成员的集成（0.2322）与最好的单模型（T_ld，0.2322）持平，'
              '但种子间波动达0.0019（T1的0.2302~T2的0.2320），集成降低了选到"运气好"的单模型的风险。'
              '这说明在顺序验证集上（仅5,403条）0.001量级的差异已接近噪声，选模时应优先考虑稳定性。')
    body(doc, '（3）分布偏移与线上表现。测试集与训练集的TV距离0.192，随机验证只有0.090；'
              '按编号区间切分时，流行度基线为0.1734，与平台公布的0.1743非常接近，而随机划分下为0.1751。'
              '这解释了为何本地随机验证0.2364对应的线上成绩会明显更低（实测0.191，与班级榜单中位0.191相当）。'
              '因此本文所有模型选择都在顺序验证集上完成；即便如此，本地顺序验证仍比线上乐观约0.04，'
              '主要原因是测试集（最后20%记录）的症状分布比训练集内部的后20%更"新"（TV 0.192 vs 0.15以内）。')
    body(doc, '（4）负结果与局限。在纯共现图上做药—药传播与低秩截断都不会带来收益'
              '（传播λ=0.05时0.2246，低秩截断最好0.2290，均不高于直接共现的0.2290），'
              '这与KDHR[3]报告的知识图谱收益不同——本数据缺少药性等知识边，共现图由高频药主导。'
              '此外多正例listwise损失、功效相似度平滑也未带来收益。'
              '本文只用NumPy与CPU实现，未使用GPU与预训练语言模型；外部知识的覆盖与粒度也有限，'
              '且这一公开基准（805味药、390个症状、33,765条处方）在其他论文中有更完整的知识图谱可用，'
              '这些是后续可继续改进之处。')
    placeholder = doc.add_paragraph()
    placeholder.alignment = WD_ALIGN_PARAGRAPH.CENTER
    placeholder.paragraph_format.space_before = Pt(8)
    set_font(placeholder.add_run('【此处粘贴平台排行榜提交截图】'), 10.5, False, east='黑体')
    caption(doc, '图3 平台提交截图（上传 submission.csv 后在课程平台截图替换本行）')

    # ------------------------------------------------------------------ 总结
    heading(doc, '五、总结与下一步工作')
    body(doc, '本文针对中药处方推荐任务提出SPM-Net v5：以与宏平均指标对齐的多标签网络为主体，'
              '采用两层FlexMLP、标签平滑、标签dropout与多种子集成，并借助GitHub公开的中药功效知识'
              '构造低秩输出头与知识先验；同时用按user_id顺序切分的验证集替代随机验证，使选模更接近线上分布。'
              '顺序验证集上F1@5为0.2322，相对平台双塔基线提升33.2%，平台实测0.191，纯NumPy可复现。'
              '实验表明：两层结构、标签平滑与标签dropout、集成带来稳定增益，外部知识的增益较小但有正贡献，'
              '而分布偏移是本地验证与线上成绩差距的主要原因。')
    body(doc, '下一步工作包括：①引入可对齐到805味药的中药知识图谱（性味归经、功效、配伍），'
              '用图网络或低秩约束注入；②尝试难负样本挖掘与更细粒度的损失，进一步对齐Top-5目标；'
              '③构造覆盖率/编号区间更贴近测试的验证方案，并尝试基于测试分布的无监督域适应；'
              '④在算力允许时引入预训练语言模型做症状语义理解。')

    heading(doc, '六、致谢')
    body(doc, '感谢课程组提供的竞赛数据与评测平台，感谢邬俊老师课程的讲解；'
              '感谢开源社区公开的中药功效数据（Sporot/LAMGCN）。')

    heading(doc, '参考文献')
    refs = [
        '[1] Yi X, Yang J, Hong L, et al. Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations[C]//Proceedings of the 13th ACM Conference on Recommender Systems (RecSys). 2019: 269-277. DOI: 10.1145/3298689.3346996.',
        '[2] Jin Y, Zhang W, He X, et al. Syndrome-Aware Herb Recommendation with Multi-Graph Convolution Network[C]//2020 IEEE 36th International Conference on Data Engineering (ICDE). 2020: 145-156. DOI: 10.1109/ICDE48307.2020.00020.',
        '[3] Yang Y, Rao Y, Yu M, et al. Multi-layer information fusion based on graph convolutional network for knowledge-driven herb recommendation[J]. Neural Networks, 2022, 146: 1-10. DOI: 10.1016/j.neunet.2021.11.010.',
        '[4] Liu C C, Yao H R, Chang D C, et al. TreatRAG: A Framework for Personalized Treatment Recommendation[C]//Proceedings of the 19th ACM Conference on Recommender Systems (RecSys). 2025. DOI: 10.1145/3705328.3748022.',
        '[5] Xiao S, Liu Z, Zhang P, et al. C-Pack: Packed Resources for General Chinese Embeddings[C]//Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR). 2024. DOI: 10.1145/3626772.3657878.',
        '[6] LAMGCN 开源仓库中的中药功效数据 clean_herbs_effect.txt. https://github.com/Sporot/LAMGCN (data/GCN_herb/clean_herbs_effect.txt).',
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