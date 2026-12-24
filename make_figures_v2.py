"""v2 报告插图（Pillow）。"""
from pathlib import Path

from PIL import Image, ImageDraw

from make_figures import (BLUE, DARK, GREY, GREEN, LIGHT_BLUE, LIGHT_GREEN,
                          LIGHT_GREY, LIGHT_ORANGE, ORANGE, arrow, center_text,
                          font, rounded)

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / 'figures'
BLUE2 = (60, 130, 200)


def draw_architecture_v2(path):
    width, height = 1500, 880
    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    title_font, body_font, small_font = font(34, True), font(22), font(18)
    draw.text((50, 26), 'SPM-Net v2：外部功效知识 + 集成多标签网络', font=title_font, fill=DARK)

    # 第一列
    rounded(draw, (40, 110, 430, 250), LIGHT_ORANGE, ORANGE)
    draw.text((58, 122), '输入特征（902 维）', font=font(21, True), fill=ORANGE)
    center_text(draw, (50, 165, 420, 242), '症状 multi-hot(390)\n⊕ 症状名 BGE 均值(512)', small_font)

    rounded(draw, (40, 300, 430, 520), LIGHT_GREEN, GREEN)
    draw.text((58, 312), '外部中药功效知识', font=font(21, True), fill=GREEN)
    center_text(draw, (50, 355, 420, 512),
                'GitHub: Sporot/LAMGCN\nclean_herbs_effect.txt\n匹配 763 / 805 味药（含别名）\n2275 个功效词条 → TF-IDF\n症状-词条匹配 1094 条关联', small_font)

    # 第二列
    rounded(draw, (500, 110, 990, 390), LIGHT_BLUE, BLUE)
    draw.text((518, 122), 'FlexMLP 成员（多配置 × 多种子）', font=font(21, True), fill=BLUE)
    rounded(draw, (520, 168, 970, 250), 'white', BLUE, width=1)
    center_text(draw, (520, 168, 970, 250), 'Linear(902→768) + BN\n+ ReLU + Dropout(0.2)', small_font)
    rounded(draw, (520, 275, 970, 372), 'white', BLUE, width=1)
    center_text(draw, (520, 275, 970, 372), 'Linear(768→805) → logits\n多标签 BCE + 标签平滑 + 记录加权', small_font)

    draw.text((500, 560), 'A：无 BN / 512 维 / 60 轮', font=small_font, fill=DARK)
    draw.text((500, 592), 'B：BN+Dropout / 768 维 / 80 轮 / 余弦退火', font=small_font, fill=DARK)
    draw.text((500, 624), 'C：B + 标签平滑（3 个随机种子）', font=small_font, fill=DARK)
    draw.text((500, 656), 'E：C + 功效低秩头（外部知识进模型）', font=small_font, fill=DARK)

    # 第三列
    rounded(draw, (1060, 110, 1460, 250), LIGHT_GREEN, GREEN)
    draw.text((1078, 122), '集成', font=font(21, True), fill=GREEN)
    center_text(draw, (1070, 160, 1450, 242), '6 个成员打分\n等权平均', small_font)

    rounded(draw, (1060, 300, 1460, 470), LIGHT_GREEN, GREEN)
    draw.text((1078, 312), '记录内标准化 + 知识先验', font=font(20, True), fill=GREEN)
    center_text(draw, (1070, 352, 1450, 462), 'z(集成) 与 z(先验)\n(1-β)·z(ens) + β·z(prior)\nβ = 0.03', small_font)

    rounded(draw, (1060, 520, 1460, 620), LIGHT_GREY, GREY)
    center_text(draw, (1070, 530, 1450, 610), '每条记录取 Top-5\n→ submission.csv', small_font)

    # 箭头
    arrow(draw, (432, 180), (496, 200), ORANGE)
    arrow(draw, (432, 400), (496, 300), GREEN)
    arrow(draw, (994, 180), (1056, 180), BLUE)
    arrow(draw, (432, 470), (1056, 400), GREEN)
    arrow(draw, (1260, 252), (1260, 296), GREEN)
    arrow(draw, (1260, 472), (1260, 516), GREEN)

    draw.text((40, 760), '训练/验证：按 user_id 顺序切分（前 80% 训练、后 20% 验证，21,609 / 5,403 条），模拟平台 8:2 切分的分布偏移。', font=small_font, fill=GREY)
    draw.text((40, 806), '最终提交：6 个成员在全量 27,012 条记录上重训，测试打分平均后融合知识先验，取 Top-5。', font=small_font, fill=GREY)
    image.save(path)


def draw_comparison_v2(path, rows, baseline=0.1743):
    width, height = 60 + 70 * len(rows) + 140, 1300
    width, height = 1300, 100 + 70 * len(rows) + 80
    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    title_font, body_font, small_font = font(30, True), font(20), font(17)
    draw.text((50, 26), '顺序验证集（最后 20% 记录）上的 F1@5', font=title_font, fill=DARK)
    left, right, top = 520, 1150, 96
    values = [r[1] for r in rows]
    span = max(max(values) * 1.2, 0.05)
    for row, (label, value, color) in enumerate(rows):
        y = top + row * 70
        draw.text((40, y + 16), label, font=body_font, fill=DARK)
        bar_end = left + int((right - left) * value / span)
        rounded(draw, (left, y + 8, max(bar_end, left + 4), y + 48), color, color, width=1, radius=6)
        draw.text((bar_end + 10, y + 16), '%.4f' % value, font=small_font, fill=DARK)
    x = left + int((right - left) * baseline / span)
    for y in range(top - 6, top + 70 * len(rows) + 6, 12):
        draw.line([(x, y), (x, y + 6)], fill=ORANGE, width=2)
    draw.text((x + 6, top + 70 * len(rows) - 4), '平台基线 %.4f' % baseline, font=small_font, fill=ORANGE)
    image.save(path)


def draw_beta_curve(path, points, chosen=0.03):
    width, height = 1100, 600
    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    title_font, body_font, small_font = font(28, True), font(19), font(17)
    draw.text((50, 26), '知识先验权重 β 对顺序验证集 F1@5 的影响', font=title_font, fill=DARK)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    left, right, top, bottom = 110, width - 60, 100, height - 90
    ymin, ymax = min(ys) - 0.002, max(ys) + 0.002

    def px(x):
        return left + (right - left) * (x - min(xs)) / (max(xs) - min(xs) + 1e-9)

    def py(y):
        return bottom - (bottom - top) * (y - ymin) / (ymax - ymin)

    for tick in range(5):
        value = ymin + (ymax - ymin) * tick / 4
        y = py(value)
        draw.line([(left, y), (right, y)], fill=(225, 225, 225), width=1)
        draw.text((left - 72, y - 9), '%.4f' % value, font=small_font, fill=GREY)
    draw.line([(left, bottom), (right, bottom)], fill=GREY, width=2)
    draw.line([(left, top), (left, bottom)], fill=GREY, width=2)
    for x in (0.0, 0.02, 0.04, 0.06, 0.08, 0.1):
        draw.text((px(x) - 14, bottom + 12), '%.2f' % x, font=small_font, fill=GREY)
    draw.text((width / 2 - 90, bottom + 44), '知识先验权重 β', font=body_font, fill=DARK)
    poly = [(px(x), py(y)) for x, y in points]
    draw.line(poly, fill=BLUE, width=3)
    for x, y in poly:
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=BLUE)
    cx = px(chosen)
    draw.line([(cx, top), (cx, bottom)], fill=ORANGE, width=2)
    best = max(points, key=lambda p: p[1])
    draw.text((cx + 8, top + 6), 'β=%.2f（采用值）' % chosen, font=small_font, fill=ORANGE)
    draw.text((left + 20, top + 30), '最优 β=%.2f: %.4f' % (best[0], best[1]), font=small_font, fill=DARK)
    image.save(path)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    draw_architecture_v2(FIG_DIR / 'architecture_v2.png')
    rows = [
        ('全局流行度（顺序验证）', 0.17338, (120, 120, 120)),
        ('A：无 BN / 512 隐层 / 60 轮', 0.22881, BLUE2),
        ('B：BN+Dropout / 768 隐层 / 80 轮', 0.22749, BLUE2),
        ('C：B + 标签平滑（3 种子均值）', 0.23021, BLUE2),
        ('E：C + 功效低秩头（1 种子）', 0.23032, BLUE2),
        ('集成（6 成员）', 0.23096, BLUE),
        ('集成 + 知识先验 β=0.03', 0.23123, GREEN),
    ]
    draw_comparison_v2(FIG_DIR / 'comparison_v2.png', rows)
    beta_points = [(0.0, 0.23096), (0.01, 0.23158), (0.02, 0.23113), (0.03, 0.23123),
                   (0.05, 0.23094), (0.08, 0.22784), (0.10, 0.22401)]
    draw_beta_curve(FIG_DIR / 'knowledge_beta.png', beta_points, chosen=0.03)
    print('已生成 figures/architecture_v2.png, comparison_v2.png, knowledge_beta.png')


if __name__ == '__main__':
    main()