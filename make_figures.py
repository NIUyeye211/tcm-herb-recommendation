"""生成报告插图（仅依赖 Pillow，无需 matplotlib）。

运行：python make_figures.py
输出：figures/architecture.png, figures/comparison.png, figures/fusion_weight.png
"""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / 'figures'

FONT_CANDIDATES = [
    ('C:/Windows/Fonts/msyh.ttc', 0),
    ('C:/Windows/Fonts/simhei.ttf', 0),
    ('C:/Windows/Fonts/simsun.ttc', 0),
]
BOLD_CANDIDATES = [('C:/Windows/Fonts/msyhbd.ttc', 0)] + FONT_CANDIDATES

BLUE = (36, 92, 168)
LIGHT_BLUE = (226, 238, 252)
ORANGE = (206, 112, 40)
LIGHT_ORANGE = (253, 236, 218)
GREEN = (38, 122, 88)
LIGHT_GREEN = (223, 242, 232)
GREY = (100, 100, 100)
LIGHT_GREY = (240, 240, 240)
DARK = (32, 32, 32)


def font(size, bold=False):
    for path, index in (BOLD_CANDIDATES if bold else FONT_CANDIDATES):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size, index=index)
            except OSError:
                continue
    return ImageFont.load_default()


def rounded(draw, box, fill, outline, width=2, radius=12):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def center_text(draw, box, text, fnt, fill=DARK, line_gap=6):
    lines = text.split('\n')
    heights = [draw.textbbox((0, 0), line, font=fnt)[3] for line in lines]
    total = sum(heights) + line_gap * (len(lines) - 1)
    y = box[1] + (box[3] - box[1] - total) / 2
    for line, height in zip(lines, heights):
        width = draw.textbbox((0, 0), line, font=fnt)[2]
        draw.text((box[0] + (box[2] - box[0] - width) / 2, y), line, font=fnt, fill=fill)
        y += height + line_gap


def arrow(draw, start, end, color=GREY, width=2):
    draw.line([start, end], fill=color, width=width)
    (x1, y1), (x2, y2) = start, end
    if abs(x2 - x1) >= abs(y2 - y1):
        direction = 1 if x2 > x1 else -1
        draw.polygon([(x2, y2), (x2 - 10 * direction, y2 - 5), (x2 - 10 * direction, y2 + 5)], fill=color)
    else:
        direction = 1 if y2 > y1 else -1
        draw.polygon([(x2, y2), (x2 - 5, y2 - 10 * direction), (x2 + 5, y2 - 10 * direction)], fill=color)


def draw_architecture(path, summary=None):
    width, height = 1500, 860
    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    title_font, body_font, small_font = font(38, True), font(24), font(20)

    draw.text((60, 34), 'SPM-Net：症状—中药条件先验与语义增强神经分支的融合模型', font=title_font, fill=DARK)

    # 输入
    rounded(draw, (60, 150, 300, 300), LIGHT_GREY, GREY)
    center_text(draw, (60, 150, 300, 300), '处方记录 u\n症状集合\n{s1, s2, …, sk}', body_font)

    # 统计先验分支
    rounded(draw, (380, 120, 880, 330), LIGHT_BLUE, BLUE)
    draw.text((405, 138), '统计先验分支（记忆）', font=font(26, True), fill=BLUE)
    center_text(draw, (400, 185, 860, 315),
                '症状—中药条件共现频次 C[s, i]\nDirichlet 平滑到全局处方先验\n'
                'P(i | s) = (C[s,i] + α·π_i) / (n_s + α)\n按症状取平均 → 先验打分', small_font)

    # 神经分支
    rounded(draw, (380, 380, 880, 700), LIGHT_ORANGE, ORANGE)
    draw.text((405, 398), '神经分支（泛化）', font=font(26, True), fill=ORANGE)
    rounded(draw, (410, 450, 690, 545), 'white', ORANGE, width=1)
    center_text(draw, (410, 450, 690, 545), '输入特征 x_u\nmulti-hot(390) ⊕ 平均 BGE(512)', small_font)
    rounded(draw, (410, 575, 690, 670), 'white', ORANGE, width=1)
    center_text(draw, (410, 575, 690, 670), 'FC(902→512) + ReLU\nFC(512→805) → logits', small_font)
    arrow(draw, (550, 548), (550, 572), ORANGE)
    draw.text((700, 590), '多标签 BCE\nAdam, 60 epochs\n3 种子 bagging', font=small_font, fill=ORANGE)

    # 融合
    rounded(draw, (950, 230, 1330, 470), LIGHT_GREEN, GREEN)
    draw.text((975, 248), '融合与输出', font=font(26, True), fill=GREEN)
    center_text(draw, (965, 300, 1315, 455),
                '记录内 z-score 标准化\ns = w·z(Prior) + (1-w)·z(Logits)\n\n取 top-5 中药 → submission.csv', small_font)

    arrow(draw, (302, 225), (376, 225), BLUE)
    arrow(draw, (302, 250), (376, 520), ORANGE)
    arrow(draw, (882, 225), (946, 300), BLUE)
    arrow(draw, (882, 540), (946, 400), ORANGE)

    if summary:
        val = summary.get('validation', {})
        text = '验证集 F1@5：先验 %.4f ｜ 神经 %.4f ｜ 融合 %.4f' % (
            val.get('prior_branch', 0), val.get('neural_branch', 0), val.get('fused', 0))
        draw.text((60, 760), text, font=body_font, fill=GREY)
    draw.text((60, 800), '注：w 在本地验证集上搜索得到，全量重训时固定使用该值。', font=small_font, fill=GREY)
    image.save(path)


def draw_comparison(path, results, baseline=None):
    labels = [item['model'] for item in results]
    values = [item['f1_at_5'] for item in results]
    width, height = 1300, 100 + 70 * len(results) + 80
    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    title_font, body_font, small_font = font(32, True), font(21), font(18)
    draw.text((50, 30), '消融实验：各分支在本地验证集上的 F1@5', font=title_font, fill=DARK)

    left, right = 560, 1150
    top = 100
    span = max(max(values) * 1.25, 0.05)
    for row, (label, value) in enumerate(zip(labels, values)):
        y = top + row * 70
        draw.text((50, y + 18), label, font=body_font, fill=DARK)
        colour = GREEN if row == len(values) - 1 else BLUE
        bar_end = left + int((right - left) * value / span)
        rounded(draw, (left, y + 8, max(bar_end, left + 4), y + 50), colour, colour, width=1, radius=6)
        draw.text((bar_end + 12, y + 18), '%.4f' % value, font=small_font, fill=DARK)
    if baseline is not None:
        x = left + int((right - left) * baseline / span)
        for y in range(top - 6, top + 70 * len(values) + 6, 12):
            draw.line([(x, y), (x, y + 6)], fill=ORANGE, width=2)
        draw.text((x + 6, top + 70 * len(values) - 8), '平台基线 %.4f' % baseline, font=small_font, fill=ORANGE)
    image.save(path)


def draw_curve(path, curve, chosen=None):
    width, height = 1100, 620
    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    title_font, body_font, small_font = font(30, True), font(20), font(18)
    draw.text((50, 28), '融合权重 w 对验证集 F1@5 的影响', font=title_font, fill=DARK)

    points = [(item['weight'], item['f1_at_5']) for item in curve]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    left, right, top, bottom = 110, width - 70, 110, height - 90
    ymin, ymax = min(ys) - 0.004, max(ys) + 0.004
    if ymax - ymin < 1e-6:
        ymin, ymax = ymin - 0.01, ymax + 0.01

    def px(x):
        return left + (right - left) * (x - min(xs)) / (max(xs) - min(xs) + 1e-9)

    def py(y):
        return bottom - (bottom - top) * (y - ymin) / (ymax - ymin)

    for tick in range(5):
        value = ymin + (ymax - ymin) * tick / 4
        y = py(value)
        draw.line([(left, y), (right, y)], fill=(225, 225, 225), width=1)
        draw.text((left - 78, y - 10), '%.4f' % value, font=small_font, fill=GREY)
    draw.line([(left, bottom), (right, bottom)], fill=GREY, width=2)
    draw.line([(left, top), (left, bottom)], fill=GREY, width=2)

    for weight in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = px(weight)
        draw.text((x - 12, bottom + 12), '%.2f' % weight, font=small_font, fill=GREY)
    draw.text((width / 2 - 90, bottom + 44), '先验分支权重 w', font=body_font, fill=DARK)

    poly = [(px(x), py(y)) for x, y in points]
    draw.line(poly, fill=BLUE, width=3)
    for x, y in poly:
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=BLUE)
    if chosen is not None:
        cx, cy = px(chosen[0]), py(chosen[1])
        draw.line([(cx, top), (cx, bottom)], fill=ORANGE, width=2)
        draw.text((cx + 8, top + 8), '最优 w=%.2f  F1@5=%.4f' % (chosen[0], chosen[1]), font=small_font, fill=ORANGE)
    image.save(path)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = ROOT / 'summary.json'
    ablation_path = ROOT / 'ablation_results.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.exists() else None
    ablation = json.loads(ablation_path.read_text(encoding='utf-8')) if ablation_path.exists() else None

    draw_architecture(FIG_DIR / 'architecture.png', summary)
    print('已生成 figures/architecture.png', flush=True)
    if ablation:
        draw_comparison(FIG_DIR / 'comparison.png', ablation['results'], baseline=0.17427)
        print('已生成 figures/comparison.png', flush=True)
        curve = ablation.get('fusion_curve', [])
        if curve:
            best = max(curve, key=lambda item: item['f1_at_5'])
            draw_curve(FIG_DIR / 'fusion_weight.png', curve, (best['weight'], best['f1_at_5']))
            print('已生成 figures/fusion_weight.png', flush=True)


if __name__ == '__main__':
    main()
