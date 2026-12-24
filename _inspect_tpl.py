
from docx import Document
from docx.shared import Pt
d = Document('template_final.docx')
print('sections', len(d.sections))
s = d.sections[0]
print('page', s.page_width, s.page_height, 'margins', s.left_margin, s.right_margin, s.top_margin, s.bottom_margin)
for i,p in enumerate(d.paragraphs):
    info = (p.style.name, p.alignment, p.paragraph_format.first_line_indent, p.paragraph_format.space_after)
    runs = [(r.text[:40], r.font.size.pt if r.font.size else None, r.bold, str(r.font.color.rgb) if r.font.color and r.font.color.rgb else None, r.font.name) for r in p.runs[:3]]
    print(i, info, repr(p.text[:60]), runs)
