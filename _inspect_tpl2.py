
from docx import Document
d = Document('template_final.docx')
for i,p in enumerate(d.paragraphs):
    if i < 18: continue
    try: al = p.alignment
    except Exception: al = 'raw'
    runs = [(r.text[:30], r.font.size.pt if r.font.size else None, r.bold, str(r.font.color.rgb) if r.font.color and r.font.color.rgb else None) for r in p.runs[:4]]
    print(i, p.style.name, al, p.paragraph_format.first_line_indent, repr(p.text[:100]), runs[:2])
