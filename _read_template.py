
from docx import Document
d = Document('template_final.docx')
print('paragraphs', len(d.paragraphs), 'tables', len(d.tables))
for i,p in enumerate(d.paragraphs):
    t = p.text.strip()
    if t: print(i, '['+p.style.name+']', t[:300])
for ti, tb in enumerate(d.tables):
    print('=== table', ti, len(tb.rows), len(tb.columns))
    for r in tb.rows:
        print(' | '.join(c.text.replace('\n',' ')[:200] for c in r.cells))
