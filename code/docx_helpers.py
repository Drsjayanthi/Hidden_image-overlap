"""Shared Word helpers."""
import csv
from pathlib import Path
from docx import Document
from docx.shared import Pt, Mm, RGBColor
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
R = Path(__file__).resolve().parents[1]; rd = lambda p: list(csv.DictReader(open(R/p, encoding="utf-8-sig")))
D = Document(); s = D.sections[0]; s.page_width, s.page_height = Mm(210), Mm(297); s.left_margin = s.right_margin = Mm(20); s.top_margin = s.bottom_margin = Mm(18)
st = D.styles; st["Normal"].font.name = "Arial"; st["Normal"].font.size = Pt(10); st["Normal"].paragraph_format.space_after = Pt(5)
for k, z in ((0, 17), (1, 13), (2, 11)):
    h = st["Title" if k == 0 else f"Heading {k}"]; h.font.name = "Arial"; h.font.size = Pt(z); h.font.color.rgb = RGBColor(0x14, 0x14, 0x14); h.element.rPr.rFonts.set(qn("w:asciiTheme"), "") if False else None
    rf = h.element.rPr.rFonts; [rf.attrib.pop(a, None) for a in list(rf.attrib) if "Theme" in a]; rf.set(qn("w:ascii"), "Arial"); rf.set(qn("w:hAnsi"), "Arial")
def runs(p, t, size=None):
    for i, q in enumerate(t.split("**")):
        r = p.add_run(q); r.bold = bool(i % 2); r.font.size = Pt(size) if size else None
H = lambda t, k=1: D.add_heading(t, k)
def T(t): runs(D.add_paragraph(), t)
def B(*a):
    for t in a: p = D.add_paragraph(style="List Bullet"); p.paragraph_format.space_after = Pt(2); runs(p, t)
def TAB(head, rows, widths, size=8.5):
    t = D.add_table(1, len(head), style="Table Grid"); t.autofit = False
    for r, row in enumerate([head]+[list(q) for q in rows]):
        c = t.rows[0].cells if r == 0 else t.add_row().cells
        for k, v in enumerate(row):
            c[k].width = Mm(widths[k]); p = c[k].paragraphs[0]; p.paragraph_format.space_after = Pt(1); p.paragraph_format.keep_with_next = r < min(3, len(rows)); runs(p, f"**{v}**" if r == 0 else str(v), size)
            if r == 0: sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), "E9EDF2"); c[k]._tc.get_or_add_tcPr().append(sh)
        pr = t.rows[r]._tr.get_or_add_trPr(); q = OxmlElement("w:cantSplit"); pr.append(q)
        if r == 0: pr.append(OxmlElement("w:tblHeader"))
    D.add_paragraph().paragraph_format.space_after = Pt(2)
def FIG(n, cap):
    p = D.add_paragraph(); p.paragraph_format.keep_with_next = True; p.add_run().add_picture(str(R/f"figures/{n}.png"), width=Mm(86)); runs(D.add_paragraph(), cap, 9)

