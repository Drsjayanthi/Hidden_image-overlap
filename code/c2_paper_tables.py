"""Manuscript tables (Times New Roman 10 pt; Table I fits one column, II and III span two), built only from the saved result files. Run with a Python that has python-docx."""
import pandas as pd
from pathlib import Path
from docx import Document
from docx.shared import Pt, Mm
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
R = Path(__file__).resolve().parents[1]; N = dict(resnet50="ResNet-50", vit_b16="ViT-B/16", mobilenetv3="MobileNetV3", swin_t="Swin-T", frozen_resnet50="ResNet-50 frozen", frozen_vit_b16="ViT-B/16 frozen")
f = lambda v, d=2: f"{v:.{d}f}".replace("-", "\u2212") if abs(round(v, d)) > 0 else f"{0:.{d}f}"
ci = lambda r, d=2: f"{f(r['mean'], d)} [{f(r.lo, d)}, {f(r.hi, d)}]"; p = lambda v: "" if pd.isna(v) else "<0.001" if v < .001 else f"{v:.3f}"
u = pd.read_csv(R/"audit/tierA_shared_ground_pairs.csv"); a = pd.read_csv(R/"audit/aid_pairs.csv"); a = a[a.ncc >= .9]; n = lambda d: len(set(d.i) | set(d.j))
T1 = pd.DataFrame([["UC Merced", "2,100", len(u), f"{n(u)} ({100*n(u)/2100:.1f}%)"], ["AID", "10,000", len(a), f"{n(a)} ({100*n(a)/10000:.1f}%)"]], columns=["Dataset", "Images", "Pairs", "Images sharing ground"])
q = pd.read_csv(R/"results/main/rq2_confidence.csv").set_index(["model", "group", "outcome"]); T2 = []
for m in N:
    o, s, c = q.loc[(m, "overlap", "d_margin")], q.loc[(m, "sham", "d_margin")], q.loc[(m, "overlap", "d_acc")]
    T2.append([N[m], ci(o), f(o.dz), p(o.p_holm) or "\u2013", ci(s), f(100*c["mean"], 1)])
T2 = pd.DataFrame(T2, columns=["Model", "Overlap [95% CI]", "dz", "p (Holm)", "Sham [95% CI]", "\u0394Acc. (pp)"])
w = pd.read_csv(R/"results/main/rq3_reliance.csv").set_index(["model", "test"]); T3 = []
for m in list(N)[:4]:
    o = w.loc[(m, "d_rel_mean")]; rho = lambda k: (lambda r: f"{f(r['mean'])} ({p(r.p_holm)})")(w.loc[(m, f"rho({k}, d_rel_mean)")]) if (m, f"rho({k}, d_rel_mean)") in w.index else "\u2013"
    T3.append([N[m], ci(o), p(o.p_holm), rho("d_ig"), rho("d_gradcam")])
T3 = pd.DataFrame(T3, columns=["Model", "Reliance change [95% CI]", "p (Holm)", "IG \u03c1 (p)", "Grad-CAM \u03c1 (p)"])
D = Document(); D.sections[0].left_margin = D.sections[0].right_margin = Mm(18); S = D.styles["Normal"]; S.font.name = "Times New Roman"; S.font.size = Pt(10); S.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman"); S.paragraph_format.space_after = Pt(0)
def border(cell, **k):
    b = OxmlElement("w:tcBorders")
    for e in ("top", "bottom"):
        if e in k: x = OxmlElement("w:"+e); x.set(qn("w:val"), "single"); x.set(qn("w:sz"), str(k[e])); x.set(qn("w:color"), "000000"); b.append(x)
    cell._tc.get_or_add_tcPr().append(b)
def table(cap, df, W, note):
    c = D.add_paragraph(cap); c.paragraph_format.space_before = Pt(14); c.paragraph_format.space_after = Pt(3); c.paragraph_format.keep_with_next = True
    t = D.add_table(len(df)+1, df.shape[1]); t.autofit = False
    for i, row in enumerate([list(df.columns), *df.values.tolist()]):
        for j, v in enumerate(row):
            x = t.cell(i, j); x.width = Mm(W[j]); g = x.paragraphs[0]; g.alignment = AL.LEFT if j == 0 else AL.CENTER; g.add_run(str(v)).bold = i == 0; m = OxmlElement("w:tcMar")
            for e in ("left", "right"): z = OxmlElement("w:"+e); z.set(qn("w:w"), "30"); z.set(qn("w:type"), "dxa"); m.append(z)
            border(x, **({"top": 8, "bottom": 4} if i == 0 else {"bottom": 8} if i == len(df) else {})); x._tc.get_or_add_tcPr().append(m)
    g = D.add_paragraph(note); g.paragraph_format.space_before = Pt(2); g.paragraph_format.right_indent = Mm(max(0, 179-sum(W)))
table("TABLE I. Images that share ground with another image of the same dataset.", T1, (22, 15, 12, 37), "Pairs confirmed at high-pass correlation of at least 0.90. All class pairs were searched in UC Merced, within-class pairs only in AID. Counts are lower bounds.")
table("TABLE II. Effect of one overlapping training image on the true-class margin (logits).", T2, (34, 40, 13, 19, 42, 24), "95 overlap clusters; 1,652 sham images. dz: standardised paired effect. Holm correction within the two main models (ResNet-50, ViT-B/16) and, separately, the two robustness models. Frozen rows are secondary and not corrected. pp: percentage points.")
table("TABLE III. Change in reliance on the shared region (logits) and its rank correlation with attribution change.", T3, (30, 48, 20, 33, 38), "89 clusters whose shared region could be masked; mean-fill masking. p values are Holm-corrected within each family. IG: integrated gradients.")
D.save(R/"results/main/PAPER_TABLES.docx")
for k, t in (("table1_overlap", T1), ("table2_confidence", T2), ("table3_reliance", T3)): t.to_csv(R/f"results/main/{k}.csv", index=False, encoding="utf-8-sig"); print(t.to_string(index=False).encode("ascii", "replace").decode())
