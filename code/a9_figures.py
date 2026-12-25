"""Figures drawn at FINAL printed size (84 mm single column), 600 dpi PNG + vector PDF. Place at 100 %; do not rescale.
All text is 8 pt or larger at that size."""
import numpy as np, pandas as pd, matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from PIL import Image
from config import *
W = 84/25.4; BLUE, ORANGE, INK, MUTE, GRID = "#257de0", "#f47230", "#0b0b0b", "#52514e", "#dddcd8"
mpl.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "axes.edgecolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE, "axes.labelcolor": INK, "text.color": INK,
    "xtick.major.width": .6, "ytick.major.width": 0, "pdf.fonttype": 42, "savefig.dpi": 600})
def save(f, n):
    f.savefig(FIGS/f"{n}.png", dpi=600); f.savefig(FIGS/f"{n}.pdf", dpi=600); plt.close(f)
    im = Image.open(FIGS/f"{n}.png"); print(n, im.size, [round(v) for v in im.info["dpi"]], f"{im.width/600*25.4:.0f} x {im.height/600*25.4:.0f} mm")
A = pd.read_csv(AUDIT/"tierA_shared_ground_pairs.csv"); g = pd.read_csv(MANIF/"groups.csv"); E = pd.read_csv(AUDIT/"random_split_exposure.csv")
nice = dict(baseballdiamond="baseball diamond", tenniscourt="tennis court", mediumresidential="medium resid.", denseresidential="dense resid.", sparseresidential="sparse resid.", mobilehomepark="mobile home park", storagetanks="storage tanks", parkinglot="parking lot", golfcourse="golf course")
nm = lambda c: nice.get(c, c)
def fig1():
    ids = [("airplane/airplane85.tif", "airplane/airplane90.tif"), ("baseballdiamond/baseballdiamond20.tif", "tenniscourt/tenniscourt12.tif"), ("intersection/intersection88.tif", "mediumresidential/mediumresidential49.tif")]
    f, ax = plt.subplots(2, 3, figsize=(W, W*.80)); f.subplots_adjust(0.005, .01, .995, .935, .04, .17)
    for r, (a, b) in enumerate(ids):
        q = A[(A.file_i == a) & (A.file_j == b)].iloc[0]; x0, x1, y0, y1 = max(0, q.dx), min(256, 256+q.dx), max(0, q.dy), min(256, 256+q.dy)
        for c, (p, ox, oy) in enumerate(((a, q.dx, q.dy), (b, 0, 0))):
            h = ax[c, r]; h.imshow(load(DATA/p), interpolation="none"); h.add_patch(Rectangle((x0-ox+1, y0-oy+1), x1-x0-3, y1-y0-3, fill=False, ec="#ffe600", lw=1.6)); h.set_xticks([]); h.set_yticks([])
            for s in h.spines.values(): s.set_visible(False)
            h.set_title(f"({'abc'[r]}) {nm(p.split('/')[0])}" if c == 0 else nm(p.split("/")[0]), loc="left", pad=2.5)
    save(f, "fig1_shared_ground_examples")
def fig2():
    n = g.groupby("cls").has_twin.sum(); x = g.idx.isin(set(A[A.cross_class].i) | set(A[A.cross_class].j)); c = g[x].groupby("cls").size().reindex(n.index).fillna(0); o = n.sort_values().index
    f, ax = plt.subplots(figsize=(W, 3.35)); f.subplots_adjust(.345, .125, .975, .925); yy = np.arange(len(o))
    ax.barh(yy, (n-c)[o], .68, color=BLUE, label="same class only"); ax.barh(yy, c[o], .68, left=(n-c)[o], color=ORANGE, edgecolor="white", lw=.6, label="different class")
    for k, v in enumerate(n[o]): ax.text(v+.7, k, int(v), va="center")
    ax.set_yticks(yy, [nm(k) for k in o]); ax.set_ylim(-.6, len(o)-.4); ax.set_xlim(0, 45); ax.set_xlabel("Images sharing ground (of 100)"); ax.xaxis.grid(True, color=GRID, lw=.5); ax.set_axisbelow(True)
    f.legend(*ax.get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False, handlelength=1, columnspacing=1, bbox_to_anchor=(.99, 1.005)); save(f, "fig2_overlap_by_class")
def fig3():
    f, ax = plt.subplots(figsize=(W, 1.9)); f.subplots_adjust(.27, .23, .97, .97); k = np.arange(len(E))[::-1]
    ax.hlines(k, E.pct_lo, E.pct_hi, color=BLUE, lw=2); ax.plot(E.pct, k, "o", color=BLUE, ms=5.5, mec="white", mew=.8)
    for y, v, h in zip(k, E.pct, E.pct_hi): ax.text(h+.35, y, f"{v:.1f}%", va="center")
    ax.set_yticks(k, E.split); ax.set_ylabel("Random split"); ax.set_xlim(0, 16); ax.set_ylim(-.5, 3.5); ax.set_xlabel("Test images sharing ground with training (%)"); ax.xaxis.grid(True, color=GRID, lw=.5); ax.set_axisbelow(True); save(f, "fig3_random_split_exposure")
def fig4():
    f = plt.figure(figsize=(W, 3.5)); ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 84); ax.set_ylim(0, 89); ax.axis("off")
    def box(x, y, w, h, t, ec=MUTE, fc="white"): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", ec=ec, fc=fc, lw=.9)); ax.text(x+w/2, y+h/2, t, ha="center", va="center", linespacing=1.15)
    def arr(a, b): ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", lw=.9, color=MUTE, shrinkA=0, shrinkB=0, mutation_scale=7))
    box(12, 76, 60, 11, "Same test image, same fold,\nsame training-set size"); arr((30, 76), (21, 68)); arr((54, 76), (63, 68))
    box(2, 53, 38, 15, "Exposed model\ntraining includes the\noverlapping image", BLUE, "#eaf2fc"); box(44, 53, 38, 15, "Control model\nslot filled by unrelated\nsame-class image", ORANGE, "#fdf0ea"); arr((21, 53), (30, 45)); arr((63, 53), (54, 45))
    box(12, 36, 60, 9, "Difference within the same image"); arr((24, 36), (14, 27)); arr((42, 36), (42, 27)); arr((60, 36), (70, 27))
    box(1, 11, 26, 16, "Confidence\ntrue-class\nmargin (RQ2)"); box(29, 11, 26, 16, "Overlap dose\n0 to 75%\n(RQ3)"); box(57, 11, 26, 16, "Reliance on\nshared pixels\n(RQ4)")
    ax.text(42, 4.5, "Negative control: images with no overlap", ha="center", va="center", color=MUTE); save(f, "fig4_conceptual_framework")
if __name__ == "__main__": fig1(); fig2(); fig3(); fig4()
