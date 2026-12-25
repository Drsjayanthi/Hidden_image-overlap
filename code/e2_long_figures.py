"""Figures for the 7-8 page version: Times New Roman 10 pt at final size, 600 dpi PNG + PDF. 86 mm (one column) or 178 mm (two columns). Insert at 100 %."""
import json, a9_figures as a, matplotlib as mpl, numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
from config import *
out = FIGS/"paper_long"; out.mkdir(exist_ok=True); a.FIGS = out; a.W = 86/25.4; mpl.rcParams.update({"font.family": "Times New Roman", "font.size": 10, **{k: 10 for k in ("axes.titlesize", "axes.labelsize", "xtick.labelsize", "ytick.labelsize", "legend.fontsize")}})
N = dict(resnet50="ResNet-50", vit_b16="ViT-B/16", mobilenetv3="MobileNetV3", swin_t="Swin-T"); T = pd.read_csv(ROOT/"results/main/image_predictions.csv", keep_default_na=False)
def examples():
    """Bottom row: every image that all four networks misclassified. Top row: for the same classes (plus medium residential, the main confusion partner), the image of median margin among those never misclassified."""
    k = T.groupby("idx").mis.sum(); M = T[T.idx.isin(k[k == 4].index)].groupby("idx").agg(label=("label", "first"), pred=("pred", "first"), np_=("pred", "nunique"), wrong=("wrong", "sum"), n=("n", "sum"), m=("margin", "mean"), file=("file", "first")).sort_values("m"); assert len(M) == 5 and (M.np_ == 1).all()
    G = T.groupby("idx").agg(label=("label", "first"), wrong=("wrong", "sum"), m=("margin", "mean"), file=("file", "first")); G = G[G.wrong == 0]; C = []; seen = set()
    for c in M.label:
        c = "mediumresidential" if c in seen else c; seen.add(c); q = G[G.label == c].sort_values("m"); C.append(q.iloc[len(q)//2])
    f, ax = plt.subplots(2, 5, figsize=(178/25.4, 94/25.4)); f.subplots_adjust(.004, .006, .996, .893, .06, .42)
    for r, D in enumerate((C, list(M.itertuples()))):
        for h, q in zip(ax[r], D):
            h.imshow(load(DATA/q.label/q.file), interpolation="none"); h.set_xticks([]); h.set_yticks([])
            for s in h.spines.values(): s.set(visible=True, color=a.BLUE if r == 0 else a.ORANGE, linewidth=1.8)
            for k, t in enumerate([a.nm(q.label)] if r == 0 else [f"\u2192 {a.nm(q.pred)}", a.nm(q.label)]): h.annotate(t, (0, 1), (0, 5+k*11), xycoords="axes fraction", textcoords="offset points", va="baseline")
    for h, t, d in ((ax[0, 0], "Correctly classified", 17), (ax[1, 0], "Misclassified by all four networks (true label \u2192 predicted)", 28)): h.annotate(t, (0, 1), (0, d), xycoords="axes fraction", textcoords="offset points", va="baseline", weight="bold")
    a.save(f, "fig_examples"); pd.concat([pd.DataFrame(C).assign(row="correct")[["row", "label", "file", "m"]], M.reset_index().assign(row="misclassified")[["row", "label", "file", "m", "pred", "wrong", "n"]]]).to_csv(ROOT/"results/main/example_images.csv", index=False); print(M.to_string())
def recall():
    d = pd.read_csv(AUDIT/"detector_recall.csv"); f, ax = plt.subplots(figsize=(a.W, 1.85)); f.subplots_adjust(.17, .25, .97, .94); ax.plot(100*d.overlap, 100*d.recall, "-o", color=a.BLUE, lw=1.6, ms=5.5, mec="white", mew=.8)
    med = 100*a.A.overlap.median(); ax.axvline(med, color=a.MUTE, lw=.8, ls=(0, (4, 3))); ax.text(med+.7, 12, "median of\nconfirmed pairs", va="center", linespacing=1.05); ax.set(xlabel="Shared area (% of image)", ylabel="Pairs found (%)", ylim=(0, 105), xlim=(0, 32)); ax.yaxis.grid(True, color=a.GRID, lw=.5); a.save(f, "fig_recall")
def scatter():
    o = {u["cluster"]: 100*u["overlap"] for p in json.loads((MANIF/"conference_plan.json").read_text()) for u in p["units"]}; f, ax = plt.subplots(1, 2, figsize=(a.W, 1.95), sharey=True); f.subplots_adjust(.13, .25, .985, .89, .15); hid = 0
    for h, m in zip(ax, ("resnet50", "vit_b16")):
        d = pd.read_csv(ROOT/f"results/main/clusters_{m}.csv"); h.axhline(0, color=a.MUTE, lw=.8); h.scatter(d.key.map(o), d.d_margin, s=11, color=a.BLUE, alpha=.7, lw=0); h.set_title(N[m], loc="left", pad=3); h.set_xlim(0, 105); h.xaxis.set_major_locator(FixedLocator([0, 50, 100])); print(m, "range", d.d_margin.min(), d.d_margin.max())
    ax[0].set_ylabel("\u0394 margin (logits)", labelpad=1); f.text(.56, .03, "Shared area (% of image)", ha="center"); a.save(f, "fig_scatter")
if __name__ == "__main__":
    examples(); recall(); scatter(); a.fig2(); a.fig3()
