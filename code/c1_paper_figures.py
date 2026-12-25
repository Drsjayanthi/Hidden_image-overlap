"""Paper figures for the IGARSS template: 86 mm column, Times New Roman 10 pt at final size, 600 dpi PNG + PDF. Insert at 100 %."""
import a9_figures as a, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from config import *
a.nice = dict(a.nice, baseballdiamond="baseball")
out = FIGS/"conference"; out.mkdir(exist_ok=True); a.FIGS = out; a.W = 86/25.4
mpl.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "axes.titlesize": 10})
def design():
    f = plt.figure(figsize=(a.W, 2.75)); ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 86); ax.set_ylim(0, 70); ax.axis("off")
    def box(x, y, w, h, t, ec=a.MUTE, fc="white"): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", ec=ec, fc=fc, lw=.9)); ax.text(x+w/2, y+h/2-.3, t, ha="center", va="center", linespacing=1.1)
    def arr(p, q): ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", lw=.9, color=a.MUTE, shrinkA=0, shrinkB=0, mutation_scale=7))
    box(14, 60, 58, 8.5, "Same test image, seed and training size"); arr((30, 60), (21, 54)); arr((56, 60), (65, 54))
    box(1, 39, 41, 15, "Exposed model\noverlapping image\nin training", a.BLUE, "#eaf2fc"); box(44, 39, 41, 15, "Control model\nunrelated same-class\nimage in training", a.ORANGE, "#fdf0ea"); arr((21, 39), (30, 33)); arr((65, 39), (56, 33))
    box(14, 24.5, 58, 8.5, "Difference within the same image"); arr((30, 24.5), (21, 18.5)); arr((56, 24.5), (65, 18.5))
    box(1, 7.5, 41, 11, "RQ2: true-class\nmargin"); box(44, 7.5, 41, 11, "RQ3: reliance on\nshared pixels"); ax.text(43, 3, "Sham control: images with no known overlap", ha="center", va="center", color=a.MUTE); a.save(f, "fig2_design")
if __name__ == "__main__": a.fig1(); design()
