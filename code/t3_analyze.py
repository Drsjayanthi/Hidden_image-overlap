"""Conference experiment, step 3: pre-specified analysis. Refuses to run on incomplete results (outcomes stay sealed until then).
Unit = overlap cluster (mean over 3 repeats x 2 role swaps). RQ2: change in true-class margin. RQ3: change in reliance on the shared
region, and whether attribution follows it. Tests: two-sided sign-flip, Holm within family; BCa bootstrap intervals."""
import json, argparse, numpy as np, pandas as pd, matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from config import *
from t1_plan import PLAN, RUNS
from t2_train import MAIN, EXTRA
NETS = MAIN+EXTRA; EQ = .35; BLUE, ORANGE, MUTE = "#257de0", "#f47230", "#52514e"
def mg(L, y): L = L.astype(float).copy(); k = np.arange(len(y)); t = L[k, y].copy(); L[k, y] = -np.inf; return t-L.max(1)
def nll(L, y): L = L.astype(float); return np.logaddexp.reduce(L, 1)-L[np.arange(len(y)), y]
def flip(d, n=100_000, seed=SEED):
    r = np.random.default_rng(seed); o = abs(d.mean()); c = 0
    for _ in range(n//5000): c += (np.abs((r.integers(0, 2, (5000, len(d)))*2-1)@d)/len(d) >= o-1e-12).sum()
    return (c+1)/(n+1)
def boot(f, x, level=.95): return stats.bootstrap(x, f, paired=True, vectorized=False, n_resamples=5000, confidence_level=level, method="BCa", random_state=np.random.default_rng(SEED)).confidence_interval
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); a = np.empty(len(p)); a[o] = np.minimum(1, np.maximum.accumulate(p[o]*(len(p)-np.arange(len(p))))); return a
dz = lambda d: d.mean()/d.std(ddof=1)
def one(d): lo, hi = boot(np.mean, (d,)); z = boot(dz, (d,), .90); return dict(n=len(d), mean=d.mean(), lo=lo, hi=hi, dz=dz(d), dz90_lo=z.low, dz90_hi=z.high, p=flip(d), equivalent=bool(z.low > -EQ and z.high < EQ))
def collect(P, name, out):
    U, S, X = [], [], []
    for p in P:
        z = [np.load(out/f"{name}_{p['id']}_a{a}.npz", allow_pickle=False) for a in (0, 1)]; assert (z[0]["idx"] == z[1]["idx"]).all()
        y = z[0]["y"]; M, N = [mg(q["logits"], y) for q in z], [nll(q["logits"], y) for q in z]; C = [q["logits"].argmax(1) == y for q in z]; k = len(p["units"])
        for i, u in enumerate(p["units"]+p["sham"]):
            e = u["exposed_arm"]; r = dict(d_margin=M[e][i]-M[1-e][i], d_nll=N[e][i]-N[1-e][i], d_acc=float(C[e][i])-float(C[1-e][i]), acc_control=float(C[1-e][i]), key=u.get("cluster", u["target"])); (U if i < k else S).append(r)
        if len(z[0]["ex"]):
            E = [pd.DataFrame(q["ex"], columns=q["excols"]).set_index("cluster") for q in z]
            for u in p["units"]:
                if u["maskable"]:
                    a, b = E[u["exposed_arm"]].loc[u["cluster"]], E[1-u["exposed_arm"]].loc[u["cluster"]]; rel = lambda q, f: q[f"m_mirror_{f}"]-q[f"m_shared_{f}"]
                    r = dict(key=u["cluster"], d_rel_mean=rel(a, "mean")-rel(b, "mean"), d_rel_blur=rel(a, "blur")-rel(b, "blur"))
                    for m in ("ig", "gradcam"):
                        if f"{m}_shared" in a: r[f"d_{m}"] = (a[f"{m}_shared"]-a[f"{m}_mirror"])-(b[f"{m}_shared"]-b[f"{m}_mirror"])
                    X.append(r)
    g = lambda r: pd.DataFrame(r).groupby("key").mean(); return g(U), g(S), g(X) if X else None
def analyse(P, out, dest, names=None):
    names = names or [*NETS, *("frozen_"+n for n in MAIN)]; miss = [f"{n}_{p['id']}_a{a}" for n in names for p in P for a in (0, 1) if not (out/f"{n}_{p['id']}_a{a}.npz").exists()]
    assert not miss, f"{len(miss)} runs missing (first: {miss[0]}). Outcomes stay sealed until every run is finished."
    dest.mkdir(parents=True, exist_ok=True); R, X = [], []; keep = {}
    for n in names:
        U, S, E = collect(P, n, out); keep[n] = (U, S, E); U.to_csv(dest/f"clusters_{n}.csv")
        for grp, D in (("overlap", U), ("sham", S)):
            for m in ("d_margin", "d_nll", "d_acc"): R.append(dict(model=n, group=grp, outcome=m, role=("primary" if n in MAIN else "robustness" if n in EXTRA else "secondary") if (grp == "overlap" and m == "d_margin") else "secondary", acc_control=D.acc_control.mean(), **(one(D[m].values) if D[m].std() > 0 else dict(n=len(D), mean=D[m].mean()))))
        if E is not None:
            for m in ("d_rel_mean", "d_rel_blur"): X.append(dict(model=n, test=m, role="confirmatory" if m == "d_rel_mean" else "sensitivity", **one(E[m].values)))
            for m in ("d_ig", "d_gradcam"):
                if m in E: rho = lambda a, b: stats.spearmanr(a, b)[0]; ci = boot(rho, (E[m].values, E.d_rel_mean.values)); X.append(dict(model=n, test=f"rho({m}, d_rel_mean)", role="confirmatory", n=len(E), mean=rho(E[m].values, E.d_rel_mean.values), lo=ci.low, hi=ci.high, p=stats.permutation_test((E[m].values,), lambda a: stats.spearmanr(a, E.d_rel_mean.values)[0], permutation_type="pairings", n_resamples=9999, random_state=np.random.default_rng(SEED)).pvalue))
    R, X = pd.DataFrame(R), pd.DataFrame(X); X["family"] = np.where(X.model.isin(EXTRA), "robustness", "main")
    for role in ("primary", "robustness"):                            # separate families: adding models leaves the main test unchanged
        k = R.role == role
        if k.any(): R.loc[k, "p_holm"] = holm(R.p[k])
    for fam in X.family.unique():
        for sel in (X.test.eq("d_rel_mean"), X.test.str.startswith("rho")): sel = sel & (X.family == fam); X.loc[sel, "p_holm"] = holm(X.p[sel])
    R.to_csv(dest/"rq2_confidence.csv", index=False); X.to_csv(dest/"rq3_reliance.csv", index=False); return R, X, keep
def figures(R, X, dest):
    """86 mm wide = IGARSS column; Times New Roman 10 pt at final size. Insert at 100 %."""
    mpl.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "pdf.fonttype": 42}); W = 86/25.4
    lab = dict(resnet50="ResNet-50", vit_b16="ViT-B/16", mobilenetv3="MobileNetV3", swin_t="Swin-T", frozen_resnet50="ResNet-50 frozen", frozen_vit_b16="ViT-B/16 frozen")
    def forest(D, xl, fn, two):
        f, ax = plt.subplots(figsize=(W, .55+.42*len(D))); ax.axvline(0, color=MUTE, lw=.7); y = np.arange(len(D))[::-1]
        for (grp, c, mk, o) in (("overlap", BLUE, "o", .14), ("sham", ORANGE, "s", -.14)) if two else ((None, BLUE, "o", 0),):
            q = D if not two else [d[grp] for d in D]; ax.hlines(y+o, [r["lo"] for r in q], [r["hi"] for r in q], color=c, lw=1.6); ax.plot([r["mean"] for r in q], y+o, mk, color=c, ms=5, mec="white", mew=.6, label={"overlap": "overlap", "sham": "sham control"}.get(grp))
        ax.set_yticks(y, [lab[(r["overlap"] if two else r)["model"]] for r in D]); ax.tick_params(axis="y", length=0); ax.set_ylim(-.6, len(D)-.4); ax.set_xlabel(xl)
        if two: f.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, handletextpad=.2)
        f.tight_layout(pad=.3, rect=(0, 0, 1, .9 if two else 1)); [f.savefig(dest/f"{fn}.{e}", dpi=600) for e in ("png", "pdf")]; plt.close(f)
    Q = R[R.outcome == "d_margin"]; forest([{g: Q[(Q.model == m) & (Q.group == g)].iloc[0] for g in ("overlap", "sham")} for m in Q.model.unique()], "Change in true-class margin (logits)", "fig_rq2_margin", True)
    forest([r for _, r in X[X.test == "d_rel_mean"].iterrows()], "Change in reliance on shared region (logits)", "fig_rq3_reliance", False)
def main(smoke=False):
    P = json.loads(PLAN.read_text()); out = RUNS/("smoke" if smoke else "main"); dest = ROOT/"results"/("smoke" if smoke else "main"); R, X, _ = analyse(P[:2] if smoke else P, out, dest); figures(R, X, dest); return R, X
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--smoke", action="store_true"); s = a.parse_args().smoke; R, X = main(s)
    if s: print("smoke analysis finished; values not shown because they carry no information")
    else: print(R[R.outcome == "d_margin"].round(4).to_string()); print(X.round(4).to_string())
