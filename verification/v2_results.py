"""Verification 2 and 3: every main and RQ3 result recomputed from raw predictions, then stress tests. Does not import the study's analysis code."""
import json, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import rankdata, wilcoxon, ttest_1samp
R = Path(__file__).resolve().parents[1]; P = json.loads((R/"manifests/conference_plan.json").read_text()); rng = np.random.default_rng(777); NET = ("resnet50", "vit_b16", "mobilenetv3", "swin_t", "frozen_resnet50", "frozen_vit_b16")
q = pd.read_csv(R/"results/main/rq2_confidence.csv").set_index(["model", "group", "outcome"]); w = pd.read_csv(R/"results/main/rq3_reliance.csv").set_index(["model", "test"]); lab = pd.read_csv(R/"manifests/groups.csv").cls.values
def stats(z):
    l, y = z["logits"].astype(float), z["y"].astype(int); k = np.arange(len(y)); o = l.copy(); o[k, y] = -np.inf; lse = np.logaddexp.reduce(l, 1); return l[k, y]-o.max(1), lse-l[k, y], (l.argmax(1) == y).astype(float)
def flip(d, n=100000): return ((np.abs((rng.choice([-1., 1.], (n, len(d)))@d)/len(d)) >= abs(d.mean())-1e-12).sum()+1)/(n+1)
def boot(d, n=20000): return np.percentile(d[rng.integers(0, len(d), (n, len(d)))].mean(1), [2.5, 97.5])
def holm(p): o = np.argsort(p); a = np.maximum.accumulate(np.array(p)[o]*np.arange(len(p), 0, -1)); r = np.empty(len(p)); r[o] = np.minimum(a, 1); return r
worst = 0; ps = {}
for m in NET:
    U, Sh, RAW = [], [], []
    for ci, p in enumerate(P):
        Z = []
        for a in (0, 1):
            with np.load(R/f"runs/main/{m}_{p['id']}_a{a}.npz") as z: Z.append((z["idx"].copy(), *stats(z), z["ex"].copy(), list(z["excols"])))
        n = len(p["units"]); assert (Z[0][0] == Z[1][0]).all() and list(Z[0][0]) == [u["target"] for u in p["units"]]+[s["target"] for s in p["sham"]]
        D = np.stack([Z[1][k]-Z[0][k] for k in (1, 2, 3)], 1)                                   # arm 1 minus arm 0: margin, loss, accuracy
        rel = {}
        if len(Z[0][4]):
            K = Z[0][5]; e = [pd.DataFrame(Z[a][4], columns=K).set_index("cluster") for a in (0, 1)]; rel = {c: (e[1].loc[c], e[0].loc[c]) for c in e[0].index}
        for k, u in enumerate(p["units"]):
            s = 1 if u["exposed_arm"] == 1 else -1; r = dict(c=u["cluster"], cfg=ci, cls=lab[u["target"]], raw=D[k, 0], s=s, m=s*D[k, 0], nll=s*D[k, 1], acc=s*D[k, 2])
            if u["cluster"] in rel:
                a, b = rel[u["cluster"]]; r |= {f"r_{f}": s*((a[f"m_mirror_{f}"]-a[f"m_shared_{f}"])-(b[f"m_mirror_{f}"]-b[f"m_shared_{f}"])) for f in ("mean", "blur")}; r |= {g: s*((a[f"{g}_shared"]-a[f"{g}_mirror"])-(b[f"{g}_shared"]-b[f"{g}_mirror"])) for g in ("ig", "gradcam") if f"{g}_shared" in a.index}
            U.append(r)
        for k, t in enumerate(p["sham"]): s = 1 if t["exposed_arm"] == 1 else -1; Sh.append((t["target"], s*D[n+k, 0]))
    U = pd.DataFrame(U); c = U.groupby("c").mean(numeric_only=True); d = c.m.values; o = q.loc[(m, "overlap", "d_margin")]; sh = pd.DataFrame(Sh).groupby(0)[1].mean(); assert len(d) == 95 and (U.groupby("c").size() == 6).all() and len(sh) == 1652
    dif = max(abs(d.mean()-o["mean"]), abs(d.mean()/d.std(ddof=1)-o.dz), abs(c.nll.mean()-q.loc[(m, "overlap", "d_nll")]["mean"]), abs(c.acc.mean()-q.loc[(m, "overlap", "d_acc")]["mean"]), abs(sh.mean()-q.loc[(m, "sham", "d_margin")]["mean"])); worst = max(worst, dif); pf = flip(d); ps[m] = pf; b = boot(d)
    print(f"\n{m}: margin {d.mean():.3f} [{b[0]:.3f}, {b[1]:.3f}] (paper [{o.lo:.3f}, {o.hi:.3f}]) dz {d.mean()/d.std(ddof=1):.3f} sign-flip p {pf:.5f} (paper {o.p:.5f}) | max difference {dif:.1e}")
    # stress tests ---------------------------------------------------------------
    grp = [g.index.values for _, g in U.groupby(["cfg", "cls"])]; raw = U.raw.values; cl = pd.factorize(U.c)[0]; B = 10000; tot = np.zeros(B); obs = abs((raw*U.s.values).mean())
    for g in grp: k = len(g); st = rng.integers(0, 2, (B, 1)); sg = np.where((np.arange(k)+st) % 2 == 1, 1., -1.); sg = np.take_along_axis(sg, rng.random((B, k)).argsort(1), 1); tot += sg@raw[g]
    pr = ((np.abs(tot/len(raw)) >= obs-1e-12).sum()+1)/(B+1); cm = U.groupby("cls").m.mean(); lo = [U[U.cls != k].groupby("c").m.mean() for k in cm.index]; loo = [x.mean() for x in lo]; rep = U.assign(rep=U.cfg//10).groupby("rep").m.mean()
    print(f"   re-randomised design p {pr:.4f} | t-test {ttest_1samp(d, 0).pvalue:.4f} | Wilcoxon {wilcoxon(d).pvalue:.4f} | median {np.median(d):.3f} | leave one class out {min(loo):.3f}..{max(loo):.3f}, largest p {max(ttest_1samp(x, 0).pvalue for x in lo):.4f} | repeats {rep.round(2).tolist()} | positive classes {(cm > 0).sum()}/{len(cm)}")
    if "r_mean" in c:
        k = c.dropna(subset=["r_mean"]); P3 = []
        for f in ("mean", "blur"): x = k["r_"+f].values; worst = max(worst, abs(x.mean()-w.loc[(m, "d_rel_"+f)]["mean"])); P3.append(f"{f} {x.mean():.3f} p {flip(x):.3f}")
        for g in ("ig", "gradcam"):
            if g in k: rh = np.corrcoef(rankdata(k[g]), rankdata(k.r_mean))[0, 1]; worst = max(worst, abs(rh-w.loc[(m, f"rho(d_{g}, d_rel_mean)")]["mean"])); P3.append(f"rho {g} {rh:.3f}")
        print("   RQ3 n", len(k), "|", " | ".join(P3))
print("\nHolm main", holm([ps["resnet50"], ps["vit_b16"]]).round(5), "robustness", holm([ps["mobilenetv3"], ps["swin_t"]]).round(5)); print("LARGEST DIFFERENCE from the published result files: %.2e" % worst)
