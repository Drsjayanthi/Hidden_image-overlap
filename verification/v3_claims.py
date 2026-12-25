"""Verification of the remaining claims in the text: direct test of attribution, hashing, random splits, error analysis, run time. Independent of the study's analysis code."""
import json, sys, numpy as np, pandas as pd
from pathlib import Path
from scipy.fft import dctn
from scipy.stats import rankdata, spearmanr
from PIL import Image
R = Path(__file__).resolve().parents[1]; DATA = Path(__import__("os").environ.get("UCM_DATA", R/"data/UCMerced_LandUse/Images")); P = json.loads((R/"manifests/conference_plan.json").read_text()); rng = np.random.default_rng(99); NET = ("resnet50", "vit_b16", "mobilenetv3", "swin_t")
g = pd.read_csv(R/"manifests/groups.csv"); lab = g.cls.values; A = pd.read_csv(R/"audit/tierA_shared_ground_pairs.csv"); fs = sorted(DATA.rglob("*.tif"), key=lambda p: (p.parent.name, p.name))
def flip(d, n=100000): return ((np.abs((rng.choice([-1., 1.], (n, len(d)))@d)/len(d)) >= abs(d.mean())-1e-12).sum()+1)/(n+1)
def ci(d, q=(2.5, 97.5)): b = d[rng.integers(0, len(d), (20000, len(d)))]; return np.percentile(b.mean(1), q), np.percentile(b.mean(1)/b.std(1, ddof=1), (5, 95))
print("A. Does exposure change the attribution share (%) of the shared region? exposed minus control"); out = []
for m in NET:
    U = []
    for p in P:
        E = []
        for a in (0, 1):
            with np.load(R/f"runs/main/{m}_{p['id']}_a{a}.npz") as z: E.append(pd.DataFrame(z["ex"], columns=z["excols"]).set_index("cluster"))
        for u in p["units"]:
            if u["maskable"]:
                e, c = E[u["exposed_arm"]].loc[u["cluster"]], E[1-u["exposed_arm"]].loc[u["cluster"]]; r = dict(c=u["cluster"], rel=(e.m_mirror_mean-e.m_shared_mean)-(c.m_mirror_mean-c.m_shared_mean))
                for k in ("ig", "gradcam"):
                    if f"{k}_shared" in e: r |= {k: 100*(e[f"{k}_shared"]-c[f"{k}_shared"]), k+"_net": 100*((e[f"{k}_shared"]-e[f"{k}_mirror"])-(c[f"{k}_shared"]-c[f"{k}_mirror"])), k+"_ctl": 100*c[f"{k}_shared"]}
                U.append(r)
    c = pd.DataFrame(U).groupby("c").mean()
    for k in ("ig", "gradcam"):
        if k in c:
            for v in (k, k+"_net"): d = c[v].values; b, z = ci(d); out.append(dict(model=m, method=k, measure="shared" if v == k else "shared minus mirror", n=len(d), mean=d.mean(), lo=b[0], hi=b[1], dz=d.mean()/d.std(ddof=1), dz90_lo=z[0], dz90_hi=z[1], p=flip(d), control_share=c[k+"_ctl"].mean(), rho_with_reliance=np.corrcoef(rankdata(d), rankdata(c.rel))[0, 1]))
O = pd.DataFrame(out); O["negligible"] = (O.dz90_lo > -.35) & (O.dz90_hi < .35); O.to_csv(R/"verification/attribution_direct_test.csv", index=False); print(O.round(3).to_string(index=False))
print("\nB. Hashing"); X = [np.asarray(Image.open(p).convert("RGB")) for p in fs]; key = {}
for i, x in enumerate(X): key.setdefault((x.shape, x.tobytes()), []).append(i)
print("pixel-identical groups:", [v for v in key.values() if len(v) > 1])
def ph(i): d = dctn(np.asarray(Image.fromarray(X[i]).convert("L").resize((32, 32), Image.LANCZOS), float), norm="ortho")[:8, :8].ravel(); return d > np.median(d[1:])
Hh = np.stack([ph(i) for i in range(len(X))]).astype(np.int16); D = 64-(Hh@Hh.T+(1-Hh)@(1-Hh).T); pa = D[A.i, A.j]; iu = np.triu_indices(len(X), 1); al = D[iu]
for t in (4, 8, 10, 12): print(f"perceptual hash distance <= {t}: finds {(pa <= t).sum()} of {len(pa)} pairs; flags {(al <= t).sum()} pairs in total")
print("\nC. Random stratified splits, independent draw"); cls = np.unique(lab, return_inverse=True)[1]; I, J = A.i.values, A.j.values
for nm, tr, te in (("80/20", 80, 20), ("60/20/20", 60, 20), ("50/50", 50, 50), ("20/80", 20, 80)):
    S = []
    for _ in range(3000):
        o = rng.random((21, 100)).argsort(1); r = np.empty(2100, int); r[np.argsort(cls, kind="stable")] = o.ravel(); T, E = r < tr, r >= 100-te; h = np.zeros(2100, bool); h[I[E[I] & T[J]]] = 1; h[J[E[J] & T[I]]] = 1; S.append(h.sum()/(21*te)*100)
    S = np.array(S); print(nm, f"mean {S.mean():.1f}% range {np.percentile(S, 2.5):.1f}-{np.percentile(S, 97.5):.1f} clean splits {(S == 0).sum()}")
print("\nD. Error analysis, recomputed"); M = {}
for m in NET:
    w = np.zeros(2100); n = np.zeros(2100)
    for p in P:
        ex = {u["target"]: u["exposed_arm"] for u in p["units"]}
        for a in (0, 1):
            with np.load(R/f"runs/main/{m}_{p['id']}_a{a}.npz") as z:
                for i, q, t in zip(z["idx"], z["logits"].argmax(1), z["y"]):
                    if ex.get(int(i)) != a: n[i] += 1; w[i] += q != t
    M[m] = np.where(n > 0, w/np.maximum(n, 1), 0) > .5; print(m, f"accuracy {100-100*w.sum()/n.sum():.1f}% images {int((n > 0).sum())} misclassified {int(M[m].sum())}")
k = sum(v.astype(int) for v in M.values()); print("by all four:", [fs[i].name for i in np.where(k == 4)[0]], "| by none of", int((n > 0).sum()), ":", int(((k == 0) & (n > 0)).sum()))
L = pd.read_json(R/"runs/main/train_log.jsonl", lines=True); print("\nE. runs", len(L), "hours", round(L.seconds.sum()/3600, 2), "train size", L.n_train.min(), L.n_train.max(), "mean", round(L.n_train.mean()), "| pairs searched", 2100*2099//2)
