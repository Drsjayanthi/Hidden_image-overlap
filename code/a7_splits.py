"""Audit 7: exposure under ordinary random splits, leakage-safe folds with assertions, and detectable effect sizes."""
import json, sys, hashlib, numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import brentq
from config import *
g = pd.read_csv(MANIF/"groups.csv"); A = pd.read_csv(AUDIT/"tierA_shared_ground_pairs.csv"); N = len(g); y = pd.factorize(g.cls)[0]; rng = np.random.default_rng(SEED)
by = np.stack([np.where(y == c)[0] for c in range(21)]); ai, aj, cc = A.i.values, A.j.values, A.cross_class.values
rows = []
for name, ntr, nte in (("80/20", 80, 20), ("60/20/20", 60, 20), ("50/50", 50, 50), ("20/80", 20, 80)):
    r = []
    for _ in range(5000):
        o = np.take_along_axis(by, rng.permuted(np.tile(np.arange(100), (21, 1)), axis=1), 1); s = np.zeros(N, int); s[o[:, :ntr]] = 1; s[o[:, 100-nte:]] = 2
        hit, bad = np.zeros(N, bool), np.zeros(N, bool)
        for a, b in ((ai, aj), (aj, ai)):
            m = (s[a] == 1) & (s[b] == 2); hit[b[m]] = True; bad[b[m & cc]] = True
        r.append((hit.sum(), bad.sum()))
    r = np.array(r); n = 21*nte; q = np.percentile(r[:, 0], [2.5, 97.5])
    rows.append(dict(split=name, n_test=n, exposed_mean=r[:, 0].mean(), exposed_lo=q[0], exposed_hi=q[1], pct=100*r[:, 0].mean()/n, pct_lo=100*q[0]/n, pct_hi=100*q[1]/n, conflicting_label_mean=r[:, 1].mean(), p_clean_split=(r[:, 0] == 0).mean()))
E = pd.DataFrame(rows); E.to_csv(AUDIT/"random_split_exposure.csv", index=False); print(E.round(2).to_string())
# leakage-safe folds: greedy, largest groups first, minimise class imbalance
def folds(seed, K=5):
    r = np.random.default_rng(seed); G = [x.index.values for _, x in g.groupby("groupB")]; G = sorted((G[k] for k in r.permutation(len(G))), key=lambda v: -len(v))
    cnt, f = np.zeros((K, 21)), np.full(N, -1)
    for ix in G:
        h = np.bincount(y[ix], minlength=21); cost = [((cnt[k]+h)**2-cnt[k]**2)[h > 0].sum()+1e-3*cnt[k].sum()+1e-6*r.random() for k in range(K)]
        k = int(np.argmin(cost)); cnt[k] += h; f[ix] = k
    return f, cnt
out = g[["idx", "rel", "cls", "sha256", "clusterA", "groupB"]].copy()
for rep in range(3):
    f, cnt = folds(SEED+rep); out[f"fold_rep{rep}"] = f
    assert (f >= 0).all() and out.groupby("groupB")[f"fold_rep{rep}"].nunique().max() == 1 and (f[ai] == f[aj]).all(), "LEAK"
    print("rep", rep, "fold sizes", cnt.sum(1).astype(int), "class count range per fold", int(cnt.min()), int(cnt.max()))
out.to_csv(MANIF/"folds_group_aware.csv", index=False)
# design size: clusters usable for the within-image contrast
S = A[~A.cross_class]; same = g.clusterA[np.r_[S.i, S.j]]; nsame = same.nunique(); nimg = len(set(S.i) | set(S.j)); X = A[A.cross_class]; ncr = g.clusterA[X.i].nunique()
def mdes(n, alpha, power=.8):
    p = lambda d: stats.nct.sf(stats.t.ppf(1-alpha/2, n-1), n-1, d*np.sqrt(n)); return brentq(lambda d: p(d)-power, .01, 5)
z = dict(same_class_clusters=int(nsame), same_class_images=nimg, cross_class_pairs=len(X), cross_class_clusters=int(ncr),
         mdes_dz_natural_alpha025=round(mdes(nsame, .025), 3), mdes_dz_natural_alpha0125=round(mdes(nsame, .0125), 3), mdes_dz_crossclass_alpha05=round(mdes(ncr, .05), 3),
         mdes_dz_controlled=round(mdes(g.groupB.nunique(), .025), 3), n_groupB=int(g.groupB.nunique()))
json.dump(z, open(AUDIT/"design_size.json", "w"), indent=1); print(z)
json.dump(dict(seed=SEED, folds_sha256=hashlib.sha256((MANIF/"folds_group_aware.csv").read_bytes()).hexdigest(), checksums_sha256=hashlib.sha256((MANIF/"SHA256SUMS.txt").read_bytes()).hexdigest(), python=sys.version, numpy=np.__version__, pandas=pd.__version__), open(MANIF/"split_provenance.json", "w"), indent=1)
