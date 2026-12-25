"""Folds for reuse that also keep the later-found pairs together. The folds of the experiment (folds_group_aware.csv) are not changed.
Groups = the old groups joined by every new same-class candidate with correlation >= 0.90, screened or not (over-grouping is safe)."""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
R0 = Path(__file__).resolve().parents[1]; g = pd.read_csv(R0/"manifests/groups.csv"); N = len(g); y = pd.factorize(g.cls)[0]; A = pd.read_csv(R0/"audit/tierA_shared_ground_pairs.csv")
R = pd.read_csv(R0/"verification/v7_missed_overlap_candidates.csv"); C = R[~R.known & (R.r >= .9)]
X = C[~C.fi.str.startswith("agri") & ~(C.fi.str.startswith("runway") & (C.area < .0142))].sort_values("r", ascending=False).reset_index(drop=True)
real = [0, 2, 3, 4, 5, *range(7, 19), 20, 21, 23, 24, 25, *range(27, 33), 35, 36, 37, 40, 42, 43]      # judged clear by eye (v7_candidates_*.png)
V = X.loc[real, ["i", "j", "dx", "dy", "r", "area", "fi", "fj"]]; V.to_csv(R0/"audit/additional_pairs_later_search.csv", index=False)
first = g.groupby("groupB").idx.transform("min").values; a, b = np.r_[g.idx, C.i], np.r_[first, C.j]; G = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (N, N)), directed=False)[1]
out = g[["idx", "rel", "cls", "sha256"]].assign(group=G); s = pd.Series(G).value_counts(); print("candidates screened", len(X), "of", len(C), "| clear", len(V), "| largest groups", s.head(4).tolist())
for rep in range(3):
    r = np.random.default_rng(20261224+rep); L = [np.where(G == k)[0] for k in range(G.max()+1)]; L = sorted((L[k] for k in r.permutation(len(L))), key=lambda v: -len(v)); cnt, f = np.zeros((5, 21)), np.full(N, -1)
    for ix in L:
        h = np.bincount(y[ix], minlength=21); k = int(np.argmin([((cnt[k]+h)**2-cnt[k]**2)[h > 0].sum()+1e-3*cnt[k].sum()+1e-6*r.random() for k in range(5)])); cnt[k] += h; f[ix] = k
    assert (f >= 0).all() and all((f[P.i] == f[P.j]).all() for P in (A, C)) and pd.Series(f).groupby(g.groupB.values).nunique().max() == 1; out[f"fold_rep{rep}"] = f
    o = pd.read_csv(R0/"manifests/folds_group_aware.csv")[f"fold_rep{rep}"].values; print("rep", rep, "sizes", cnt.sum(1).astype(int), "per class", int(cnt.min()), "-", int(cnt.max()), "| clear new pairs split: old folds", int((o[V.i] != o[V.j]).sum()), "new folds", int((f[V.i] != f[V.j]).sum()))
out.to_csv(R0/"manifests/folds_group_aware_v2.csv", index=False)
