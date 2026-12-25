"""Audit 6: fuse the three searches into (A) confirmed shared-ground pairs and (B) leakage groups for splitting.
Tier A  translation-only geometry and high-pass NCC >= 0.90 on >= 1% shared area  -> used as 'exposure' in the study
Tier B  any weaker evidence -> never analysed as overlap, only kept in one partition (over-grouping is safe, under-grouping is not)
Pairs listed in code/visual_rejects.csv (columns i,j,reason) were rejected on visual inspection and demoted to tier B."""
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from config import *
d = pd.read_csv(AUDIT/"image_audit.csv"); N = len(d); C = d.cls.values
s = pd.read_csv(AUDIT/"sift_pairs.csv"); s = s[s.translation].assign(src="sift")
w = pd.read_csv(AUDIT/"xcorr_pairs.csv"); w = w[w.kind == "within"].assign(src="xcorr"); x = pd.read_csv(AUDIT/"xcorr_cross_pairs.csv").assign(src="xcorr")
K = ["i", "j", "dx", "dy", "ncc", "overlap", "src"]; P = pd.concat([q[K] for q in (s, w, x)]).sort_values("ncc", ascending=False)
det = P[P.ncc >= .9].groupby(["i", "j"]).src.agg(lambda v: "+".join(sorted(set(v)))); P = P.drop_duplicates(["i", "j"])
P["detectors"] = [det.get((a, b), "") for a, b in zip(P.i, P.j)]
A = P[(P.ncc >= .90) & (P.overlap >= .01)].copy(); f = Path(__file__).with_name("visual_rejects.csv")
if f.exists():
    R = set(map(tuple, pd.read_csv(f)[["i", "j"]].values)); A = A[[p not in R for p in zip(A.i, A.j)]]
A["file_i"], A["file_j"], A["cls_i"], A["cls_j"] = d.rel.values[A.i], d.rel.values[A.j], C[A.i], C[A.j]; A["cross_class"] = A.cls_i != A.cls_j
A.drop(columns="src").to_csv(AUDIT/"tierA_shared_ground_pairs.csv", index=False)
def comp(p):
    return connected_components(coo_matrix((np.ones(len(p)), (p.i, p.j)), (N, N)), directed=False)[1]
sift_i = set(zip(s[s.inliers >= 8].i, s[s.inliers >= 8].j)) ; B = P[(P.ncc >= .5) | np.array([q in sift_i for q in zip(P.i, P.j)])]
d["clusterA"], d["groupB"] = comp(A), comp(pd.concat([A[["i", "j"]], B[["i", "j"]]])); d["has_twin"] = d.idx.isin(set(A.i) | set(A.j))
d[["idx", "rel", "cls", "num", "sha256", "clusterA", "groupB", "has_twin"]].to_csv(MANIF/"groups.csv", index=False)
if __name__ == "__main__":
    v = d.clusterA.value_counts(); g = d.groupB.value_counts()
    print("tier A pairs", len(A), "cross-class", A.cross_class.sum(), "| images", d.has_twin.sum(), f"({d.has_twin.mean():.1%})", "| clusters>1:", (v > 1).sum(), "sizes", v[v > 1].value_counts().to_dict())
    print("overlap quantiles", A.overlap.quantile([0, .25, .5, .75, 1]).round(3).to_dict(), "| detectors", A.detectors.value_counts().to_dict())
    print("groupB >1:", (g > 1).sum(), "largest", [(int(n), d[d.groupB == k].cls.value_counts().to_dict()) for k, n in g.head(6).items()])
    print(d.groupby("cls").has_twin.sum().to_dict())
