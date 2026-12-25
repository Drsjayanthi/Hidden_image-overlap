"""Fold-wise results (descriptive): 3 repeats x 5 folds, four networks. Accuracy: held-out predictions without added overlap, pooled over the fold's four runs
(two role swaps x two arms). Margin change: exposed minus control, averaged over the fold's overlap clusters and both role swaps."""
import pandas as pd
from e1_errors import rows, NETS
from config import *
R = rows(); R["ok"] = 100.*(R.y == R.pred); R["repeat"] = R.config.str[1].astype(int)+1; R["fold"] = R.config.str[3].astype(int)+1; k = ["model", "repeat", "fold"]
C = R[R.role != "exposed"]; acc = C.groupby(k).ok.mean(); runs = C.groupby(k+["config", "arm"]).ok.mean().groupby(k).agg(["min", "max"]); t = R[R.role != "sham"].pivot_table(index=k+["config", "idx"], columns="role", values="margin"); d = (t.exposed-t.control)
F = pd.DataFrame(dict(accuracy=acc, run_min=runs["min"], run_max=runs["max"], images=C.groupby(k).idx.nunique(), clusters=d.groupby(k).size()//2, d_margin=d.groupby(k).mean())).reset_index()
q = pd.read_csv(ROOT/"results/main/rq2_confidence.csv").set_index(["model", "group", "outcome"])["mean"]
for m in NETS:                                                      # the cluster-weighted fold values must return the published overall effect
    s = F[F.model == m]; assert len(s) == 15 and s.clusters.sum() == 285 and abs((s.d_margin*s.clusters).sum()/285-q[(m, "overlap", "d_margin")]) < 1e-5
F.to_csv(ROOT/"results/main/foldwise_results.csv", index=False)
W = F.pivot(index=["repeat", "fold"], columns="model", values=["accuracy", "d_margin"]).round(2); print(W.to_string()); print(F.groupby("model")[["accuracy", "d_margin"]].agg(["mean", "std", "min", "max"]).round(2).to_string()); print("positive folds", F.assign(p=F.d_margin > 0).groupby("model").p.sum().to_dict(), "images", F.images.min(), F.images.max(), "clusters", F.clusters.min(), F.clusters.max()); print(F.groupby(["model", "repeat"]).accuracy.mean().unstack().round(2))
