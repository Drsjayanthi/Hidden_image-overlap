"""Audit 8 (exploratory): class diversity / similarity, label screening, and how much class is predictable from low-level statistics.
Uses DINOv2 only here; DINOv2 is therefore EXCLUDED from the confirmatory model set."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from config import *
d = pd.read_csv(AUDIT/"image_audit.csv"); g = pd.read_csv(MANIF/"folds_group_aware.csv"); y, names = pd.factorize(d.cls); Z = np.load(AUDIT/"dinov2_vitb14.npy"); Z /= np.linalg.norm(Z, axis=1, keepdims=True)
S = Z@Z.T; gb = g.groupB.values; S[gb[:, None] == gb[None]] = -2                        # neighbours never come from the same leakage group
nn = np.argsort(-S, 1)[:, :10]; vote = np.stack([(y[nn] == c).mean(1) for c in range(21)], 1); pred = vote.argmax(1); own = vote[np.arange(len(y)), y]
scr = d[["rel", "cls"]].assign(knn_class=names[pred], own_share=own, knn_share=vote.max(1)); scr = scr[(pred != y)].sort_values(["own_share", "knn_share"], ascending=[True, False]); scr.to_csv(AUDIT/"label_screen_candidates.csv", index=False)
print("kNN(10, group-excluded) agreement", (pred == y).mean().round(4), "| disagreements", len(scr), "| own share <=0.1:", (scr.own_share <= .1).sum())
print(pd.Series([" -> ".join(t) for t in zip(scr.cls, scr.knn_class)]).value_counts().head(8)); print(scr.head(14).to_string())
M = np.stack([Z[y == c].mean(0) for c in range(21)]); M /= np.linalg.norm(M, axis=1, keepdims=True); C = M@M.T
div = pd.DataFrame(dict(cls=names, diversity=[1-(Z[y == c]@Z[y == c].T)[np.triu_indices(100, 1)].mean() for c in range(21)], nearest=[names[np.argsort(-C[c])[1]] for c in range(21)], sim=[np.sort(C[c])[-2] for c in range(21)]))
div.to_csv(AUDIT/"class_diversity_similarity.csv", index=False); print(div.sort_values("sim", ascending=False).round(3).to_string())
sets = {"colour means/std (6)": [f"{a}{b}" for a in ("mean", "std") for b in "RGB"], "sharpness/noise (5)": ["lap_var", "noise", "blockiness", "hf_ratio", "entropy"]}
f = g.fold_rep0.values; R = []
for k, c in sets.items():
    X = np.log1p(d[c].clip(lower=0).values); p = np.empty(len(y), int)
    for q in range(5): p[f == q] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=10)).fit(X[f != q], y[f != q]).predict(X[f == q])
    R.append((k, (p == y).mean()))
R = pd.DataFrame(R, columns=["features", "group_cv_accuracy"]); R["chance"] = 1/21; R.to_csv(AUDIT/"lowlevel_probe.csv", index=False); print(R)
