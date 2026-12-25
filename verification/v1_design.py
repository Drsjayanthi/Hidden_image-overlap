"""Verification 1: data integrity and leakage control, checked from the images and the run plan, without the study's own analysis code."""
import json, hashlib, numpy as np, pandas as pd
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
R = Path(__file__).resolve().parents[1]; DATA = Path(__import__("os").environ.get("UCM_DATA", R/"data/UCMerced_LandUse/Images"))
fs = sorted(DATA.rglob("*.tif"), key=lambda p: (p.parent.name, p.name)); lab = np.array([p.parent.name for p in fs])
def load(p): a = np.asarray(Image.open(p).convert("RGB"))[:256, :256]; return np.pad(a, ((0, 256-a.shape[0]), (0, 256-a.shape[1]), (0, 0)), mode="edge")
with ThreadPoolExecutor(8) as ex: H = list(ex.map(lambda p: hashlib.sha256(p.read_bytes()).hexdigest(), fs)); X = np.stack(list(ex.map(load, fs)))
rec = {l.split(maxsplit=1)[0] for l in (R/"manifests/SHA256SUMS.txt").read_text().splitlines() if l.strip()}; print("images", len(fs), "classes", len(set(lab)), "| every image matches the recorded hash:", all(h in rec for h in H))
A = pd.read_csv(R/"audit/tierA_shared_ground_pairs.csv"); G = X.mean(3).astype(float)
def corr(q):
    x0, x1, y0, y1 = max(0, q.dx), min(256, 256+q.dx), max(0, q.dy), min(256, 256+q.dy); b, a = G[q.j][y0:y1, x0:x1], G[q.i][y0-q.dy:y1-q.dy, x0-q.dx:x1-q.dx]; return np.corrcoef(a.ravel(), b.ravel())[0, 1], np.abs(a-b).mean(), a.size/65536
C = np.array([corr(q) for q in A.itertuples()]); print("160 pairs, plain pixel correlation: min %.3f median %.4f | below 0.9: %d | stored overlap correct: %s" % (C[:, 0].min(), np.median(C[:, 0]), (C[:, 0] < .9).sum(), np.allclose(C[:, 2], A.overlap)))
adj = {}
for q in A.itertuples(): adj.setdefault(q.i, set()).add(q.j); adj.setdefault(q.j, set()).add(q.i)
P = json.loads((R/"manifests/conference_plan.json").read_text()); bad = {k: 0 for k in ("target overlaps wrong image", "exposed without donor", "control sees overlap", "val overlaps train", "sham has overlap", "label mismatch", "box wrong", "size differs", "target in training", "filler overlaps anything")}
npair = 0
for p in P:
    arms = [set(p["train"]) | {u["donor"] if u["exposed_arm"] == a else u["filler"] for u in p["units"]} for a in (0, 1)]; bad["size differs"] += len(arms[0]) != len(arms[1]); bad["val overlaps train"] += sum(bool(adj.get(v, set()) & (arms[0] | arms[1])) for v in p["val"])
    for u in p["units"]:
        npair += 1; t, d, e = u["target"], u["donor"], u["exposed_arm"]; bad["target in training"] += t in arms[0] | arms[1]; bad["exposed without donor"] += not (adj[t] & arms[e] == {d}); bad["control sees overlap"] += bool(adj[t] & arms[1-e]); bad["label mismatch"] += not lab[t] == lab[d] == lab[u["filler"]]; bad["filler overlaps anything"] += u["filler"] in adj
        x0, y0, x1, y1 = u["box"]; q = A[((A.i == t) & (A.j == d)) | ((A.i == d) & (A.j == t))].iloc[0]; s = 1 if q.i == t else -1; dx, dy = s*q.dx, s*q.dy; T, Dn = G[t][y0:y1, x0:x1], G[d][y0+dy:y1+dy, x0+dx:x1+dx]; bad["box wrong"] += T.shape != Dn.shape or np.corrcoef(T.ravel(), Dn.ravel())[0, 1] < .85
    bad["sham has overlap"] += sum(s["target"] in adj for s in p["sham"])
print("tested units", npair, "| violations:", bad)
