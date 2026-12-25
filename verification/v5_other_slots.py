"""Sensitivity: paired networks differ in every added slot (15-21), not only in the slot of one test image. Tests with another slot image in the same
look-alike group as the target are dropped here, and the main effect is recomputed."""
import json, numpy as np, pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parents[1]; P = json.loads((R/"manifests/conference_plan.json").read_text()); G = pd.read_csv(R/"manifests/groups.csv").groupB.values; rng = np.random.default_rng(7); O = []
def mg(z): L = z["logits"].astype(float); k = np.arange(len(L)); y = z["y"].astype(int); s = L[k, y].copy(); L[k, y] = -np.inf; return s-L.max(1)
def flip(d, n=100000): return ((np.abs(rng.choice([-1., 1.], (n, len(d)))@d)/len(d) >= abs(d.mean())-1e-12).sum()+1)/(n+1)
for m in ("resnet50", "vit_b16", "mobilenetv3", "swin_t"):
    r = []
    for p in P:
        M = [mg(dict(np.load(R/f"runs/main/{m}_{p['id']}_a{a}.npz"))) for a in (0, 1)]; S = [u[k] for u in p["units"] for k in ("donor", "filler")]
        for i, u in enumerate(p["units"]): e = u["exposed_arm"]; r.append((u["cluster"], M[e][i]-M[1-e][i], any(G[s] == G[u["target"]] for s in S if s not in (u["donor"], u["filler"]))))
    D = pd.DataFrame(r, columns=["c", "d", "weak"])
    for n, q in (("all", D), ("weak tests dropped", D[~D.weak]), ("weak clusters dropped", D[~D.c.isin(D.c[D.weak])])): d = q.groupby("c").d.mean().values; O.append(dict(model=m, data=n, tests=len(q), clusters=len(d), mean=d.mean(), p=flip(d)))
print(pd.DataFrame(O).round(4).to_string(index=False))
