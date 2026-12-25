"""Independent check of foldwise_results.csv from the raw predictions; does not import the study's analysis code."""
import json, numpy as np, pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parents[1]; P = json.loads((R/"manifests/conference_plan.json").read_text()); S = pd.read_csv(R/"results/main/foldwise_results.csv").set_index(["model", "repeat", "fold"]); worst = np.zeros(2)
def margin(z, i): L = z["logits"][i].astype(float); y = z["y"][i]; return L[y]-np.delete(L, y).max()
for m in S.index.unique(0):
    ok, d = {}, {}
    for p in P:
        k = (int(p["id"][1])+1, int(p["id"][3])+1); z = [np.load(R/f"runs/main/{m}_{p['id']}_a{a}.npz") for a in (0, 1)]; z = [{q: x[q] for q in ("logits", "y", "idx")} for x in z]; pos = {int(i): j for j, i in enumerate(z[0]["idx"])}; ex = {u["target"]: u["exposed_arm"] for u in p["units"]}
        for a in (0, 1): ok.setdefault(k, []).extend(z[a]["logits"][j].argmax() == z[a]["y"][j] for i, j in pos.items() if ex.get(i) != a)
        for t, e in ex.items(): d.setdefault(k, []).append(margin(z[e], pos[t])-margin(z[1-e], pos[t]))
    for k in ok: worst = np.maximum(worst, [abs(100*np.mean(ok[k])-S.loc[(m, *k), "accuracy"]), abs(np.mean(d[k])-S.loc[(m, *k), "d_margin"])])
print("largest difference over", len(S), "fold results: accuracy", worst[0], "margin", worst[1])
