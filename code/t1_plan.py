"""Conference experiment, step 1: the complete run plan, fixed before any training.
Per (repeat, fold, swap): each same-label overlap cluster gives one target and one donor; the donor's training slot is taken either by
the donor (exposed) or by an unrelated same-class filler (control). Which arm exposes a cluster is randomised within class."""
import json, numpy as np, pandas as pd
from config import *
RUNS = ROOT/"runs"; RUNS.mkdir(exist_ok=True); PLAN = MANIF/"conference_plan.json"
EXCLUDE = ("runway",)   # every unpaired runway image falls in a target's look-alike group, so no independent filler exists
def region(q, flip):
    """shared rectangle in the target's 256 px frame; q maps x_j = x_i + d"""
    x0, x1, y0, y1 = max(0, q.dx), min(256, 256+q.dx), max(0, q.dy), min(256, 256+q.dy)
    return [int(v) for v in ((x0, y0, x1, y1) if flip else (x0-q.dx, y0-q.dy, x1-q.dx, y1-q.dy))]
def build():
    F = pd.read_csv(MANIF/"folds_group_aware.csv"); g = pd.read_csv(MANIF/"groups.csv"); A = pd.read_csv(AUDIT/"tierA_shared_ground_pairs.csv")
    A = A[~A.cross_class & ~A.cls_i.isin(EXCLUDE)].assign(cluster=lambda d: g.clusterA.values[d.i]).sort_values("overlap", ascending=False).drop_duplicates("cluster")
    y = pd.factorize(F.cls)[0]; size = F.groupby("groupB").idx.transform("size").values; lone = (size == 1) & ~g.has_twin.values; P = []
    for rep in range(3):
        f = F[f"fold_rep{rep}"].values
        for k in range(5):
            for swap in (0, 1):
                r = np.random.default_rng([SEED, rep, k, swap]); held = np.where(f == k)[0]; val = np.where(f == (k+1) % 5)[0]; train = np.where((f != k) & (f != (k+1) % 5))[0]
                pool = {c: list(r.permutation([i for i in held if lone[i] and y[i] == c])) for c in range(21)}; units = []
                S = A[f[A.i.values] == k]; S = S.iloc[r.permutation(len(S))].sort_values("cls_i", kind="stable"); start = r.integers(2, size=21); seen = {}
                for q in S.itertuples():
                    t, d = (q.j, q.i) if swap else (q.i, q.j); c = int(y[t]); n = seen.get(c, 0); seen[c] = n+1; box = region(q, bool(swap)); w, h = box[2]-box[0], box[3]-box[1]
                    units.append(dict(cluster=int(q.cluster), target=int(t), donor=int(d), filler=int(pool[c].pop()), exposed_arm=int((n+start[c]) % 2), box=box, overlap=float(q.overlap), maskable=bool(min(w, h) <= 128)))
                sham = [dict(target=int(i), exposed_arm=int(a)) for i, a in zip(*(lambda s: (s, r.permutation(np.arange(len(s)) % 2)))(np.array(sorted(sum(pool.values(), [])))))]
                P.append(dict(id=f"r{rep}f{k}s{swap}", rep=rep, fold=k, swap=swap, train=train.tolist(), val=val.tolist(), units=units, sham=sham))
    G = F.groupB.values                                                  # ---- leakage assertions ----
    for p in P:
        T, U = set(p["train"]), p["units"]; tg = {u["target"] for u in U}; ex = [u["donor"] for u in U]+[u["filler"] for u in U]; sh = {s["target"] for s in p["sham"]}
        assert not set(G[p["train"]]) & (set(G[list(tg)]) | set(G[p["val"]]) | set(G[list(sh)])), "group crosses partition"
        assert len(set(ex)) == len(ex) and not (tg | sh) & set(ex) and not (T | set(p["val"])) & (tg | sh | set(ex)), "role clash"
        assert not {G[u["filler"]] for u in U} & {G[u["target"]] for u in U} and not sh & tg
        assert all(y[u["target"]] == y[u["donor"]] == y[u["filler"]] for u in U)
        assert not (set(G[ex]) & set(G[list(sh)])), "sham image related to an added image"
    PLAN.write_text(json.dumps(P)); return P
def slots(p, arm): return [u["donor"] if u["exposed_arm"] == arm else u["filler"] for u in p["units"]]
if __name__ == "__main__":
    P = build(); U = [u for p in P for u in p["units"]]; c = {}
    for u in U: c[u["cluster"]] = c.get(u["cluster"], 0)+1
    print("configs", len(P), "| runs per model", 2*len(P), "| clusters", len(c), "| scored per cluster", set(c.values()), "| maskable clusters", len({u["cluster"] for u in U if u["maskable"]}))
    print("targets per config", min(len(p["units"]) for p in P), "-", max(len(p["units"]) for p in P), "| sham", min(len(p["sham"]) for p in P), "-", max(len(p["sham"]) for p in P), "| train", {len(p["train"])+len(p["units"]) for p in P})
