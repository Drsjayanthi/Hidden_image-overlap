"""Descriptive error analysis of the held-out predictions (added after the main analysis; no test, no tuning). One row per image and network:
number of scorings, number wrong, mean margin and most frequent wrong class. An image counts as misclassified by a network when most of its scorings are wrong."""
import json, numpy as np, pandas as pd
from config import *
fs = files(); names = np.array([p.parent.name for p in fs]); cls = np.unique(names); y = np.searchsorted(cls, names); P = json.loads((MANIF/"conference_plan.json").read_text()); NETS = ("resnet50", "vit_b16", "mobilenetv3", "swin_t")
def rows(sel="all"):
    R = []
    for m in NETS:
        for p in P:
            ex = {u["target"]: u["exposed_arm"] for u in p["units"]}
            for a in (0, 1):
                with np.load(ROOT/f"runs/main/{m}_{p['id']}_a{a}.npz") as z: i, l, t = z["idx"], z["logits"], z["y"].astype(int)
                assert (t == y[i]).all(); k = np.arange(len(i)); o = l.copy(); o[k, t] = -np.inf; g = l[k, t]-o.max(1); e = np.exp(l-l.max(1, keepdims=True)); e /= e.sum(1, keepdims=True); pr = l.argmax(1)
                R += [(m, p["id"], a, int(q), int(t[n]), int(pr[n]), float(g[n]), float(e[n, pr[n]]), ("exposed" if ex[int(q)] == a else "control") if int(q) in ex else "sham") for n, q in enumerate(i)]
    return pd.DataFrame(R, columns=["model", "config", "arm", "idx", "y", "pred", "margin", "conf", "role"])
if __name__ == "__main__":
    R = rows(); R["wrong"] = R.y != R.pred; C = R[R.role != "exposed"]                       # exposed scorings are left out so that leakage cannot flatter a prediction
    T = C.groupby(["model", "idx"]).agg(n=("wrong", "size"), wrong=("wrong", "sum"), margin=("margin", "mean"), conf=("conf", "mean"), y=("y", "first")).reset_index(); W = C[C.wrong].groupby(["model", "idx"]).pred.agg(lambda v: np.bincount(v).argmax()).rename("pred").reset_index(); T = T.merge(W, how="left"); T["pred"] = [cls[int(v)] if v == v else "" for v in T.pred]   # most frequent wrong class
    T["mis"] = T.wrong/T.n > .5; T["label"] = cls[T.y]; T["file"] = [fs[i].name for i in T.idx]; T.to_csv(ROOT/"results/main/image_predictions.csv", index=False)
    print("images", T.idx.nunique(), T.groupby("model").agg(images=("idx", "size"), mis=("mis", "sum")).to_string()); print(C.groupby("model").wrong.agg(["size", "mean"]))
    H = T.groupby("idx").mis.sum(); print("misclassified by k networks", H.value_counts().sort_index().to_dict())
    print(T[T.mis].groupby(["label", "pred"]).agg(img=("idx", "nunique"), nets=("model", "size")).sort_values("nets", ascending=False).head(14).to_string())
    W = T[T.idx.isin(H[H == 4].index)].groupby("idx").agg(label=("label", "first"), pred=("pred", lambda v: "/".join(v)), wrong=("wrong", "sum"), n=("n", "sum"), m=("margin", "mean"), conf=("conf", "mean"), file=("file", "first")).sort_values("m"); print(len(W)); print(W.to_string())
    C.assign(ok=~C.wrong).groupby(["y", "model"]).ok.mean().unstack().mul(100).rename(index=lambda v: cls[v]).to_csv(ROOT/"results/main/class_accuracy.csv"); A = C.assign(ok=~C.wrong).groupby(["y", "model"]).ok.mean().unstack().mul(100).round(1); A.index = cls[A.index]; print(A.to_string())
    U = R[R.role != "sham"].pivot_table(index=["model", "config", "idx"], columns="role", values="wrong", aggfunc="first").astype(bool); F = U.assign(fixed=U.control & ~U.exposed, broken=~U.control & U.exposed).groupby("model")[["fixed", "broken"]].sum().assign(n=U.groupby("model").size()); F.to_csv(ROOT/"results/main/prediction_flips.csv"); print(F)
