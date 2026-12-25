"""Learning-rate choice from training + validation images of one configuration only. No held-out image is scored here.
Rule fixed in advance: highest validation accuracy; ties go to the lower final training loss. Finished rows are skipped."""
import json, sys, time, numpy as np, pandas as pd, torch
import t2_train as t
from config import *
GRID = {"resnet50": (1e-4, 3e-4, 1e-3, 3e-3), "vit_b16": (1e-5, 3e-5, 1e-4, 3e-4), "mobilenetv3": (1e-4, 3e-4, 1e-3, 3e-3), "swin_t": (1e-5, 3e-5, 1e-4, 3e-4)}; F = AUDIT/"recipe_selection.csv"
if __name__ == "__main__":
    P = json.loads(t.PLAN.read_text())[0]; X, y = t.data(); R = pd.read_csv(F).to_dict("records") if F.exists() else []; val = torch.tensor(P["val"], device="cuda")
    for n, g in GRID.items():
        for lr in g:
            if any(r["model"] == n and np.isclose(r["lr"], lr) for r in R): continue
            s = time.time(); m, L, _, _ = t.fit(n, torch.tensor(P["train"], device="cuda"), X, y, dict(t.CFG, lr={n: lr}), SEED)
            R.append(dict(model=n, lr=lr, val_acc=(t.predict(m, X, val).argmax(1) == y[val]).float().mean().item(), final_loss=L[-20:].mean(), seconds=round(time.time()-s))); pd.DataFrame(R).to_csv(F, index=False); print(R[-1], flush=True); del m; torch.cuda.empty_cache()
