"""Audit 3: texture-independent overlap search. FFT phase correlation for EVERY within-class pair, plus an equal-sized
random cross-class sample as an empirical null for the confirmation threshold."""
import time, numpy as np, pandas as pd, torch
from concurrent.futures import ThreadPoolExecutor
from config import *
from a2_overlap import hp, ncc_shift
if __name__ == "__main__":
    t = time.time(); fs = files(); N = len(fs); cls = np.array([p.parent.name for p in fs]); rng = np.random.default_rng(SEED)
    with ThreadPoolExecutor(8) as ex: H = np.stack(list(ex.map(hp, fs)))
    T = torch.from_numpy(H).cuda(); T = T/(T.std((1, 2), keepdim=True)+1e-6)
    S = 512; I = torch.cat([torch.fft.rfft2(T[k:k+100], s=(S, S)).to(torch.complex64) for k in range(0, N, 100)])
    P = np.array([(a, b) for c in np.unique(cls) for q in [np.where(cls == c)[0]] for u, a in enumerate(q) for b in q[u+1:]])
    Q = rng.integers(0, N, (len(P)*2, 2)); Q = np.sort(Q[cls[Q[:, 0]] != cls[Q[:, 1]]], 1)[:len(P)]
    out = []
    for kind, Z in (("within", P), ("null_cross", Q)):
        for k in range(0, len(Z), 96):
            z = Z[k:k+96]; R = I[z[:, 0]].conj()*I[z[:, 1]]; c = torch.fft.irfft2(R/(R.abs()+1e-3*R.abs().mean((1, 2), keepdim=True)), s=(S, S))
            v, ix = c.flatten(1).max(1); ix, v = ix.cpu().numpy(), v.cpu().numpy(); dy, dx = ix//S, ix % S
            out += [(kind, a, b, x-S if x > S//2 else x, y-S if y > S//2 else y, p) for (a, b), x, y, p in zip(z, dx, dy, v)]
    r = pd.DataFrame(out, columns="kind i j dx dy peak".split())
    e = [ncc_shift(H[a], H[b], int(x), int(y)) for a, b, x, y in zip(r.i, r.j, r.dx, r.dy)]
    r["ncc"], r["overlap"] = zip(*e); r["cls"] = cls[r.i]; r["file_i"] = [fs[k].name for k in r.i]; r["file_j"] = [fs[k].name for k in r.j]
    r[r.ncc > .2].to_csv(AUDIT/"xcorr_pairs.csv", index=False); print("time", round(time.time()-t), "s")
    for th in (.3, .4, .5, .6, .7, .8, .9): print(th, {k: int(((g.ncc > th) & (g.overlap > .02)).sum()) for k, g in r.groupby("kind")})
    c = r[(r.kind == "within") & (r.ncc > .6) & (r.overlap > .02)]; print(c.groupby("cls").size())
