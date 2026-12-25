"""Audit 5: texture-independent overlap search over ALL cross-class pairs (half-resolution FFT, verified at full resolution)."""
import time, numpy as np, pandas as pd, torch, cv2
from concurrent.futures import ThreadPoolExecutor
from config import *
from a2_overlap import hp, ncc_shift
if __name__ == "__main__":
    t = time.time(); fs = files(); N = len(fs); cls = np.array([p.parent.name for p in fs])
    with ThreadPoolExecutor(8) as ex: H = np.stack(list(ex.map(hp, fs)))
    L = np.stack([cv2.resize(h, (128, 128), interpolation=cv2.INTER_AREA) for h in H]); S = 256
    I = torch.fft.rfft2(torch.from_numpy(L).cuda(), s=(S, S)); I = I/(I.abs()+1e-3*I.abs().mean((1, 2), keepdim=True))
    a, b = np.triu_indices(N, 1); k = cls[a] != cls[b]; a, b = a[k], b[k]; ta, tb = torch.from_numpy(a).cuda(), torch.from_numpy(b).cuda()
    V, X = [], []
    for s in range(0, len(a), 512):
        v, x = torch.fft.irfft2(I[ta[s:s+512]].conj()*I[tb[s:s+512]], s=(S, S)).flatten(1).max(1); V.append(v); X.append(x)
    v, x = torch.cat(V).cpu().numpy(), torch.cat(X).cpu().numpy(); print("pairs", len(a), "fft", round(time.time()-t), "s")
    top = np.argsort(-v)[:20000]; rows = []                      # generous candidate list; confirmation is by full-res NCC
    for q in top:
        dy, dx = x[q]//S, x[q] % S; dx, dy = 2*(dx-S if dx > S//2 else dx), 2*(dy-S if dy > S//2 else dy)
        nc, ov, u, w = max((*ncc_shift(H[a[q]], H[b[q]], int(dx+u), int(dy+w)), dx+u, dy+w) for u in (-2,-1,0,1,2) for w in (-2,-1,0,1,2))
        rows.append((a[q], b[q], u, w, v[q], nc, ov))
    r = pd.DataFrame(rows, columns="i j dx dy peak ncc overlap".split()); r["rank"] = range(len(r))
    r["file_i"], r["file_j"] = [fs[k].name for k in r.i], [fs[k].name for k in r.j]
    c = r[r.ncc > .6]; c.to_csv(AUDIT/"xcorr_cross_pairs.csv", index=False); print("time", round(time.time()-t), "s"); print(c.to_string())
