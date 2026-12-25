"""Audit 9: measurement reliability. Plant overlaps of known size (two 128 px crops of one image) and measure how often the
cross-correlation detector recovers them with the tier-A rule. A lower bound for the fused detector, which also uses SIFT."""
import numpy as np, pandas as pd, torch
from concurrent.futures import ThreadPoolExecutor
from config import *
from a2_overlap import hp, ncc_shift
if __name__ == "__main__":
    fs = files(); rng = np.random.default_rng(SEED); c, S = 128, 256; cls = np.array([p.parent.name for p in fs])
    with ThreadPoolExecutor(8) as ex: H = np.stack(list(ex.map(hp, fs)))
    R = []
    for t in (.03, .05, .07, .11, .16, .30):          # small crops hold a quarter of the pixels of a full image: a hard test
        d = int(round(c*(1-np.sqrt(t)))); sx, sy = rng.choice([0, 1], (2, len(fs))); A, B, T = [], [], []
        for h, a, b in zip(H, sx, sy):
            xa, xb, ya, yb = (0, d) if a else (d, 0), None, (0, d) if b else (d, 0), None
            A.append(h[ya[0]:ya[0]+c, xa[0]:xa[0]+c]); B.append(h[ya[1]:ya[1]+c, xa[1]:xa[1]+c]); T.append((xa[0]-xa[1], ya[0]-ya[1]))
        A, B = np.stack(A), np.stack(B); ok = []
        for k in range(0, len(A), 256):
            a, b = (torch.fft.rfft2(torch.from_numpy(z[k:k+256]).cuda(), s=(S, S)) for z in (A, B)); r = a.conj()*b; r = r/(r.abs()+1e-3*r.abs().mean((1, 2), keepdim=True))
            ix = torch.fft.irfft2(r, s=(S, S)).flatten(1).argmax(1).cpu().numpy()
            for q, i in enumerate(ix, k):
                y, x = i//S, i % S; x, y = x-S if x > S//2 else x, y-S if y > S//2 else y
                ok.append(ncc_shift(A[q], B[q], int(x), int(y))[0] >= .9 and abs(x-T[q][0]) <= 1 and abs(y-T[q][1]) <= 1)
        ok = np.array(ok); w = pd.Series(ok).groupby(cls).mean(); R.append(dict(overlap=((c-d)/c)**2, recall=ok.mean(), worst_class=w.idxmin(), worst_recall=w.min()))
    R = pd.DataFrame(R); R.to_csv(AUDIT/"detector_recall.csv", index=False); print(R.round(3).to_string())
