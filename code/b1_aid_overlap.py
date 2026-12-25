"""AID overlap count (no training). All within-class pairs, half resolution (300 px), same rule as UCMerced tier A:
translation only, high-pass NCC >= 0.90, shared area >= 1 %. Rescaled or rotated repeats are NOT detected, so counts are lower bounds."""
import os, time, hashlib, numpy as np, pandas as pd, torch, cv2
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from config import *
from a2_overlap import ncc_shift
AID = Path(os.environ.get("AID_DATA", ROOT/"data/AID"))
def rd(p):
    raw = p.read_bytes(); g = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE); g = cv2.resize(g, (300, 300), interpolation=cv2.INTER_AREA).astype(np.float32)
    return hashlib.sha256(raw).hexdigest(), (g-cv2.GaussianBlur(g, (0, 0), 4)).astype(np.float16)
if __name__ == "__main__":
    t = time.time(); fs = sorted(p for d in AID.iterdir() if d.is_dir() and d.name != "AID10" for p in d.glob("*.jpg")); cls = np.array([p.parent.name for p in fs])
    assert len(fs) == 10000 and len(set(cls)) == 30
    C = AUDIT/"aid_cache"; C.mkdir(exist_ok=True); S, H = [], []          # one cache file per class: an interrupted load resumes
    for c in np.unique(cls):
        q = C/f"{c}.npz"
        if not q.exists():
            with ThreadPoolExecutor(16) as ex: s, h = zip(*ex.map(rd, [p for p in fs if p.parent.name == c]))
            np.savez(C/"tmp.npz", s=np.array(s), h=np.stack(h)); os.replace(C/"tmp.npz", q); print(c, round(time.time()-t), "s", flush=True)
        z = np.load(q); S += list(z["s"]); H.append(z["h"])
    H = np.concatenate(H); assert len(H) == 10000; print("loaded", round(time.time()-t), "s; identical files", 10000-len(set(S)), flush=True); F, out = 512, []
    for c in np.unique(cls):
        ix = np.where(cls == c)[0]; I = []
        for k in range(0, len(ix), 64):
            f = torch.fft.rfft2(torch.from_numpy(H[ix[k:k+64]].astype(np.float32)).cuda(), s=(F, F)); I.append(f/(f.abs()+1e-3*f.abs().mean((1, 2), keepdim=True)))
        I = torch.cat(I); a, b = np.triu_indices(len(ix), 1); V, X = [], []
        for k in range(0, len(a), 128):
            v, x = torch.fft.irfft2(I[a[k:k+128]].conj()*I[b[k:k+128]], s=(F, F)).flatten(1).max(1); V.append(v); X.append(x)
        v, x = torch.cat(V).cpu().numpy(), torch.cat(X).cpu().numpy()
        for q in np.argsort(-v)[:4000]:                                  # generous list per class; NCC decides
            dy, dx = x[q]//F, x[q] % F; i, j = ix[a[q]], ix[b[q]]; h0, h1 = H[i].astype(np.float32), H[j].astype(np.float32); best = (0, 0, 0, 0)
            for DX in {dx, dx-F}:                                         # 512 < 600, so a shift may wrap: test every admissible alias
                for DY in {dy, dy-F}:
                    if abs(DX) < 290 and abs(DY) < 290: nc, ov = ncc_shift(h0, h1, int(DX), int(DY)); best = max(best, (nc if ov >= .01 else 0, ov, DX, DY))
            if best[0] > .5: out.append((c, fs[i].name, fs[j].name, i, j, 2*best[2], 2*best[3], v[q], best[0], best[1]))
    r = pd.DataFrame(out, columns="cls file_i file_j i j dx dy peak ncc overlap".split()); r.to_csv(AUDIT/"aid_pairs.csv", index=False)
    A = r[r.ncc >= .9]; n = len(set(A.i) | set(A.j)); print("time", round(time.time()-t), "s | pairs", len(A), "| images", n, f"({n/100:.1f}%)", "| full-frame (>95% shared)", (A.overlap > .95).sum(), "| median shared", A.overlap.median())
    print(r.groupby(pd.cut(r.ncc, [.5, .6, .7, .8, .9, .95, 1.01])).overlap.agg(["size", "median"])); print(A.groupby("cls").size().sort_values(ascending=False).to_dict())
