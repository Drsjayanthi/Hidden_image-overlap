"""Audit 2: do two images show the same ground?  All pairs, all classes.
RootSIFT matching (GPU) proposes pairs; RANSAC similarity fits geometry; high-pass NCC on the shared pixels confirms.
Same-GSD crops of one source mosaic must be related by a pure translation (scale 1, rotation 0)."""
import time, numpy as np, pandas as pd, cv2, torch
from concurrent.futures import ThreadPoolExecutor
from config import *
K, MIN_M = 400, 8
def feat(p):
    g = cv2.cvtColor(load(p), cv2.COLOR_RGB2GRAY)
    k, d = cv2.SIFT_create(nfeatures=K, contrastThreshold=0.01).detectAndCompute(g, None)
    X, D = np.zeros((K, 2), np.float32), np.zeros((K, 128), np.float32); n = min(len(k), K)
    if n:
        d = d[:n]; X[:n] = [q.pt for q in k[:n]]; D[:n] = np.sqrt(d/(d.sum(1, keepdims=True)+1e-7))
    return X, D, n
def hp(p):
    g = cv2.cvtColor(load(p), cv2.COLOR_RGB2GRAY).astype(np.float32); return g-cv2.GaussianBlur(g, (0, 0), 5)
def ncc_shift(a, b, dx, dy):
    """NCC of a and b where b(x,y)=a(x-dx,y-dy); returns ncc, overlap fraction"""
    H, W = a.shape; x0, x1, y0, y1 = max(0, dx), min(W, W+dx), max(0, dy), min(H, H+dy)
    if x1-x0 < 16 or y1-y0 < 16: return 0., 0.
    B, A = b[y0:y1, x0:x1], a[y0-dy:y1-dy, x0-dx:x1-dx]; A, B = A-A.mean(), B-B.mean()
    return float((A*B).sum()/(np.sqrt((A*A).sum()*(B*B).sum())+1e-6)), (x1-x0)*(y1-y0)/(H*W)
if __name__ == "__main__":
    t = time.time(); fs = files(); N = len(fs); cls = [p.parent.name for p in fs]
    with ThreadPoolExecutor(8) as ex: F = list(ex.map(feat, fs)); HP = list(ex.map(hp, fs))
    X = np.stack([f[0] for f in F]); n = np.array([f[2] for f in F]); print("sift", round(time.time()-t), "s; median kp", np.median(n))
    D = torch.from_numpy(np.stack([f[1] for f in F])).cuda().half(); flat = D.reshape(-1, 128).T
    cv2.setRNGSeed(SEED)
    rows = []
    for i in range(N):
        if n[i] < MIN_M: continue
        sim = (D[i, :n[i]] @ flat).reshape(n[i], N, K); v0, j = sim.max(-1)          # two max() calls: far faster than topk
        v1 = sim.scatter_(-1, j[..., None], -1).amax(-1)
        ok = (2-2*v0.float()).clamp(min=0) < .7**2*(2-2*v1.float()); ok[:, i] = False
        c = ok.sum(0)
        for q in torch.nonzero(c >= MIN_M)[:, 0].tolist():
            m = ok[:, q].cpu().numpy(); a, b = X[i, :n[i]][m], X[q][j[:, q].cpu().numpy()[m]]
            M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2., maxIters=1000)
            if M is None or inl.sum() < 6: continue
            s, rot = np.hypot(M[0, 0], M[1, 0]), np.degrees(np.arctan2(M[1, 0], M[0, 0]))
            dx, dy = np.round(np.median((b-a)[inl[:, 0] > 0], 0)).astype(int)
            nc, ov = max((ncc_shift(HP[i], HP[q], dx+u, dy+w) for u in (-1, 0, 1) for w in (-1, 0, 1)))
            rows.append((min(i, q), max(i, q), int(c[q]), int(inl.sum()), s, rot, dx if i < q else -dx, dy if i < q else -dy, nc, ov))
    r = pd.DataFrame(rows, columns="i j matches inliers scale rot dx dy ncc overlap".split()).sort_values("inliers", ascending=False).drop_duplicates(["i", "j"])
    r["cls_i"], r["cls_j"] = [cls[k] for k in r.i], [cls[k] for k in r.j]
    r["file_i"], r["file_j"] = [fs[k].name for k in r.i], [fs[k].name for k in r.j]
    r["translation"] = (r.scale.sub(1).abs() < .03) & (r.rot.abs() < 2)
    r.to_csv(AUDIT/"sift_pairs.csv", index=False)
    print("time", round(time.time()-t), "s; candidates", len(r), "translation", r.translation.sum())
    print(r[r.translation].ncc.describe()); print(r[~r.translation].ncc.describe())
    c = r[r.translation & (r.ncc > .6)]; print("confirmed", len(c), "cross-class", (c.cls_i != c.cls_j).sum()); print(c.groupby("cls_i").size())
