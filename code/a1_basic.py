"""Audit 1: integrity, checksums, dimensions, channels, image-quality and acquisition-signature statistics."""
import hashlib, numpy as np, pandas as pd, cv2, imagehash
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from config import *

def one(p):
    r = dict(cls=p.parent.name, file=p.name, rel=f"{p.parent.name}/{p.name}", bytes=p.stat().st_size)
    raw = p.read_bytes(); r["sha256"] = hashlib.sha256(raw).hexdigest()
    try:
        im = Image.open(p); im.load()
    except Exception as e:
        r["error"] = repr(e); return r
    r.update(error="", w=im.width, h=im.height, mode=im.mode, bands=len(im.getbands()),
             compression=str(im.info.get("compression")), dpi=str(im.info.get("dpi")))
    a = np.asarray(im.convert("RGB")); r["pixel_sha"] = hashlib.sha256(a.tobytes()).hexdigest()
    f = a.astype(np.float32); g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    for i, c in enumerate("RGB"): r[f"mean{c}"], r[f"std{c}"] = f[..., i].mean(), f[..., i].std()
    rg, yb = f[..., 0]-f[..., 1], (f[..., 0]+f[..., 1])/2-f[..., 2]
    r["colourfulness"] = np.hypot(rg.std(), yb.std()) + .3*np.hypot(rg.mean(), yb.mean())
    r["lap_var"] = cv2.Laplacian(g, cv2.CV_32F).var()
    h = np.bincount(g.astype(np.uint8).ravel(), minlength=256)/g.size; h = h[h > 0]
    r["entropy"] = -(h*np.log2(h)).sum()
    r["clip_lo"], r["clip_hi"] = (a.max(2) <= 2).mean(), (a.min(2) >= 253).mean()
    # robust noise estimate (Immerkaer 1996)
    k = np.array([[1,-2,1],[-2,4,-2],[1,-2,1]], np.float32)
    r["noise"] = np.sqrt(np.pi/2)*np.abs(cv2.filter2D(g, -1, k)[1:-1,1:-1]).mean()/6
    # 8x8 JPEG blockiness: boundary / non-boundary column+row gradient
    dx, dy = np.abs(np.diff(g, axis=1)).mean(0), np.abs(np.diff(g, axis=0)).mean(1)
    b = lambda d: d[7::8].mean()/(np.delete(d, np.arange(7, len(d), 8)).mean()+1e-6)
    r["blockiness"] = (b(dx)+b(dy))/2
    P = np.abs(np.fft.fftshift(np.fft.fft2(cv2.resize(g, (256, 256)))))**2
    yy, xx = np.indices(P.shape); R = np.hypot(yy-128, xx-128)
    r["hf_ratio"] = P[R > 80].sum()/P[R > 2].sum()
    r["phash"] = str(imagehash.phash(im.convert("RGB"), hash_size=8))
    return r

if __name__ == "__main__":
    fs = files()
    with ThreadPoolExecutor(8) as ex: d = pd.DataFrame(ex.map(one, fs))
    d.insert(0, "idx", range(len(d))); d["num"] = d.file.str.extract(r"(\d+)\.").astype(int)
    d.to_csv(AUDIT/"image_audit.csv", index=False)
    (MANIF/"SHA256SUMS.txt").write_text("".join(f"{s}  {r}\n" for s, r in zip(d.sha256, d.rel)))
    print("n", len(d), "| errors", (d.error != "").sum(), "| classes", d.cls.nunique(), "| per class", d.cls.value_counts().unique())
    print(d.groupby(["w", "h", "mode"]).size())
    print("dup files", d.sha256.duplicated().sum(), "| dup pixels", d.pixel_sha.duplicated().sum(), "| same pHash", d.phash.duplicated().sum())
    print(d.groupby("cls")[["lap_var","noise","blockiness","colourfulness","entropy","hf_ratio","meanR","meanG","meanB"]].median().round(2).to_string())
