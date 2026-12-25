"""Conference experiment, step 2: one run = one model, one config, one arm. Finished runs are skipped, so an interrupted job resumes.
The recipe is fixed in advance and never tuned; validation accuracy is only a convergence check. Held-out outcomes are saved, not printed."""
import json, sys, time, argparse, zlib, os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np, pandas as pd, torch, timm, torch.nn.functional as fn
from concurrent.futures import ThreadPoolExecutor
from torchvision.transforms.functional import gaussian_blur
from config import *
from t1_plan import PLAN, RUNS, slots
MODELS = {"resnet50": "resnet50.a1_in1k", "vit_b16": "vit_base_patch16_224.augreg_in21k_ft_in1k", "mobilenetv3": "mobilenetv3_large_100.ra_in1k", "swin_t": "swin_tiny_patch4_window7_224.ms_in1k"}
MAIN, EXTRA = ("resnet50", "vit_b16"), ("mobilenetv3", "swin_t")            # roles fixed before any main result existed: EXTRA = robustness checks
CFG = dict(epochs=20, batch=32, lr={"resnet50": 1e-3, "vit_b16": 1e-4, "mobilenetv3": 1e-3, "swin_t": 1e-4}, weight_decay=.05, warmup_frac=.05, size=224, ig_steps=32, blur_sigma=12.)
torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True; torch.use_deterministic_algorithms(True, warn_only=True)
timm.layers.set_fused_attn(False)                                       # the fused attention kernel has a non-deterministic backward pass
def data():
    fs = files(); y = pd.factorize(pd.Series([p.parent.name for p in fs]))[0]
    with ThreadPoolExecutor(8) as ex: A = np.stack(list(ex.map(load, fs)))
    X = torch.cat([fn.interpolate(torch.from_numpy(A[k:k+100]).cuda().permute(0, 3, 1, 2).float(), size=CFG["size"], mode="bicubic", antialias=True).clamp(0, 255).round().byte() for k in range(0, len(A), 100)])
    return X, torch.from_numpy(y).cuda()
def norm(m, x):
    c = m.pretrained_cfg; v = lambda k: torch.tensor(c[k], device="cuda").view(1, 3, 1, 1); return (x.float()/255-v("mean"))/v("std")
def margin(l, y): o = l.scatter(1, y[:, None], -torch.inf); return l.gather(1, y[:, None])[:, 0]-o.amax(1)
def predict(m, X, idx, bs=128):
    with torch.inference_mode(), torch.autocast("cuda", torch.float16): return torch.cat([m(norm(m, X[idx[k:k+bs]])).float() for k in range(0, len(idx), bs)])
def explain(m, name, X, y, U):
    """margins with the shared / mirrored region masked, and each region's share of total attribution"""
    S = CFG["size"]; R = []
    for u in U:
        r = dict(cluster=u["cluster"], target=u["target"]); t = u["target"]; x = norm(m, X[t:t+1]); c = y[t:t+1]
        x0, y0, x1, y1 = (int(round(v*S/256)) for v in u["box"]); B = dict(shared=(x0, y0, x1, y1), mirror=(S-x1, S-y1, S-x0, S-y0)); bl = gaussian_blur(x, 73, CFG["blur_sigma"])
        with torch.inference_mode(): r["m_clean"] = margin(m(x), c).item()
        maps = {}; a = ((torch.arange(CFG["ig_steps"], device="cuda")+.5)/CFG["ig_steps"]).view(-1, 1, 1, 1); g = (a*x).requires_grad_(True)
        maps["ig"] = (torch.autograd.grad(m(g)[:, c.item()].sum(), g)[0].mean(0)*x[0]).sum(0).abs()
        if name in ("resnet50", "mobilenetv3"):                       # Grad-CAM on the convolutional models
            h = m.forward_features(x).detach().requires_grad_(True); d = torch.autograd.grad(m.forward_head(h)[0, c.item()], h)[0]
            maps["gradcam"] = fn.interpolate((d.mean((2, 3), keepdim=True)*h).sum(1, keepdim=True).relu(), size=(S, S), mode="bilinear")[0, 0]
        for b, (p, q, s, v) in B.items():
            for fill, src in (("mean", torch.zeros_like(x)), ("blur", bl)):
                z = x.clone(); z[..., q:v, p:s] = src[..., q:v, p:s]
                with torch.inference_mode(): r[f"m_{b}_{fill}"] = margin(m(z), c).item()
            for k, M in maps.items(): r[f"{k}_{b}"] = (M[q:v, p:s].sum()/(M.sum()+1e-12)).item()
        R.append(r)
    return pd.DataFrame(R)
def fit(name, idx, X, y, cfg, seed):
    torch.manual_seed(seed); m = timm.create_model(MODELS[name], pretrained=True, num_classes=21).cuda().train()
    opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"][name], weight_decay=cfg["weight_decay"]); n, bs = len(idx), cfg["batch"]; steps = max(1, int(cfg["epochs"]*(n//bs))); w = max(1, int(cfg["warmup_frac"]*steps))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s+1)/w, .5*(1+np.cos(np.pi*s/steps)))); sc = torch.amp.GradScaler(); g = torch.Generator().manual_seed(seed); s = 0; losses = []
    while s < steps:
        o = torch.randperm(n, generator=g)
        for k in range(n//bs):
            b = idx[o[k*bs:(k+1)*bs].cuda()]; x = X[b]; fl = torch.rand(3, bs, generator=g) < .5
            for q, f in enumerate((lambda z: z.flip(3), lambda z: z.flip(2), lambda z: z.transpose(2, 3))): x = torch.where(fl[q].cuda().view(-1, 1, 1, 1), f(x), x)   # 8 orientations
            with torch.autocast("cuda", torch.float16): l = fn.cross_entropy(m(norm(m, x)), y[b])
            sc.scale(l).backward(); sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True); sch.step(); losses.append(l.detach()); s += 1
            if s >= steps: break
    m.eval(); L = torch.stack(losses).float().cpu().numpy(); assert np.isfinite(L[-20:]).all(), "diverged"; return m, L, n, steps
def run(p, arm, name, X, y, out, cfg):
    tag = f"{name}_{p['id']}_a{arm}"; dst = out/f"{tag}.npz"
    if dst.exists(): return False
    t = time.time(); seed = zlib.crc32(f"{SEED}{name}{p['id']}".encode())                                       # both arms share seed, batch order and augmentation
    m, L, n, steps = fit(name, torch.tensor(p["train"]+slots(p, arm), device="cuda"), X, y, cfg, seed)
    val = torch.tensor(p["val"], device="cuda"); va = (predict(m, X, val).argmax(1) == y[val]).float().mean().item()
    ev = np.array([u["target"] for u in p["units"]]+[u["target"] for u in p["sham"]]); lo = predict(m, X, torch.tensor(ev, device="cuda")).cpu().numpy(); E = explain(m, name, X, y, [u for u in p["units"] if u["maskable"]])
    tmp = out/f"{tag}.tmp.npz"; np.savez(tmp, idx=ev, logits=lo, y=y.cpu().numpy()[ev], ex=E.to_numpy(float), excols=np.array(E.columns, dtype=str)); os.replace(tmp, dst)
    with open(out/"train_log.jsonl", "a") as f: f.write(json.dumps(dict(run=tag, seed=seed, n_train=n, steps=steps, final_loss=float(L[-20:].mean()), val_acc=va, seconds=round(time.time()-t, 1), torch=torch.__version__, timm=timm.__version__, **cfg))+"\n")
    print(f"{tag}: loss {L[-20:].mean():.4f}, val acc {va:.4f}, {time.time()-t:.0f} s", flush=True); del m; torch.cuda.empty_cache(); return True
def frozen(P, X, y, out):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    Y = y.cpu().numpy()
    for name in MAIN:
        m = timm.create_model(MODELS[name], pretrained=True, num_classes=0).cuda().eval(); Z = predict(m, X, torch.arange(len(y), device="cuda")).cpu().numpy()
        for p in P:
            for arm in (0, 1):
                dst = out/f"frozen_{name}_{p['id']}_a{arm}.npz"
                if dst.exists(): continue
                tr = np.array(p["train"]+slots(p, arm)); ev = np.array([u["target"] for u in p["units"]]+[u["target"] for u in p["sham"]]); sc = StandardScaler().fit(Z[tr])
                q = LogisticRegression(C=.01, max_iter=2000).fit(sc.transform(Z[tr]), Y[tr]); tmp = out/"f.tmp.npz"; np.savez(tmp, idx=ev, logits=q.decision_function(sc.transform(Z[ev])), y=Y[ev], ex=np.zeros((0, 2)), excols=np.array(["cluster", "target"])); os.replace(tmp, dst)
        print("frozen", name, "done", flush=True)
def main(smoke=False, models=tuple(MODELS), max_runs=None, hours=None):
    P = json.loads(PLAN.read_text()); out = RUNS/("smoke" if smoke else "main"); out.mkdir(exist_ok=True); cfg = dict(CFG, epochs=.3) if smoke else CFG; f = out/"config.json"; rec = dict(cfg=cfg, models=MODELS, plan_crc=zlib.crc32(PLAN.read_bytes()))
    if f.exists():                                                   # models may be added; nothing already in use may change
        old = json.loads(f.read_text()); sub = lambda o, n: all(k in n and n[k] == v for k, v in o.items()); a, b = dict(old["cfg"]), dict(rec["cfg"])
        assert sub(a.pop("lr"), b.pop("lr")) and a == b and sub(old["models"], rec["models"]) and old["plan_crc"] == rec["plan_crc"], "settings differ from the finished runs; use a new folder"
    f.write_text(json.dumps(rec, indent=1)); X, y = data(); P = P[:2] if smoke else P; t = time.time(); n = 0
    frozen(P, X, y, out)                                             # trains fully even in smoke mode: do not open smoke figures
    for group in (MAIN, EXTRA):                                      # all main runs finish before any robustness run starts
        for p, name, arm in ((p, m, a) for p in P for m in group if m in models for a in (0, 1)):
                n += run(p, arm, name, X, y, out, cfg)
                if (max_runs and n >= max_runs) or (hours and time.time()-t > hours*3600): print("stopped at limit; run again to resume"); return
    print("all runs complete")
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--smoke", action="store_true"); a.add_argument("--hours", type=float); z = a.parse_args(); main(z.smoke, hours=z.hours)
