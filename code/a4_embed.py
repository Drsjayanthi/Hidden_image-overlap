"""Audit 4: frozen DINOv2 ViT-B/14 embeddings (no training) for diversity, class similarity and label screening."""
import time, numpy as np, torch, timm
from concurrent.futures import ThreadPoolExecutor
from config import *
t = time.time(); fs = files(); m = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224).cuda().eval()
mu, sd = (torch.tensor(v).view(1, 3, 1, 1).cuda() for v in ((.485, .456, .406), (.229, .224, .225)))
with ThreadPoolExecutor(8) as ex: A = np.stack(list(ex.map(load, fs)))
E = []
with torch.inference_mode(), torch.autocast("cuda", torch.float16):
    for k in range(0, len(A), 64):
        x = torch.from_numpy(A[k:k+64]).cuda().permute(0, 3, 1, 2).float()/255
        x = torch.nn.functional.interpolate(x, size=224, mode="bicubic", antialias=True); E.append(m((x-mu)/sd).float().cpu())
np.save(AUDIT/"dinov2_vitb14.npy", torch.cat(E).numpy()); print(torch.cat(E).shape, round(time.time()-t), "s")
