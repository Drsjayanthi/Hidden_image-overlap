"""Single source of truth for paths and constants. Source images are only ever opened for reading."""
from pathlib import Path
import os
ROOT = Path(os.environ.get("UCM_ROOT", Path(__file__).resolve().parents[1]))
DATA = Path(os.environ.get("UCM_DATA", ROOT/"data/UCMerced_LandUse/Images"))
AUDIT, FIGS, MANIF, LOGS = (ROOT / d for d in ("audit", "figures", "manifests", "logs"))
for _d in (AUDIT, FIGS, MANIF, LOGS): _d.mkdir(parents=True, exist_ok=True)
SEED = 20261224

def files():
    fs = sorted(DATA.rglob("*.tif"), key=lambda p: (p.parent.name, p.name))
    assert fs, f"No .tif found in {DATA}"
    return fs

def load(p, size=256):
    """RGB uint8, centre-cropped / edge-padded to size x size (no resampling, so geometry is kept)."""
    import numpy as np
    from PIL import Image
    a = np.asarray(Image.open(p).convert("RGB"))[:size, :size]
    return np.pad(a, ((0, size - a.shape[0]), (0, size - a.shape[1]), (0, 0)), mode="edge")
