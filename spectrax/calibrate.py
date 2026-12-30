"""Calibrate uncertainty and reliability on the validation regions.

    python -m spectrax.calibrate --checkpoint weights/spectrax_x4.pt
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from .data import PairCache
from .model import best_device, load_checkpoint
from .uncertainty import FEATURES, Calibration, fit_logistic, predict, risk_features

TOLERANCE = 0.02  # reflectance


def collect(model, cache, device, passes, per_roi=2000, limit=None, seed=0):
    """Pixel samples: signed error [N,4], Prediction samples [N,4] x2, features [N,5], ROI index."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.linspace(0, len(cache) - 1, min(limit or len(cache), len(cache))).long().tolist()
    out = {k: [] for k in ("err", "epistemic", "aleatoric", "features", "roi")}
    for i in idx:
        lr, hr = cache.batch([(i,)], device)
        p = predict(model, lr, passes)
        f = risk_features(p, lr)
        s = torch.randint(0, hr.shape[-1] ** 2, (per_roi,), generator=g).to(device)
        def take(t, s=s):
            return t[0].flatten(1)[:, s].T.float().cpu()
        out["err"].append(take(p.sr - hr))
        out["epistemic"].append(take(p.epistemic))
        out["aleatoric"].append(take(p.aleatoric))
        out["features"].append(take(f))
        out["roi"].append(torch.full((per_roi,), i))
    return {k: torch.cat(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="weights/spectrax_x4.pt")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--out", default="weights/calibration.json")
    ap.add_argument("--passes", type=int, default=8)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    device = best_device()
    model, _ = load_checkpoint(a.checkpoint, device)
    s = collect(model, PairCache(a.cache, "val"), device, a.passes, limit=a.limit)
    u = (2 * s["aleatoric"] ** 2 + s["epistemic"] ** 2).sqrt()
    ratio = (s["err"].abs() / u.clamp(min=1e-6)).sort(0).values
    n = len(ratio)
    q90 = ratio[min(n - 1, math.ceil((n + 1) * 0.9) - 1)].tolist()
    ok = s["err"].abs().mean(1) <= TOLERANCE
    d = dict(
        checkpoint_sha256=hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),
        passes=a.passes, regions=int(s["roi"].unique().numel()), pixels=n, q90=q90, tolerance=TOLERANCE,
        base_rate=float(ok.float().mean()), features=list(FEATURES),
        **fit_logistic(torch.log(s["features"].clamp(min=1e-6)), ok.float()),
    )
    Calibration(d)
    Path(a.out).write_text(json.dumps(d, indent=2))
    print(json.dumps(d, indent=2))


if __name__ == "__main__":
    main()
