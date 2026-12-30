"""Stage two: train the error-scale head on the frozen reconstruction network.

    python -m spectrax.fit_scale --checkpoint runs/m4_aligned/best.pt --out weights/spectrax_x4.pt

Trained jointly, this head stayed almost constant: it learned slowly and chased a moving
target. On a frozen network it is a plain regression of the error magnitude (Laplace NLL).
Reconstruction output is unchanged by construction.
"""

import argparse
import math
import time

import numpy as np
import torch

from .data import PairCache
from .model import best_device, load_checkpoint, save_checkpoint


def nll(log_b, err):
    return (err * torch.exp(-log_b) + log_b).mean()


@torch.no_grad()
def evaluate(model, cache, device, n=32):
    """NLL of the head and of the best constant scale per band, on validation regions."""
    lb, e = [], []
    for i in np.linspace(0, len(cache) - 1, n).astype(int):
        lr, hr = cache.batch([(int(i),)], device)
        sr, log_b = model(lr)
        lb.append(log_b.cpu())
        e.append((sr - hr).abs().cpu())
    lb, e = torch.cat(lb), torch.cat(e)
    const = e.mean((0, 2, 3), keepdim=True).log().expand_as(e)
    return float(nll(lb, e)), float(nll(const, e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="weights/spectrax_x4.pt")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    device, t0 = best_device(), time.time()
    torch.manual_seed(0)
    model, meta = load_checkpoint(a.checkpoint, device)
    model.requires_grad_(False)
    model.scale_head.requires_grad_(True)
    opt = torch.optim.AdamW(model.scale_head.parameters(), lr=a.lr)
    train, val, rng = PairCache(a.cache, "train"), PairCache(a.cache, "val"), np.random.default_rng(0)
    for step in range(1, a.steps + 1):
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1, step / 50) * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        # real pairs only: the head must describe errors on real Sentinel-2 input
        lr, hr = train.random_batch(rng, 8, 32, device, synthetic_fraction=0.0)
        sr, log_b = model(lr)
        loss = nll(log_b, (sr - hr).abs())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.scale_head.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            print(f"step {step}  nll {loss.item():.3f}  {time.time() - t0:.0f} s", flush=True)
    ours, const = evaluate(model, val, device)
    print(f"validation NLL: head {ours:.3f}, best constant {const:.3f} (lower is better)")
    save_checkpoint(a.out, model, **meta, scale_nll=ours, scale_nll_constant=const)


if __name__ == "__main__":
    main()
