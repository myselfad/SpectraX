"""Train the four-band SwinIR.

    python -m spectrax.train --config configs/m4_aligned.yaml
    python -m spectrax.train --config configs/gpu_full.yaml --resume runs/gpu_full/last.pt

Works on CUDA (Kaggle/Colab), Apple MPS and CPU. Training stops at `max_steps` or
`max_minutes`, whichever comes first; the cosine schedule follows whichever is binding.
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .data import PairCache
from .degrade import upsample
from .losses import DEFAULT_WEIGHTS, reconstruction_losses
from .metrics import all_metrics
from .model import ModelConfig, SwinIR, best_device, init_from_rgb, save_checkpoint


@torch.no_grad()
def validate(model, cache, device, n=48, bs=4):
    model.eval()
    idx = np.linspace(0, len(cache) - 1, min(n, len(cache))).astype(int)
    acc = {"model": [], "bicubic": []}
    for i in range(0, len(idx), bs):
        lr, hr = cache.batch([(int(j),) for j in idx[i : i + bs]], device)
        acc["model"].append(all_metrics(model(lr, with_scale=False)[0], hr))
        acc["bicubic"].append(all_metrics(upsample(lr), hr))
    model.train()
    return {m: {k: float(torch.cat([d[k] for d in v]).mean()) for k in v[0]} for m, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume")
    ap.add_argument("--max-minutes", type=float)
    ap.add_argument("--max-steps", type=int)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    cfg["max_minutes"] = a.max_minutes or cfg.get("max_minutes", 1e9)
    cfg["max_steps"] = a.max_steps or cfg["max_steps"]
    out = Path("runs") / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))

    device = best_device()
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    train, val = PairCache(cfg["cache"], "train"), PairCache(cfg["cache"], "val")
    mc = cfg["model"]
    model = SwinIR(ModelConfig(**{**mc, "depths": tuple(mc["depths"])}))
    copied = init_from_rgb(model, cfg["init_from"]) if cfg.get("init_from") else []
    model.scale_head.requires_grad_(False)  # trained afterwards by spectrax.fit_scale
    model.to(device).train()
    ema = copy.deepcopy(model).eval()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=cfg["lr"], betas=(0.9, 0.99), weight_decay=1e-4)
    weights = {**DEFAULT_WEIGHTS, **cfg.get("loss", {})}
    amp = {"cuda": torch.float16, "mps": torch.bfloat16}.get(device.type) if cfg.get("amp") else None
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and amp is not None)
    step, best = 0, -1e9
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck["best"]
        rng = np.random.default_rng(cfg["seed"] + step)
    params = sum(p.numel() for p in model.parameters())
    print(f"{device} | {params / 1e6:.2f}M params | {len(train)} train / {len(val)} val | {len(copied)} tensors "
          f"initialised from RGB", flush=True)

    log = open(out / "log.jsonl", "a" if a.resume else "w")
    t0, start, running = time.time(), step, []
    val_s = 0.0

    def checkpoint():
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step, best=best),
                   out / "last.pt")

    while step < cfg["max_steps"] and time.time() - t0 < cfg["max_minutes"] * 60:
        done = max((step - start) / max(1, cfg["max_steps"] - start), (time.time() - t0) / (cfg["max_minutes"] * 60))
        warm = min(1.0, (step - start + 1) / cfg.get("warmup", 200))
        for g in opt.param_groups:
            g["lr"] = cfg["lr"] * warm * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1, done))))
        lr, hr = train.random_batch(rng, cfg["batch"], cfg["patch"], device, cfg["synthetic_fraction"])
        with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
            sr, _ = model(lr, with_scale=False)
        loss, terms = reconstruction_losses(sr.float(), None, hr, lr, weights)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        scaler.step(opt)
        scaler.update()
        step += 1
        with torch.no_grad():
            d = min(cfg.get("ema", 0.999), (1 + step) / (10 + step))
            for pe, p in zip(ema.parameters(), model.parameters()):
                pe.lerp_(p, 1 - d)
        running.append(torch.stack(list(terms.values())))
        if step % 50 == 0:
            means = torch.stack(running).mean(0).tolist()
            if not all(map(math.isfinite, means)):
                raise RuntimeError(f"non-finite loss at step {step}: {means}")
            running = []
            row = dict(step=step, minutes=round((time.time() - t0) / 60, 2), lr=opt.param_groups[0]["lr"],
                       it_s=round((step - start) / (time.time() - t0 - val_s), 2),
                       **{k: round(v, 5) for k, v in zip(terms, means)})
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
        if step % cfg["val_every"] == 0:
            tv = time.time()
            m = validate(ema, val, device)
            val_s += time.time() - tv
            row = dict(step=step, val=m)
            print(f"  val {step}: model {m['model']['psnr']:.3f} dB / bicubic {m['bicubic']['psnr']:.3f} dB", flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            if m["model"]["psnr"] > best:
                best = m["model"]["psnr"]
                save_checkpoint(out / "best.pt", ema, step=step, val=m, train_config=cfg)
            checkpoint()
    m = validate(ema, val, device)
    if m["model"]["psnr"] > best:
        best = m["model"]["psnr"]
        save_checkpoint(out / "best.pt", ema, step=step, val=m, train_config=cfg)
    checkpoint()
    print(f"done: {step} steps, {(time.time() - t0) / 60:.1f} min, best val PSNR {best:.3f} dB", flush=True)


if __name__ == "__main__":
    main()
