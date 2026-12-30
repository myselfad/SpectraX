"""Evaluate on geographically held-out test regions. Writes reports/benchmark.json.

    python -m spectrax.benchmark --rgb data/raw/swinir/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth

Two tracks:
  real       actual Sentinel-2 input, harmonised NAIP reference;
  simulated  input produced from the reference by the sensor model (perfect registration).
"""

import argparse
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch

from .calibrate import collect
from .data import PairCache
from .degrade import add_sensor_noise, degrade, upsample
from .metrics import PEAK, all_metrics
from .model import best_device, load_checkpoint, rgb_baseline
from .uncertainty import Calibration, Prediction, expected_calibration_error, sparsification, spearman


def rgb_method(net, lr, white=0.3):
    """Pretrained RGB SwinIR on B04,B03,B02 with bicubic NIR: the project's original baseline."""
    rgb = net((lr[:, [2, 1, 0]] / white).clamp(0, 1))[0] * white
    return torch.cat([rgb[:, [2, 1, 0]], upsample(lr[:, 3:])], 1)


def cover_class(lr):
    b, g, r, n = lr.mean((0, 2, 3)).tolist()
    ndvi, ndwi = (n - r) / (n + r), (g - n) / (g + n)
    return "water" if ndwi > 0 else "dense vegetation" if ndvi > 0.5 else "mixed" if ndvi > 0.25 else "sparse vegetation"


def bootstrap(diff, groups, rounds=2000):
    """95% interval of the mean difference, resampling whole MGRS tiles (regions correlate)."""
    rng = np.random.default_rng(0)
    names = sorted(set(groups))
    by = [np.array([d for d, g in zip(diff, groups) if g == n]) for n in names]
    sums, cnt = np.array([b.sum() for b in by]), np.array([len(b) for b in by])
    pick = rng.integers(0, len(names), (rounds, len(names)))
    m = sums[pick].sum(1) / cnt[pick].sum(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="weights/spectrax_x4.pt")
    ap.add_argument("--calibration", default="weights/calibration.json")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--rgb")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--uq-limit", type=int, default=150)
    ap.add_argument("--out", default="reports/benchmark.json")
    a = ap.parse_args()
    device, t0 = best_device(), time.time()
    model, meta = load_checkpoint(a.checkpoint, device)
    rgb = rgb_baseline(a.rgb).to(device) if a.rgb else None
    cache = PairCache(a.cache, "test")
    idx = np.linspace(0, len(cache) - 1, min(a.limit or len(cache), len(cache))).astype(int).tolist()
    methods = {"bicubic": upsample, "spectrax": lambda x: model(x)[0]}
    if rgb is not None:
        methods["rgb_swinir_bicubic_nir"] = lambda x: rgb_method(rgb, x)
    rows = {t: {m: [] for m in methods} for t in ("real", "simulated")}
    cover = []
    gen = torch.Generator(device).manual_seed(0)
    with torch.no_grad():
        for i in idx:
            lr, hr = cache.batch([(i,)], device)
            cover.append(cover_class(lr))
            for track, x in (("real", lr), ("simulated", add_sensor_noise(degrade(hr), gen))):
                for name, fn in methods.items():
                    y = fn(x)
                    m = all_metrics(y, hr)
                    m["consistency_rmse"] = (degrade(y) - x).pow(2).mean((1, 2, 3)).sqrt().cpu()
                    rows[track][name].append({k: float(v) for k, v in m.items()})
    tiles = [cache.rois[i]["tile"] for i in idx]
    out = dict(
        date=date.today().isoformat(), dataset=cache.summary, test_regions=len(idx), test_tiles=len(set(tiles)),
        peak=PEAK, train_steps=meta["step"], parameters=sum(p.numel() for p in model.parameters()), tracks={},
    )
    for track, res in rows.items():
        t = out["tracks"][track] = {"methods": {}, "gain_over": {}, "by_cover": {}}
        for m, r in res.items():
            t["methods"][m] = {k: float(np.mean([x[k] for x in r])) for k in r[0]}
        for m in methods:
            if m == "spectrax":
                continue
            d = [x["psnr"] - y["psnr"] for x, y in zip(res["spectrax"], res[m])]
            t["gain_over"][m] = dict(psnr_db=float(np.mean(d)), ci95=bootstrap(d, tiles),
                                     regions_improved=float(np.mean(np.array(d) > 0)))
        for c in sorted(set(cover)):
            sel = [i for i, v in enumerate(cover) if v == c]
            t["by_cover"][c] = dict(regions=len(sel), **{
                m: float(np.mean([res[m][i]["psnr"] for i in sel])) for m in methods})

    cal = Calibration(json.loads(Path(a.calibration).read_text()))
    s = collect(model, cache, device, cal.d["passes"], limit=a.uq_limit, seed=1)
    shape = lambda t: t.T[None, :, :, None]  # noqa: E731  [N,C] -> [1,C,N,1]
    p = Prediction(shape(s["err"]), shape(s["epistemic"]), shape(s["aleatoric"]))
    inside = s["err"].abs() <= cal.half_width(p)[0, :, :, 0].T
    err = s["err"].abs().mean(1)
    rel = cal.reliability(shape(s["features"]))[0, 0, :, 0]
    ece, bins = expected_calibration_error(rel, err <= cal.d["tolerance"])
    cands = {
        "reliability score": -rel, "calibrated interval": cal.half_width(p)[0, :, :, 0].mean(0),
        "learned error scale": s["features"][:, 0], "MC DropPath only": s["features"][:, 1],
        "observation mismatch only": s["features"][:, 2],
    }
    out["uncertainty"] = dict(
        regions=int(s["roi"].unique().numel()), pixels=len(err), passes=cal.d["passes"], nominal_coverage=0.9,
        coverage=dict(zip(("B02", "B03", "B04", "B08"), inside.float().mean(0).tolist())),
        tolerance=cal.d["tolerance"], ece=ece, reliability_bins=bins,
        methods={k: dict(spearman=spearman(v, err), **sparsification(v, err)) for k, v in cands.items()},
    )
    Path(a.out).parent.mkdir(exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    brief = {t: {m: {k: round(v, 4) for k, v in r.items()} for m, r in d["methods"].items()} for t, d in out["tracks"].items()}
    print(json.dumps(brief, indent=1))
    print({t: d["gain_over"] for t, d in out["tracks"].items()})
    print("coverage", out["uncertainty"]["coverage"], "ECE", round(ece, 4))
    print({k: (round(v["spearman"], 3), round(v["ause"], 3)) for k, v in out["uncertainty"]["methods"].items()})
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
