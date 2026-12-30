"""Build the training cache from the SEN2NAIP cross-sensor archive.

    python -m spectrax.prepare --zip data/raw/sen2naip/cross-sensor.zip --out data/cache

Each ROI is a same-season pair: a real Sentinel-2 L2A patch (10 m) and NAIP aerial imagery
(2.5 m). NAIP is first co-registered to Sentinel-2 (see `register`). It is also 8-bit and
display-stretched, not reflectance, so it is harmonised:
  1. per-band gain/offset matching the mean/std of degraded NAIP to Sentinel-2;
  2. a smooth additive field (sigma = 50 m) absorbing remaining low-frequency differences.
Detail finer than that comes only from NAIP. The gain, offset and field are stored rather
than baked in, which keeps the cache small and the procedure inspectable.
"""

import argparse
import hashlib
import json
import math
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from rasterio.io import MemoryFile
from rasterio.warp import transform as warp_transform

from .degrade import degrade, lowpass, upsample
from .register import estimate_shift, shift

RAW = 120  # LR pixels read per region
MARGIN = 4  # LR pixels trimmed per side, so shifted borders are never used
LR = RAW - 2 * MARGIN
HR = 4 * LR
MAX_OFFSET = 6.0  # HR pixels; larger offsets are treated as failed registration
FIELD_SIGMA = 5.0  # LR pixels = 50 m
MIN_CORR = 0.6
MIN_SEPARATION_KM = 5.0


def split_of(group: str) -> str:
    h = int(hashlib.sha256(group.encode()).hexdigest(), 16) % 100
    return "test" if h < 10 else "val" if h < 20 else "train"


def read_roi(blob_lr, blob_hr, blob_meta):
    with MemoryFile(blob_lr) as m, m.open() as s:
        lr, crs, tr = s.read(), s.crs, s.transform
    with MemoryFile(blob_hr) as m, m.open() as s:
        hr = s.read()
    if min(lr.shape[1:]) < RAW or min(hr.shape[1:]) < 4 * RAW:
        return None, "too small"
    lr, hr = lr[[2, 1, 0, 3], :RAW, :RAW], hr[[2, 1, 0, 3], : 4 * RAW, : 4 * RAW]  # RGBN -> B02,B03,B04,B08
    if (lr <= 0).any() or (lr > 12000).any():
        return None, "nodata or saturated S2"
    if (hr == 0).all(0).mean() > 0.001:
        return None, "nodata in NAIP"
    x = torch.from_numpy(lr.astype("f4") / 1e4)[None]
    y = torch.from_numpy(hr.astype("f4"))[None]
    dy, dx, _ = estimate_shift(y, upsample(x))
    if math.hypot(dy, dx) > MAX_OFFSET:
        return None, "registration failed"
    y = shift(y, dy, dx).round().clamp(0, 255)
    m = MARGIN
    lr, x, y = lr[:, m:-m, m:-m], x[..., m:-m, m:-m], y[..., 4 * m : -4 * m, 4 * m : -4 * m]
    hr = y[0].numpy().astype("u1")
    d = degrade(y)
    gain = x.std((2, 3), keepdim=True) / d.std((2, 3), keepdim=True).clamp(min=1e-3)
    off = x.mean((2, 3), keepdim=True) - gain * d.mean((2, 3), keepdim=True)
    field = lowpass(x - (gain * d + off), FIELD_SIGMA)
    # Agreement in the detail that is NOT forced by the harmonisation.
    a = x - lowpass(x, FIELD_SIGMA)
    b = d - lowpass(d, FIELD_SIGMA)
    corr = (a * b).sum((2, 3)) / (a.pow(2).sum((2, 3)) * b.pow(2).sum((2, 3))).sqrt().clamp(min=1e-9)
    corr = float(corr.mean())
    lon, lat = warp_transform(crs, "EPSG:4326", [tr.c + 600], [tr.f - 600])
    meta = json.loads(blob_meta)
    info = dict(
        corr=corr, lon=lon[0], lat=lat[0], s2_id=meta["s2_id"], tile=meta["s2_id"].split("_")[5],
        s2_date=meta["s2_date"], naip_date=meta["naip_date"], epsg=crs.to_epsg(), x0=tr.c + 10 * MARGIN, y0=tr.f - 10 * MARGIN,
        shift=[dy, dx],
        gain=gain.flatten().tolist(), offset=off.flatten().tolist(),
    )
    if corr < MIN_CORR:
        return None, "low detail correlation"
    return (lr.astype("u2"), hr, (field[0].numpy() * 1e4).round().clip(-32000, 32000).astype("i2"), info), None


def km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a["lat"], a["lon"], b["lat"], b["lon"]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 12742 * math.asin(math.sqrt(h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", default="data/cache")
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(a.zip)
    rois = sorted({n.split("/")[1] for n in z.namelist() if n.endswith("lr.tif")})
    rejected, rows, n = {}, [], 0
    files = {k: open(out / f"{k}.bin", "wb") for k in ("lr", "hr", "field")}
    with ThreadPoolExecutor(8) as ex:
        for i in range(0, len(rois), 64):
            chunk = rois[i : i + 64]
            blobs = [[z.read(f"cross-sensor/{r}/{f}") for f in ("lr.tif", "hr.tif", "metadata.json")] for r in chunk]
            for r, (res, why) in zip(chunk, ex.map(lambda b: read_roi(*b), blobs)):
                if why:
                    rejected[why] = rejected.get(why, 0) + 1
                    continue
                lr, hr, field, info = res
                files["lr"].write(lr.tobytes())
                files["hr"].write(hr.tobytes())
                files["field"].write(field.tobytes())
                rows.append(dict(index=n, roi=r, split=split_of(info["tile"]), **info))
                n += 1
    for f in files.values():
        f.close()
    # Neighbouring MGRS tiles overlap, so also enforce a distance between splits.
    held = [r for r in rows if r["split"] == "test"]
    for r in rows:
        if r["split"] != "test" and any(km(r, t) < MIN_SEPARATION_KM for t in held):
            r["split"] = "excluded"
    held = [r for r in rows if r["split"] == "val"]
    for r in rows:
        if r["split"] == "train" and any(km(r, t) < MIN_SEPARATION_KM for t in held):
            r["split"] = "excluded"
    counts = {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test", "excluded")}
    tr = [r for r in rows if r["split"] == "train"]
    te = [r for r in rows if r["split"] == "test"]
    summary = dict(
        source="SEN2NAIP cross-sensor (CC-BY-4.0)", rois=len(rois), kept=n, rejected=rejected, splits=counts,
        min_train_test_km=round(min(km(x, y) for x in tr for y in te), 2),
        median_offset_corrected_m=round(float(np.median([2.5 * math.hypot(*r["shift"]) for r in rows])), 2),
        mean_detail_corr=round(float(np.mean([r["corr"] for r in rows])), 3),
    )
    (out / "index.json").write_text(json.dumps(dict(summary=summary, rois=rows)))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
