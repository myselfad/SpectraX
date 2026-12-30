"""Uncertainty-aware analysis of finished results: change between dates, and area statistics."""

import json

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window

from .geo import InputError
from .pipeline import HIGH
from .render import MAX_SIDE

MIN_CHANGE = 0.1  # NDVI; smaller differences are common between dates without real change
COLORS = {"loss": "#c8602a", "gain": "#2f8f5b"}


def ndvi_with_error(sr, hw):
    """NDVI and its 90% half-width, propagating the red and NIR ranges as independent errors."""
    r, n = sr[2], sr[3]
    s = np.maximum(n + r, 1e-3)
    return (n - r) / s, np.hypot(2 * r / s**2 * hw[3], 2 * n / s**2 * hw[2])


def ndwi(sr):
    return (sr[1] - sr[3]) / np.maximum(sr[1] + sr[3], 1e-3)


def _load(job, window=None):
    with rasterio.open(job / "sr.tif") as s, rasterio.open(job / "uncertainty.tif") as u:
        w = window or Window(0, 0, s.width, s.height)
        k = max(1.0, max(w.width, w.height) / MAX_SIDE)
        shape = (4, max(1, round(w.height / k)), max(1, round(w.width / k)))
        # nearest: averaging would mix NoData into valid pixels
        sr = s.read(out_shape=shape, window=w, resampling=Resampling.nearest).astype("f4") / 1e4
        hw = u.read([1, 2, 3, 4], out_shape=shape, window=w, resampling=Resampling.nearest)
        pixel_m2 = abs(s.transform.a * s.transform.e) * k * k if s.crs and s.crs.is_projected else None
    return sr, hw, ~(sr == 0).all(0) & (hw >= 0).all(0), pixel_m2


def same_grid(a, b) -> bool:
    with rasterio.open(a / "sr.tif") as x, rasterio.open(b / "sr.tif") as y:
        return x.crs == y.crs and x.shape == y.shape and x.transform.almost_equals(y.transform, 1e-3)


def _ha(count, pixel_m2):
    return None if pixel_m2 is None else round(float(count) * pixel_m2 / 1e4, 3)


def change(before, after, out_png) -> dict:
    """NDVI change from `before` to `after`. A pixel counts only if the change is above
    MIN_CHANGE and larger than both error ranges combined."""
    if not same_grid(before, after):
        raise InputError("These scenes do not cover the same grid, so they cannot be compared pixel by pixel.")
    (sa, ha, va, m2), (sb, hb, vb, _) = _load(before), _load(after)
    v = va & vb
    if not v.any():
        raise InputError("The two scenes have no valid pixels in common.")
    (na, ea), (nb, eb) = ndvi_with_error(sa, ha), ndvi_with_error(sb, hb)
    d = nb - na
    big = v & (np.abs(d) > MIN_CHANGE)
    sure = big & (np.abs(d) > np.hypot(ea, eb))
    img = np.zeros((*d.shape, 4), "u1")
    for name, m in (("loss", sure & (d < 0)), ("gain", sure & (d > 0))):
        img[m] = [*(int(COLORS[name][i : i + 2], 16) for i in (1, 3, 5)), 255]
    Image.fromarray(img, "RGBA").save(out_png)
    n = v.sum()
    return dict(
        ndvi_before=round(float(na[v].mean()), 4), ndvi_after=round(float(nb[v].mean()), 4),
        gain=round(float((sure & (d > 0)).sum() / n), 4), loss=round(float((sure & (d < 0)).sum() / n), 4),
        gain_ha=_ha((sure & (d > 0)).sum(), m2), loss_ha=_ha((sure & (d < 0)).sum(), m2),
        rejected=round(float((big & ~sure).sum() / n), 4), min_change=MIN_CHANGE, colors=COLORS,
    )


def region(job, col0, row0, col1, row1) -> dict:
    """Statistics inside a rectangle given in output pixels."""
    with rasterio.open(job / "sr.tif") as s:
        x0, x1 = sorted((max(0, min(col0, s.width)), max(0, min(col1, s.width))))
        y0, y1 = sorted((max(0, min(row0, s.height)), max(0, min(row1, s.height))))
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise InputError("Draw a larger area.")
    w = Window(x0, y0, x1 - x0, y1 - y0)
    sr, hw, v, m2 = _load(job, w)
    if not v.any():
        raise InputError("This area has no data.")
    with rasterio.open(job / "reliability.tif") as s:
        rel = s.read(1, window=w, out_shape=v.shape, resampling=Resampling.nearest)[v]
    nd, _ = ndvi_with_error(sr, hw)
    water = v & (ndwi(sr) > 0)
    veg = v & ~water & (nd > 0.4)
    n = v.sum()
    return dict(
        box=[x0, y0, x1, y1], area_ha=_ha(n, m2), ndvi=round(float(nd[v].mean()), 4), reliability=round(float(rel.mean()), 4),
        high_reliability=round(float((rel >= HIGH).mean()), 4), vegetation=round(float(veg.sum() / n), 4),
        vegetation_ha=_ha(veg.sum(), m2), water=round(float(water.sum() / n), 4), water_ha=_ha(water.sum(), m2),
    )


def summary(job) -> dict | None:
    f = job / "report.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    return dict(reliability=r["reliability"]["mean"], familiarity=r.get("familiarity"))
