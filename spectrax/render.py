"""PNG previews and point queries from result rasters."""

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window

from . import BANDS, SCALE, geo

MAX_SIDE = 2048
LAYERS = ("input_rgb", "sr_rgb", "input_nir", "sr_nir", "input_ndvi", "sr_ndvi", "uncertainty", "reliability")

# Lightness-monotonic ramps, readable in greyscale and with colour-vision deficiency.
RAMPS = {
    "uncertainty": ["#fff6ec", "#fbd3ab", "#ef9d5c", "#c8602a", "#86350f", "#451804"],
    "reliability": ["#eef6f7", "#b5d9de", "#69b0bb", "#00789a", "#06424d"],
    "ndvi": ["#7a4e2d", "#c9a66b", "#f0ead2", "#8fb56a", "#2f6b34", "#0f3a1c"],
}


def _ramp(name, t):
    c = np.array([[int(h[i : i + 2], 16) for i in (1, 3, 5)] for h in RAMPS[name]], "f4")
    x = np.clip(t, 0, 1) * (len(c) - 1)
    i = np.minimum(x.astype(int), len(c) - 2)
    return c[i] + (c[i + 1] - c[i]) * (x - i)[..., None]


def _read(path, bands):
    with rasterio.open(path) as s:
        k = max(1.0, max(s.width, s.height) / MAX_SIDE)
        shape = (len(bands), max(1, round(s.height / k)), max(1, round(s.width / k)))
        a = s.read(bands, out_shape=shape, resampling=Resampling.average if k > 1 else Resampling.nearest)
        return a.astype("f4"), s.nodata


def _save(rgb, valid, path):
    a = np.dstack([np.clip(rgb, 0, 255), np.where(valid, 255, 0)]).astype("u1")
    Image.fromarray(a, "RGBA").save(path, compress_level=4)


def render_all(job, source, settings) -> dict:
    """Write one PNG per layer. Input and output share the same stretch, so they compare fairly."""
    a, nd = _read(source, settings["band_order"])
    va = geo.valid_mask(a, nd)
    a = (a + settings["reflectance_offset"]) / settings["reflectance_scale"]
    b, _ = _read(job / "sr.tif", [1, 2, 3, 4])
    vb = ~(b == 0).all(0)
    b /= 1e4
    lo, hi = np.percentile(a[:, va], (1, 99), axis=1)
    hi = np.maximum(hi, lo + 1e-3)
    for prefix, x, v in (("input", a, va), ("sr", b, vb)):
        n = ((x - lo[:, None, None]) / (hi - lo)[:, None, None]).clip(0, 1) ** 0.8 * 255
        _save(n[[2, 1, 0]].transpose(1, 2, 0), v, job / f"{prefix}_rgb.png")
        _save(n[[3, 2, 1]].transpose(1, 2, 0), v, job / f"{prefix}_nir.png")
        ndvi = (x[3] - x[2]) / np.maximum(x[3] + x[2], 1e-4)
        _save(_ramp("ndvi", (ndvi + 0.2) / 1.1), v, job / f"{prefix}_ndvi.png")
    u, nd = _read(job / "uncertainty.tif", [1, 2, 3, 4])
    v = (u != nd).all(0) & vb
    m = u.mean(0)
    top = float(np.percentile(m[v], 99))
    _save(_ramp("uncertainty", m / top), v, job / "uncertainty.png")
    r, _ = _read(job / "reliability.tif", [1])
    _save(_ramp("reliability", r[0]), v, job / "reliability.png")
    return dict(
        uncertainty=dict(min=0, max=round(top, 4), unit="reflectance, 90% half-width", colors=RAMPS["uncertainty"]),
        reliability=dict(min=0, max=1, unit="probability within tolerance", colors=RAMPS["reliability"]),
        ndvi=dict(min=-0.2, max=0.9, unit="NDVI", colors=RAMPS["ndvi"]),
    )


def point(job, source, settings, col: int, row: int) -> dict:
    """Spectrum with 90% intervals at one output pixel, next to the 10 m observation."""
    w = Window(col, row, 1, 1)
    with rasterio.open(job / "sr.tif") as s:
        if not (0 <= col < s.width and 0 <= row < s.height):
            raise geo.InputError("Point is outside the scene.")
        sr = s.read(window=w)[:, 0, 0]
        x, y = s.transform @ (col + 0.5, row + 0.5)
        crs = s.crs.to_string() if s.crs else None
    if (sr == 0).all():
        return dict(col=col, row=row, x=x, y=y, crs=crs, nodata=True)
    with rasterio.open(job / "uncertainty.tif") as s:
        un = s.read(window=w)[:, 0, 0]
    with rasterio.open(job / "reliability.tif") as s:
        rel = float(s.read(1, window=w)[0, 0])
    with rasterio.open(source) as s:
        lr = s.read(settings["band_order"], window=Window(col // SCALE, row // SCALE, 1, 1))[:, 0, 0].astype("f8")
    lr = (lr + settings["reflectance_offset"]) / settings["reflectance_scale"]
    sr = sr / 1e4
    return dict(
        col=col, row=row, x=x, y=y, crs=crs, nodata=False, reliability=round(rel, 4),
        ndvi=round(float((sr[3] - sr[2]) / max(sr[3] + sr[2], 1e-4)), 4),
        bands=[dict(band=b, input=round(float(lr[i]), 4), sr=round(float(sr[i]), 4), half_width=round(float(un[i]), 4))
               for i, b in enumerate(BANDS)],
    )
