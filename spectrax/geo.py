"""GeoTIFF inspection, reading and writing."""

import re
from dataclasses import dataclass, field

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window

from . import BANDS, SCALE

MIN_SIZE = 16


class InputError(ValueError):
    """The raster cannot be processed. The message is shown to the user."""


@dataclass
class SceneInfo:
    width: int
    height: int
    count: int
    dtype: str
    driver: str
    crs: str | None
    epsg: int | None
    pixel_size: tuple[float, float]
    units: str | None
    bounds: list[float]
    center_lonlat: list[float] | None
    nodata: float | None
    band_descriptions: list[str | None]
    band_order: list[int]  # 1-based raster indices of B02, B03, B04, B08
    band_order_source: str
    percentiles: dict
    valid_fraction: float
    suggested_scale: float
    suggested_offset: float
    warnings: list[str] = field(default_factory=list)
    acquired: str | None = None  # date, when the file carries it
    s2_id: str | None = None


_PATTERNS = {
    "B02": r"(?<![a-z0-9])(b0?2|blue)(?![a-z0-9])", "B03": r"(?<![a-z0-9])(b0?3|green)(?![a-z0-9])",
    "B04": r"(?<![a-z0-9])(b0?4|red)(?![a-z0-9])", "B08": r"(?<![a-z0-9])(b0?8|nir)(?![a-z0-9])",
}


def detect_band_order(descriptions, count) -> tuple[list[int], str]:
    names = [re.sub(r"[_\-]", " ", (d or "").lower()) for d in descriptions]
    found = {b: [i + 1 for i, n in enumerate(names) if re.search(p, n)] for b, p in _PATTERNS.items()}
    if all(len(v) == 1 for v in found.values()):
        return [found[b][0] for b in BANDS], "band descriptions"
    return [1, 2, 3, 4], "assumed B02, B03, B04, B08"


def inspect(path) -> SceneInfo:
    try:
        src = rasterio.open(path)
    except rasterio.errors.RasterioIOError as e:
        raise InputError("This file could not be read as a GeoTIFF.") from e
    with src:
        if src.driver != "GTiff":
            raise InputError(f"Expected a GeoTIFF, got {src.driver}.")
        if src.count < 4:
            raise InputError(f"The raster has {src.count} band(s). Four are needed: B02, B03, B04 and B08.")
        if min(src.width, src.height) < MIN_SIZE:
            raise InputError(f"The raster is {src.width} x {src.height}. The minimum is {MIN_SIZE} x {MIN_SIZE}.")
        if src.dtypes[0].startswith("complex"):
            raise InputError("Complex-valued rasters are not supported.")
        order, how = detect_band_order(src.descriptions, src.count)
        k = max(1, max(src.width, src.height) // 1024)
        a = src.read(order, out_shape=(4, src.height // k, src.width // k)).astype("f4")
        valid = valid_mask(a, src.nodata)
        if not valid.any():
            raise InputError("Every pixel is NoData.")
        pct = {b: [round(float(v), 4) for v in np.percentile(a[i][valid], (1, 50, 99))] for i, b in enumerate(BANDS)}
        high = max(p[2] for p in pct.values())
        scale = 1.0 if high <= 2.0 else 10000.0
        warnings, offset = [], 0.0
        if how.startswith("assumed"):
            warnings.append("Band names were not found. The order B02, B03, B04, B08 is assumed; change it if needed.")
        if scale > 1 and min(p[0] for p in pct.values()) >= 1000:
            offset = -1000.0
            warnings.append("The darkest values are above 1000, typical of processing baseline 04.00 or later "
                            "(January 2022). An offset of -1000 is suggested.")
        if src.dtypes[0] == "uint8":
            warnings.append("8-bit data is usually a display export, not reflectance. Results will not be radiometric.")
        px = (abs(src.transform.a), abs(src.transform.e))
        units = src.crs.linear_units if src.crs and src.crs.is_projected else None
        if src.crs is None:
            warnings.append("No coordinate reference system. Outputs will not be georeferenced.")
        elif units not in ("metre", "meter", "m"):
            warnings.append("The CRS is not metric, so the 10 m pixel spacing could not be verified.")
        elif not all(9.0 <= p <= 11.0 for p in px):
            warnings.append(f"Pixel spacing is {px[0]:g} m. The model was trained on 10 m Sentinel-2 bands.")
        lonlat = None
        if src.crs:
            from rasterio.warp import transform as tf

            x, y = src.transform @ (src.width / 2, src.height / 2)
            lon, lat = tf(src.crs, "EPSG:4326", [x], [y])
            lonlat = [round(lon[0], 5), round(lat[0], 5)]
        return SceneInfo(
            src.width, src.height, src.count, src.dtypes[0], src.driver, src.crs.to_string() if src.crs else None,
            src.crs.to_epsg() if src.crs else None, px, units, list(src.bounds), lonlat,
            None if src.nodata is None or np.isnan(src.nodata) else src.nodata, list(src.descriptions), order, how,
            pct, round(float(valid.mean()), 4), scale, offset, warnings, src.tags().get("ACQUIRED", "")[:10] or None,
            src.tags().get("S2_ID"),
        )


def valid_mask(a, nodata):
    m = np.isfinite(a).all(0)
    if nodata is not None and not np.isnan(nodata):
        m &= (a != nodata).all(0)
    return m & ~(a == 0).all(0)  # Sentinel-2 uses 0 for NoData even when it is not tagged


def read_window(src, order, y, x, h, w, scale, offset):
    """Reflectance [4,h,w] with NoData filled by band means, plus the validity mask."""
    a = src.read(order, window=Window(x, y, w, h)).astype("f4")
    m = valid_mask(a, src.nodata)
    a = (a + offset) / scale
    if not m.all():
        fill = [float(b[m].mean()) if m.any() else 0.1 for b in a]
        for b, f in zip(a, fill):
            b[~m] = f
    return a, m


def output_profile(src, count, dtype, nodata, scale=SCALE):
    """Same extent and CRS as the input, with pixel spacing divided by `scale`."""
    return dict(
        driver="GTiff", width=src.width * scale, height=src.height * scale, count=count, dtype=dtype,
        crs=src.crs, transform=src.transform @ Affine.scale(1 / scale), nodata=nodata, tiled=True,
        blockxsize=256, blockysize=256, compress="deflate", predictor=3 if dtype == "float32" else 2,
        BIGTIFF="IF_SAFER",
    )
