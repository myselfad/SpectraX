"""Fetch a small, recent, cloud-free Sentinel-2 L2A crop around a point.

Uses the public Earth Search catalogue and cloud-optimised GeoTIFFs on AWS, so only the
needed window is downloaded. Contains modified Copernicus Sentinel data.
"""

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor

import certifi
import httpx
import numpy as np
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.transform import Affine
from rasterio.warp import transform
from rasterio.windows import Window

from . import BANDS
from .geo import InputError

log = logging.getLogger("spectrax")
SEARCH = "https://earth-search.aws.element84.com/v1/search"
BUCKET = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/"
ASSETS = ("blue", "green", "red", "nir")
CLOUDY = (3, 8, 9, 10)  # scene classes: shadow, medium and high probability cloud, cirrus

CLEAR = 0.02  # stop searching once a crop has less cloud than this
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="30", GDAL_HTTP_MAX_RETRY="2",
                CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif")


class FetchError(RuntimeError):
    """The catalogue or image store could not be reached."""


def search(lon, lat, before=None, max_cloud=20, limit=12, tile=None):
    """Newest first. `before` is an ISO date."""
    body = {
        "collections": ["sentinel-2-l2a"], "intersects": {"type": "Point", "coordinates": [lon, lat]},
        "query": {"eo:cloud_cover": {"lt": max_cloud}}, "limit": limit,
        "sortby": [{"field": "properties.datetime", "direction": "desc"}],
    }
    if tile:
        body["query"]["grid:code"] = {"eq": f"MGRS-{tile}"}
    if before:
        body["datetime"] = f"../{before}T23:59:59Z"
    try:
        r = httpx.post(SEARCH, json=body, timeout=30)
        r.raise_for_status()
        return r.json()["features"]
    except (httpx.HTTPError, ValueError, KeyError) as e:
        raise FetchError("The Sentinel-2 catalogue could not be reached. Try again in a minute.") from e


def _href(item, name):
    url = item["assets"][name]["href"]
    if not url.startswith(BUCKET):
        raise FetchError("The catalogue returned an unexpected image address.")
    return url


def _window(src, lon, lat, size_m):
    """Window centred on the point, snapped to 20 m so bands and the class map line up."""
    x, y = transform("EPSG:4326", src.crs, [lon], [lat])
    left = round((x[0] - size_m / 2 - src.transform.c) / 20) * 20
    top = round((src.transform.f - y[0] - size_m / 2) / 20) * 20
    res = src.transform.a
    return Window(left / res, top / res, size_m / res, size_m / res)


def _read(url, lon, lat, size_m):
    """(pixels, crs, transform) of the crop, or None when it is not fully inside the image."""
    for attempt in range(3):  # reads from the public bucket fail now and then
        try:
            with rasterio.Env(**GDAL_ENV), rasterio.open(url) as s:  # rasterio.Env is per thread
                w = _window(s, lon, lat, size_m)
                if not _inside(w, s):
                    return None
                return s.read(1, window=w), s.crs, s.transform @ Affine.translation(w.col_off, w.row_off)
        except RasterioIOError:
            if attempt == 2:
                raise
            log.warning("retrying %s", url)
            time.sleep(1 + attempt)


def _inside(w, src):
    return w.col_off >= 0 and w.row_off >= 0 and w.col_off + w.width <= src.width and w.row_off + w.height <= src.height


def fetch(lon: float, lat: float, out, size_km: float = 2.56, before: str | None = None, tile: str | None = None) -> dict:
    """Write a four-band crop to `out`. Cloudy and shadowed pixels are set to NoData.

    `tile` restricts the search to one MGRS tile, so two dates share the same pixel grid."""
    size_m = int(round(size_km * 1000 / 20) * 20)
    items = search(lon, lat, before, tile=tile)
    if not items:
        raise InputError("No Sentinel-2 image with under 20% cloud was found for this place.")
    os.environ.setdefault("CURL_CA_BUNDLE", certifi.where())
    try:
        with ThreadPoolExecutor(4) as pool:
            best = None
            for i in range(0, len(items), 4):  # newest first, four at a time
                group = items[i : i + 4]
                maps = pool.map(lambda it: _read(_href(it, "scl"), lon, lat, size_m), group)
                for it, got in zip(group, maps):
                    if got is None or (got[0] == 0).any():  # outside the tile, or on the swath edge
                        continue
                    cloudy = np.isin(got[0], CLOUDY)
                    if best is None or cloudy.mean() < best[1].mean():
                        best = (it, cloudy)
                    if cloudy.mean() < CLEAR:
                        break
                if best and best[1].mean() < CLEAR:
                    break
            if best is None:
                raise InputError("No recent image covers this whole area. Move the point slightly or use a smaller area.")
            it, cloudy = best
            got = list(pool.map(lambda n: _read(_href(it, n), lon, lat, size_m), ASSETS))
    except RasterioIOError as e:
        raise FetchError("The satellite image could not be downloaded. Try again in a minute.") from e
    bands, (_, crs, tr) = [g[0] for g in got], got[0]
    a = np.stack(bands)
    a[:, cloudy.repeat(2, 0).repeat(2, 1)] = 0
    p = it["properties"]
    # Earth Search stores baseline >= 04.00 values with the +1000 offset already removed.
    if not p.get("earthsearch:boa_offset_applied", True) and float(p.get("s2:processing_baseline", 0)) >= 4:
        a = np.where(a > 0, np.maximum(a.astype("i4") - 1000, 1), 0).astype("u2")
    with rasterio.open(out, "w", driver="GTiff", width=a.shape[2], height=a.shape[1], count=4, dtype="uint16", crs=crs,
                       transform=tr, nodata=0, compress="deflate") as f:
        f.write(a)
        f.descriptions = BANDS
        f.update_tags(S2_ID=it["id"], ACQUIRED=p["datetime"], SOURCE="Contains modified Copernicus Sentinel data")
    return dict(id=it["id"], date=p["datetime"][:10], cloud=round(float(cloudy.mean()), 4))
