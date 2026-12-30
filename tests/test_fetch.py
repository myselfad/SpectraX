"""Offline tests: the catalogue and bucket are replaced by local files."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform

from spectrax import fetch, geo


@pytest.fixture
def archive(tmp_path, monkeypatch):
    base = f"{tmp_path}/"
    monkeypatch.setattr(fetch, "BUCKET", base)
    lon, lat = transform("EPSG:32643", "EPSG:4326", [502000], [1998000])

    def item(name, cloud_px=0, edge=False):
        scl = np.full((200, 200), 4, "u1")
        scl[90 : 90 + cloud_px, 90 : 90 + cloud_px] = 9
        if edge:
            scl[:, :110] = 0
        y, x = np.mgrid[:400, :400]
        for a, res, n in ((scl, 20, "scl"), *(((1000 * (b + 1) + x + y).astype("u2"), 10, k) for b, k in enumerate(fetch.ASSETS))):
            with rasterio.open(f"{base}{name}_{n}.tif", "w", driver="GTiff", width=a.shape[1], height=a.shape[0], count=1,
                               dtype=a.dtype, crs="EPSG:32643", transform=from_origin(500000, 2000000, res, res)) as f:
                f.write(a, 1)
        return dict(id=name, properties={"datetime": "2026-12-01T05:00:00Z", "earthsearch:boa_offset_applied": True},
                    assets={n: {"href": f"{base}{name}_{n}.tif"} for n in ("scl", *fetch.ASSETS)})

    return lon[0], lat[0], item


def test_picks_clear_image_and_keeps_georeferencing(archive, monkeypatch, tmp_path):
    lon, lat, item = archive
    items = [item("edge", edge=True), item("cloudy", 20), item("clear")]
    monkeypatch.setattr(fetch, "search", lambda *a, **k: items)
    out = tmp_path / "o.tif"
    assert fetch.fetch(lon, lat, out, 1.28)["id"] == "clear"
    with rasterio.open(out) as s, rasterio.open(tmp_path / "clear_red.tif") as full:
        assert s.shape == (128, 128) and s.res == (10, 10)
        assert np.array_equal(s.read(3), full.read(1, window=full.window(*s.bounds)))
    assert geo.inspect(out).band_order == [1, 2, 3, 4]


def test_clouds_become_nodata(archive, monkeypatch, tmp_path):
    lon, lat, item = archive
    items = [item("cloudy", 20)]
    monkeypatch.setattr(fetch, "search", lambda *a, **k: items)
    r = fetch.fetch(lon, lat, tmp_path / "o.tif", 1.28)
    with rasterio.open(tmp_path / "o.tif") as s:
        assert (s.read() == 0).all(0).mean() == pytest.approx(r["cloud"], abs=1e-4) and r["cloud"] > 0.05


def test_no_images_and_foreign_urls(archive, monkeypatch, tmp_path):
    lon, lat, item = archive
    monkeypatch.setattr(fetch, "search", lambda *a, **k: [])
    with pytest.raises(geo.InputError, match="No Sentinel-2 image"):
        fetch.fetch(lon, lat, tmp_path / "o.tif")
    bad = item("x")
    bad["assets"]["scl"]["href"] = "http://169.254.169.254/x.tif"
    monkeypatch.setattr(fetch, "search", lambda *a, **k: [bad])
    with pytest.raises(fetch.FetchError, match="unexpected"):
        fetch.fetch(lon, lat, tmp_path / "o.tif")


def test_temporary_read_errors_are_retried(archive, monkeypatch, tmp_path):
    lon, lat, item = archive
    items, real, failed = [item("clear")], rasterio.open, set()

    def flaky(path, *a, **k):
        if not a and str(path).endswith("_red.tif") and path not in failed:
            failed.add(path)
            raise rasterio.errors.RasterioIOError("temporary")
        return real(path, *a, **k)

    monkeypatch.setattr(fetch, "search", lambda *a, **k: items)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    monkeypatch.setattr(fetch.rasterio, "open", flaky)
    assert fetch.fetch(lon, lat, tmp_path / "o.tif", 1.28)["id"] == "clear" and failed
