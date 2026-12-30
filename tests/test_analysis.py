import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_origin

from spectrax import analysis
from spectrax.geo import InputError


def result(tmp_path, name, nir, half=0.01, x0=500000):
    d = tmp_path / name
    d.mkdir()
    kw = dict(driver="GTiff", width=80, height=60, crs="EPSG:32643", transform=from_origin(x0, 2000000, 2.5, 2.5))
    sr = np.full((4, 60, 80), 1000, "u2")
    sr[3] = nir
    with rasterio.open(d / "sr.tif", "w", count=4, dtype="uint16", nodata=0, **kw) as f:
        f.write(sr)
    for n, c, v in (("uncertainty", 5, half), ("reliability", 1, 0.9)):
        with rasterio.open(d / f"{n}.tif", "w", count=c, dtype="float32", nodata=-9999, **kw) as f:
            f.write(np.full((c, 60, 80), v, "f4"))
    return d


def test_change_counts_only_what_exceeds_the_error(tmp_path):
    nir = np.full((60, 80), 3000)
    nir[:30] = 1200  # top half loses vegetation: NDVI 0.5 -> 0.09
    a, b = result(tmp_path, "a", 3000), result(tmp_path, "b", nir)
    r = analysis.change(a, b, tmp_path / "c.png")
    assert (r["loss"], r["gain"], r["rejected"]) == (0.5, 0, 0)
    assert r["loss_ha"] == pytest.approx(30 * 80 * 6.25 / 1e4)
    assert np.asarray(Image.open(tmp_path / "c.png"))[:30, :, 3].min() == 255
    c, d = result(tmp_path, "c", 3000, 0.2), result(tmp_path, "d", nir, 0.2)
    r = analysis.change(c, d, tmp_path / "c.png")
    assert (r["loss"], r["rejected"]) == (0, 0.5)  # same change, but within the error range


def test_ndvi_error_matches_simulation():
    rng = np.random.default_rng(0)
    r, n = 0.08 + rng.normal(0, 0.004, 200000), 0.3 + rng.normal(0, 0.01, 200000)
    sim = np.std((n - r) / (n + r))
    _, e = analysis.ndvi_with_error(np.array([0, 0, 0.08, 0.3]), np.array([0, 0, 0.004, 0.01]))
    assert e == pytest.approx(sim, rel=0.03)


def test_different_grids_are_refused(tmp_path):
    with pytest.raises(InputError, match="same grid"):
        analysis.change(result(tmp_path, "a", 3000), result(tmp_path, "b", 3000, x0=500010), tmp_path / "c.png")


def test_region(tmp_path):
    a = result(tmp_path, "a", 3000)
    r = analysis.region(a, 50, 40, 10, 20)  # corners in any order
    assert r["box"] == [10, 20, 50, 40] and r["area_ha"] == pytest.approx(0.5) and r["vegetation"] == 1
    with pytest.raises(InputError, match="larger"):
        analysis.region(a, 5, 5, 5, 5)
