import numpy as np
import pytest
import rasterio
import torch

from spectrax import geo
from spectrax.degrade import upsample
from spectrax.pipeline import Cancelled, starts


@pytest.mark.parametrize("n,t,o", [(40, 32, 8), (100, 32, 8), (57, 32, 8), (32, 32, 8), (20, 32, 8), (57, 32, 0)])
def test_tiles_cover_everything(n, t, o):
    s = starts(n, t, o)
    seen = np.zeros(n, bool)
    for a in s:
        seen[a : a + t] = True
    assert seen.all() and s[-1] + min(t, n) == n and s == sorted(set(s))


def test_georeferencing_and_nodata(engine, scene, tmp_path):
    src = scene(75, 90, nodata_block=True)
    r = engine.process(src, tmp_path / "o", passes=2, tile=32, overlap=8)
    assert r["geospatial"]["passed"], r["geospatial"]
    assert r["reference_metrics"] is None
    with rasterio.open(src) as a, rasterio.open(tmp_path / "o/sr.tif") as b:
        assert b.crs == a.crs and b.bounds == a.bounds and b.res == (2.5, 2.5)
        big = (a.read(1) == 0).repeat(4, 0).repeat(4, 1)
        assert np.array_equal((b.read() == 0).all(0), big)
    with rasterio.open(tmp_path / "o/uncertainty.tif") as u:
        d = u.read()
        assert (d[:, big] == u.nodata).all() and (d[:, ~big] >= 0).all()
    assert sum(r["reliability"][k] for k in ("low", "moderate", "high")) == pytest.approx(1, abs=1e-3)


def test_blending_reproduces_content_without_seams(engine, scene, tmp_path, monkeypatch):
    """With a tile function that is exact, stitching must return exactly that function."""

    def fake(lr, passes, seed):
        out = np.zeros((14, lr.shape[1] * 4, lr.shape[2] * 4), "f4")
        out[:4] = lr.repeat(4, 1).repeat(4, 2)
        out[9] = 0.5
        return out

    monkeypatch.setattr(engine, "run_tile", fake)
    src = scene(83, 71)
    engine.process(src, tmp_path / "o", passes=2, tile=32, overlap=8)
    with rasterio.open(src) as a, rasterio.open(tmp_path / "o/sr.tif") as b:
        diff = b.read().astype(int) - a.read().repeat(4, 1).repeat(4, 2).astype(int)
    assert np.abs(diff).max() <= 1


def test_offset_and_band_order(engine, scene, tmp_path):
    src = scene(32, 32, desc=("B08", "B04", "B03", "B02"))
    assert geo.inspect(src).band_order == [4, 3, 2, 1]
    engine.process(src, tmp_path / "o", passes=2, offset=-100.0)
    with rasterio.open(src) as a, rasterio.open(tmp_path / "o/sr.tif") as b:
        lr = torch.from_numpy((a.read([4, 3, 2, 1]).astype("f4") - 100) / 1e4)[None]
        got = b.read().astype("f4") / 1e4
        assert np.abs(got.mean((1, 2)) - upsample(lr)[0].mean((1, 2)).numpy()).max() < 0.05


def test_inspection_warnings_and_errors(scene, tmp_path):
    assert any("processing baseline" in w for w in _shifted(scene).warnings)
    assert any("20 m" in w for w in geo.inspect(scene(px=20, name="b.tif")).warnings)
    with pytest.raises(geo.InputError, match="Four are needed"):
        geo.inspect(scene(count=3, name="c.tif"))
    with pytest.raises(geo.InputError, match="minimum"):
        geo.inspect(scene(8, 8, name="d.tif"))
    bad = tmp_path / "x.tif"
    bad.write_bytes(b"not a tiff")
    with pytest.raises(geo.InputError, match="could not be read"):
        geo.inspect(bad)


def _shifted(scene):
    p = scene(name="a.tif")
    with rasterio.open(p, "r+") as f:
        f.write(f.read() + 1000)
    return geo.inspect(p)


def test_cancel(engine, scene, tmp_path):
    with pytest.raises(Cancelled):
        engine.process(scene(), tmp_path / "o", passes=2, cancelled=lambda: True)


def test_familiarity_separates_ordinary_from_strange(scene, tmp_path):
    import json

    from spectrax import domain

    rng = np.random.default_rng(0)
    train = np.stack([domain.describe(rng.normal(0.2, 0.01 * (1 + rng.random()), (4, 40, 56)).astype("f4")) for _ in range(200)])
    model = dict(mean=train.mean(0).tolist(), precision=np.linalg.inv(np.cov(train.T)).tolist())
    d = domain.distance(train, model)
    model.update(threshold=float(np.percentile(d, 99)), quantiles=np.sort(d).tolist())
    (tmp_path / "d.json").write_text(json.dumps(model))
    r = domain.check(scene(), [1, 2, 3, 4], 1e4, 0, tmp_path / "d.json")
    assert r["unfamiliar"] == 1 and r["more_unusual_than"] == 1
    assert (domain.distance(train, model) > model["threshold"]).mean() <= 0.02
    assert domain.check(scene(), [1, 2, 3, 4], 1e4, 0, tmp_path / "missing.json") is None
