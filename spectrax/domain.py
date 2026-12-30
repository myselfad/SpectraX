"""Does a scene resemble the training data?

Calibration only holds for data like the regions it was measured on. Each 1.1 km block is
described by the brightness and fine texture of its four bands, and compared with the
training regions by Mahalanobis distance. A scene is reported by how many training regions
are more ordinary than its median block; beyond the 99th percentile a block is unfamiliar.

    python -m spectrax.domain     # writes weights/domain.json, prints the rate on test regions
"""

import json
from pathlib import Path

import numpy as np
import rasterio
import torch

from . import geo
from .degrade import lowpass

BLOCK = 112
DEFAULT = Path(__file__).resolve().parent.parent / "weights/domain.json"


def describe(lr: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """[4,H,W] reflectance -> 8 numbers: log mean and log fine-texture amplitude per band."""
    x = torch.from_numpy(np.ascontiguousarray(lr))[None].float()
    hp = (x - lowpass(x, 2.0))[0].numpy()
    m = np.ones(lr.shape[1:], bool) if valid is None else valid
    return np.log(np.concatenate([lr[:, m].mean(1).clip(1e-3), hp[:, m].std(1).clip(1e-5)]))


def distance(d, model):
    z = np.atleast_2d(d) - np.array(model["mean"])
    return np.sqrt(np.einsum("ij,jk,ik->i", z, np.array(model["precision"]), z))


def check(path, band_order, scale, offset, model_path=DEFAULT) -> dict | None:
    """Share of blocks that look unlike the training data. None when no model is available."""
    if not Path(model_path).exists():
        return None
    model = json.loads(Path(model_path).read_text())
    ds = []
    with rasterio.open(path) as src:
        h, w = min(BLOCK, src.height), min(BLOCK, src.width)
        for y in range(0, src.height - h + 1, h):
            for x in range(0, src.width - w + 1, w):
                a, m = geo.read_window(src, band_order, y, x, h, w, scale, offset)
                if m.mean() > 0.5:
                    ds.append(describe(a, m))
    if not ds:
        return None
    d = distance(np.stack(ds), model)
    return dict(blocks=len(d), unfamiliar=round(float((d > model["threshold"]).mean()), 4),
                more_unusual_than=round(float(np.searchsorted(model["quantiles"], np.median(d)) / len(model["quantiles"])), 3))


def main():
    from .data import PairCache

    def table(split):
        c = PairCache("data/cache", split)
        return np.stack([describe(c.lr[r["index"]].astype("f4") / 1e4) for r in c.rois])

    a = table("train")
    model = dict(mean=a.mean(0).tolist(), precision=np.linalg.inv(np.cov(a.T)).tolist())
    own = distance(a, model)
    model["threshold"] = float(np.percentile(own, 99))
    model["quantiles"] = np.percentile(own, np.linspace(0, 100, 201)).tolist()
    t = distance(table("test"), model)
    model["test_unfamiliar_rate"] = float((t > model["threshold"]).mean())
    DEFAULT.write_text(json.dumps(model))
    print(f"threshold {model['threshold']:.2f}; {model['test_unfamiliar_rate']:.1%} of unseen US test regions are flagged")


if __name__ == "__main__":
    main()
