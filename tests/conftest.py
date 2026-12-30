import hashlib
import json

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

from spectrax.model import ModelConfig, SwinIR, save_checkpoint
from spectrax.pipeline import Engine


@pytest.fixture(scope="session")
def engine(tmp_path_factory):
    """A tiny randomly initialised network: enough to test plumbing, not quality."""
    d = tmp_path_factory.mktemp("w")
    torch.manual_seed(0)
    m = SwinIR(ModelConfig(embed_dim=12, depths=(2, 2), heads=2, drop_path=0.4))
    torch.nn.init.normal_(m.conv_last.weight, std=0.02)
    save_checkpoint(d / "m.pt", m, step=0)
    cal = dict(checkpoint_sha256=hashlib.sha256((d / "m.pt").read_bytes()).hexdigest(), passes=2, q90=[1.0] * 4,
               tolerance=0.02, mean=[0.0] * 5, std=[1.0] * 5, weights=[-0.1] * 5, bias=0.0)
    (d / "c.json").write_text(json.dumps(cal))
    return Engine(d / "m.pt", d / "c.json", device="cpu")


@pytest.fixture
def scene(tmp_path):
    def make(h=40, w=56, name="s.tif", nodata_block=False, count=4, crs="EPSG:32643", desc=None, dtype="uint16", px=10):
        y, x = np.mgrid[:h, :w]
        a = np.stack([600 + 300 * b + 200 * np.sin(x / 5 + b) + 150 * np.cos(y / 4) for b in range(count)]).astype(dtype)
        if nodata_block:
            a[:, 5:12, 8:20] = 0
        p = tmp_path / name
        with rasterio.open(p, "w", driver="GTiff", width=w, height=h, count=count, dtype=dtype, crs=crs, nodata=0,
                           transform=from_origin(500000, 2000000, px, px)) as f:
            f.write(a)
            if desc:
                f.descriptions = desc
        return p

    return make
