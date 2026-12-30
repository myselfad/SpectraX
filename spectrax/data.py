"""Training batches from the cache written by `spectrax.prepare`."""

import json
from pathlib import Path

import numpy as np
import torch

from .degrade import MTF_RANGE, add_sensor_noise, degrade, upsample
from .prepare import HR, LR


class PairCache:
    def __init__(self, root, split: str):
        root = Path(root)
        index = json.loads((root / "index.json").read_text())
        n = len(index["rois"])
        self.summary = index["summary"]
        self.rois = [r for r in index["rois"] if r["split"] == split]
        self.lr = np.memmap(root / "lr.bin", "u2", "r", shape=(n, 4, LR, LR))
        self.hr = np.memmap(root / "hr.bin", "u1", "r", shape=(n, 4, HR, HR))
        self.field = np.memmap(root / "field.bin", "i2", "r", shape=(n, 4, LR, LR))

    def __len__(self):
        return len(self.rois)

    def crop(self, i, y=0, x=0, size=LR):
        r = self.rois[i]
        k, s = r["index"], (slice(None), slice(y, y + size), slice(x, x + size))
        t = (slice(None), slice(4 * y, 4 * (y + size)), slice(4 * x, 4 * (x + size)))
        g = np.asarray(r["gain"], "f4"), np.asarray(r["offset"], "f4")
        return self.lr[k][s].astype("f4"), self.hr[k][t].astype("f4"), self.field[k][s].astype("f4"), *g

    def batch(self, items, device):
        """items: list of (i, y, x, size) -> LR and harmonised HR reflectance tensors."""
        cols = [torch.from_numpy(np.stack(c)).to(device) for c in zip(*(self.crop(*it) for it in items))]
        lr, hr, field, gain, off = cols
        hr = hr * gain[..., None, None] + off[..., None, None] + upsample(field / 1e4)
        return lr / 1e4, hr.clamp(0, 1.5)

    def random_batch(self, rng, bs, size, device, synthetic_fraction=0.3):
        """Real S2/NAIP pairs, mixed with sensor-model pairs that are perfectly registered."""
        items = [
            (int(rng.integers(len(self))), *map(int, rng.integers(0, LR - size + 1, 2)), size) for _ in range(bs)
        ]
        lr, hr = self.batch(items, device)
        n = int(rng.binomial(bs, synthetic_fraction))
        if n:
            lr[:n] = add_sensor_noise(degrade(hr[:n], mtf=float(rng.uniform(*MTF_RANGE))))
        if rng.random() < 0.5:
            lr, hr = lr.flip(3), hr.flip(3)
        if rng.random() < 0.5:
            lr, hr = lr.flip(2), hr.flip(2)
        if rng.random() < 0.5:
            lr, hr = lr.transpose(2, 3), hr.transpose(2, 3)
        return lr.contiguous(), hr.contiguous()
