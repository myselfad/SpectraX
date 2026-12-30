"""Tiled, streaming inference for scenes of any size.

Tiles overlap and are blended with linear ramps. Only one row of tiles is held in memory:
finished lines are flushed to disk, so memory depends on scene width and not on height.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.windows import Window

from . import BANDS, SCALE, __version__, domain, geo
from .model import best_device, load_checkpoint
from .uncertainty import FEATURES, Calibration, observation_residual, predict, risk_features

HIGH, LOW = 0.8, 0.5  # reliability class limits
NODATA_F = -9999.0
# channel layout of the blended accumulator
_SR, _HW, _EPI, _REL, _OBS, _N = slice(0, 4), slice(4, 8), 8, 9, slice(10, 14), 14


class Cancelled(Exception):
    pass


def starts(n, tile, overlap):
    if n <= tile:
        return [0]
    s = list(range(0, n - tile, tile - overlap))
    return [*s, n - tile]




class Engine:
    def __init__(self, checkpoint="weights/spectrax_x4.pt", calibration="weights/calibration.json", device=None):
        device = device or os.environ.get("SPECTRAX_DEVICE")
        self.device = torch.device(device) if device else best_device()
        self.model, self.meta = load_checkpoint(checkpoint, self.device)
        self.calibration = Calibration(json.loads(Path(calibration).read_text()))
        sha = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
        if self.calibration.d["checkpoint_sha256"] != sha:
            raise RuntimeError("calibration.json was made for a different checkpoint; run spectrax.calibrate")
        self.sha = sha

    def info(self):
        c = self.model.cfg
        return dict(
            name="SpectraX SwinIR x4", bands=list(BANDS), checkpoint=self.sha[:12], device=str(self.device),
            parameters=sum(p.numel() for p in self.model.parameters()), embed_dim=c.embed_dim, depths=list(c.depths),
            drop_path=c.drop_path, train_steps=self.meta.get("step"), version=__version__,
        )

    def run_tile(self, lr: np.ndarray, passes: int, seed: int) -> np.ndarray:
        x = torch.from_numpy(lr)[None].to(self.device)
        p = predict(self.model, x, passes, seed)
        cal = self.calibration
        obs = observation_residual(p.sr, x).repeat_interleave(SCALE, 2).repeat_interleave(SCALE, 3)
        out = torch.cat(
            [p.sr, cal.half_width(p), p.epistemic.mean(1, keepdim=True), cal.reliability(risk_features(p, x)), obs], 1
        )
        return out[0].float().cpu().numpy()

    def process(self, src_path, out_dir, *, band_order=None, scale=None, offset=None, passes=8, tile=128, overlap=16,
                seed=0, progress=lambda stage, frac: None, cancelled=lambda: False) -> dict:
        """Super-resolve a GeoTIFF. Writes sr.tif, uncertainty.tif, reliability.tif, report.json."""
        t0 = time.time()
        progress("validating", 0.0)
        info = geo.inspect(src_path)
        order = band_order or info.band_order
        if len(order) != 4 or len(set(order)) != 4 or not all(1 <= b <= info.count for b in order):
            raise geo.InputError("Band order must be four different band numbers present in the file.")
        scale = scale if scale is not None else info.suggested_scale
        offset = offset if offset is not None else info.suggested_offset
        if passes < 2:
            raise ValueError("at least 2 passes are needed to estimate variance")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stats = _Stats()
        with rasterio.open(src_path) as src:
            H, W = src.height, src.width
            ys, xs = starts(H, tile, overlap), starts(W, tile, overlap)
            th, tw = min(tile, H), min(tile, W)
            progress("tiling", 0.0)
            prof_sr = geo.output_profile(src, 4, "uint16", 0)
            prof_f = geo.output_profile(src, 5, "float32", NODATA_F)
            prof_r = geo.output_profile(src, 1, "float32", NODATA_F)
            with (rasterio.open(out_dir / "sr.tif", "w", **prof_sr) as f_sr,
                  rasterio.open(out_dir / "uncertainty.tif", "w", **prof_f) as f_un,
                  rasterio.open(out_dir / "reliability.tif", "w", **prof_r) as f_re):
                f_sr.descriptions = BANDS
                f_sr.scales, f_sr.offsets = (1e-4,) * 4, (0.0,) * 4
                f_sr.update_tags(
                    SOFTWARE=f"SpectraX {__version__}", MODEL=self.sha[:12],
                    NOTE="Output grid spacing is not verified ground resolution. Reflectance = DN / 10000.",
                )
                f_un.descriptions = (*(f"{b} 90% interval half-width" for b in BANDS), "sub-network std (band mean)")
                f_re.descriptions = ("probability that error is within tolerance",)
                acc = np.zeros((_N, th * SCALE, W * SCALE), "f4")
                wgt = np.zeros((th * SCALE, W * SCALE), "f4")
                done, total = 0, len(ys) * len(xs)
                for i, y in enumerate(ys):
                    prev_o = ys[i - 1] + th - y if i else 0
                    next_o = y + th - ys[i + 1] if i + 1 < len(ys) else 0
                    wy = _edge(th, prev_o, next_o)
                    for j, x in enumerate(xs):
                        if cancelled():
                            raise Cancelled
                        a, m = geo.read_window(src, order, y, x, th, tw, scale, offset)
                        wx = _edge(tw, xs[j - 1] + tw - x if j else 0, x + tw - xs[j + 1] if j + 1 < len(xs) else 0)
                        w = wy[:, None] * wx[None]
                        s = slice(x * SCALE, (x + tw) * SCALE)
                        if m.any():
                            acc[:, :, s] += self.run_tile(a, passes, seed) * w
                        wgt[:, s] += w
                        done += 1
                        progress("super-resolution", done / total)
                    y_end = ys[i + 1] if i + 1 < len(ys) else H
                    n = (y_end - y) * SCALE
                    block = acc[:, :n] / wgt[None, :n]
                    lr, m = geo.read_window(src, order, y, 0, y_end - y, W, scale, offset)
                    self._flush(block, lr, m, y, (f_sr, f_un, f_re), stats)
                    rest = th * SCALE - n
                    acc[:, :rest], wgt[:rest] = acc[:, n:].copy(), wgt[n:].copy()
                    acc[:, rest:], wgt[rest:] = 0, 0
        progress("validating output", 1.0)
        report = dict(
            created=datetime.now(UTC).isoformat(timespec="seconds"), seconds=round(time.time() - t0, 2),
            model=self.info(),
            settings=dict(passes=passes, tile=tile, overlap=overlap, seed=seed, band_order=order,
                          reflectance_scale=scale, reflectance_offset=offset),
            input=dict(width=W, height=H, pixel_size=info.pixel_size, crs=info.crs, valid_fraction=info.valid_fraction),
            output=dict(width=W * SCALE, height=H * SCALE, pixel_size=[p / SCALE for p in info.pixel_size], factor=SCALE),
            geospatial=check_alignment(src_path, out_dir / "sr.tif"),
            **stats.summary(self.calibration.d),
            familiarity=domain.check(src_path, order, scale, offset),
            reference_metrics=None,
            notes=[
                "Output pixel spacing is a grid property, not proof of resolved ground detail.",
                "Observation consistency shows agreement with the input. It does not prove that added detail is real.",
                "PSNR, SSIM, SAM and ERGAS need a high-resolution reference, which an uploaded scene does not have.",
            ],
        )
        (out_dir / "report.json").write_text(json.dumps(report, indent=2))
        return report

    def _flush(self, block, lr, m, y, files, stats):
        big = m.repeat(SCALE, 0).repeat(SCALE, 1)
        win = Window(0, y * SCALE, block.shape[2], block.shape[1])
        sr = np.clip(np.rint(block[_SR] * 1e4), 1, 65535).astype("u2")
        sr[:, ~big] = 0
        files[0].write(sr, window=win)
        un = np.concatenate([block[_HW], block[_EPI][None]])
        un[:, ~big] = NODATA_F
        files[1].write(un, window=win)
        rel = block[_REL].copy()
        rel[~big] = NODATA_F
        files[2].write(rel[None], window=win)
        stats.add(block, lr, m, big)


def _edge(n, prev_overlap, next_overlap):
    w = np.ones(n * SCALE, "f4")
    for o, end in ((prev_overlap * SCALE, False), (next_overlap * SCALE, True)):
        if o:
            r = (np.arange(o, dtype="f4") + 0.5) / o
            if end:
                w[-o:] = np.minimum(w[-o:], r[::-1])
            else:
                w[:o] = np.minimum(w[:o], r)
    return w


class _Stats:
    """Scene statistics accumulated while streaming."""

    def __init__(self):
        self.n_lr = self.n_hr = 0
        self.abs = np.zeros(4)
        self.sq = np.zeros(4)
        self.sum = np.zeros(4)
        self.angle = 0.0
        self.hw = np.zeros(4)
        self.hw_max = 0.0
        self.epi = 0.0
        self.rel = 0.0
        self.hist = np.zeros(20, "i8")
        self.classes = np.zeros(3, "i8")

    def add(self, block, lr, m, big):
        if not m.any():
            return
        obs = block[_OBS][:, ::SCALE, ::SCALE][:, m]
        x = lr[:, m]
        self.n_lr += x.shape[1]
        self.abs += np.abs(obs).sum(1)
        self.sq += (obs.astype("f8") ** 2).sum(1)
        self.sum += obs.sum(1)
        y = x + obs
        cos = (x * y).sum(0) / np.maximum(np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0), 1e-9)
        self.angle += float(np.degrees(np.arccos(np.clip(cos, -1, 1))).sum())
        hw, r = block[_HW][:, big], block[_REL][big]
        self.n_hr += r.size
        self.hw += hw.sum(1, dtype="f8")
        self.hw_max = max(self.hw_max, float(hw.mean(0).max()))
        self.epi += float(block[_EPI][big].sum(dtype="f8"))
        self.rel += float(r.sum(dtype="f8"))
        self.hist += np.histogram(r, 20, (0, 1))[0]
        self.classes += [(r < LOW).sum(), ((r >= LOW) & (r < HIGH)).sum(), (r >= HIGH).sum()]

    def summary(self, cal):
        nl, nh = self.n_lr, self.n_hr
        rmse = np.sqrt(self.sq / nl)
        return dict(
            uncertainty=dict(
                mean_half_width=dict(zip(BANDS, (self.hw / nh).round(5).tolist())),
                mean=round(float(self.hw.mean() / nh), 5), max=round(self.hw_max, 5),
                mean_subnetwork_std=round(self.epi / nh, 6), nominal_coverage=0.9,
            ),
            reliability=dict(
                mean=round(self.rel / nh, 4), tolerance=cal["tolerance"],
                low=round(float(self.classes[0] / nh), 4), moderate=round(float(self.classes[1] / nh), 4),
                high=round(float(self.classes[2] / nh), 4), limits=dict(low=LOW, high=HIGH),
                histogram=(self.hist / nh).round(5).tolist(),
                weights=dict(zip(FEATURES, (round(w, 3) for w in cal["weights"]))),
            ),
            observation_consistency=dict(
                mae=dict(zip(BANDS, (self.abs / nl).round(6).tolist())),
                rmse=dict(zip(BANDS, rmse.round(6).tolist())),
                bias=dict(zip(BANDS, (self.sum / nl).round(6).tolist())),
                mean_rmse=round(float(rmse.mean()), 6), sam_deg=round(self.angle / nl, 4),
            ),
        )


def check_alignment(src_path, out_path) -> dict:
    """Re-open both files and compare what was actually written."""
    with rasterio.open(src_path) as a, rasterio.open(out_path) as b:
        tol = abs(a.transform.a) * 1e-3
        checks = dict(
            crs=a.crs == b.crs,
            extent=all(abs(p - q) <= tol for p, q in zip(a.bounds, b.bounds)),
            pixel_spacing=abs(b.transform.a * SCALE - a.transform.a) < 1e-9 * max(1, abs(a.transform.a)),
            dimensions=(b.width, b.height) == (a.width * SCALE, a.height * SCALE),
            band_count=b.count == 4,
        )
    return dict(passed=all(checks.values()), checks=checks)
