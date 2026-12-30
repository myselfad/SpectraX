"""Uncertainty estimation and calibration.

Two sources are combined:
  * epistemic: disagreement between N fixed sub-networks (Monte Carlo DropPath);
  * aleatoric: the Laplace scale predicted by the network's second head.

Raw values are model outputs, not error bars. `calibrate` measures, on validation regions,
the multiplier q for which |error| <= q * u holds for 90% of pixels (split conformal), and
fits the reliability model. Both are then tested on unseen test regions.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .degrade import degrade, lowpass, upsample
from .metrics import sam_map
from .model import subnetwork

FEATURES = ("aleatoric", "epistemic", "observation", "spectral", "spatial")
FEATURE_LABELS = {
    "aleatoric": "Predicted error scale",
    "epistemic": "Sub-network disagreement",
    "observation": "Mismatch with the Sentinel-2 observation",
    "spectral": "Spectral shift from the input",
    "spatial": "Detail added by the model",
}


@dataclass
class Prediction:
    sr: torch.Tensor  # [B,4,4H,4W] reflectance
    epistemic: torch.Tensor  # [B,4,4H,4W] standard deviation over sub-networks
    aleatoric: torch.Tensor  # [B,4,4H,4W] predicted Laplace scale


@torch.no_grad()
def predict(model, lr, passes: int = 8, seed: int = 0) -> Prediction:
    """Deterministic reconstruction plus `passes` stochastic passes for the epistemic term."""
    sr, log_b = model(lr)
    mean, m2 = torch.zeros_like(sr), torch.zeros_like(sr)
    for i in range(passes):  # Welford: constant memory in the number of passes
        with subnetwork(model, seed + i):
            y = model(lr, with_scale=False)[0]
        delta = y - mean
        mean = mean + delta / (i + 1)
        m2 = m2 + delta * (y - mean)
    std = (m2 / max(1, passes - 1)).clamp(min=0).sqrt()
    return Prediction(sr, std, log_b.exp())


def observation_residual(sr, lr):
    """Signed difference on the 10 m grid between the re-degraded output and the input."""
    return degrade(sr) - lr


def risk_features(p: Prediction, lr) -> torch.Tensor:
    """[B,5,4H,4W] raw indicators, in FEATURES order. None of them needs a reference image."""
    base = upsample(lr)
    obs = observation_residual(p.sr, lr).abs().mean(1, keepdim=True)
    return torch.cat(
        [
            p.aleatoric.mean(1, keepdim=True),
            p.epistemic.mean(1, keepdim=True),
            F.interpolate(obs, scale_factor=4, mode="nearest"),
            sam_map(p.sr, base)[:, None],
            lowpass((p.sr - base).abs().mean(1, keepdim=True), 2.0),
        ],
        1,
    )


class Calibration:
    """Conformal factors and a logistic reliability model, serialisable to JSON."""

    def __init__(self, d: dict):
        self.d = d

    def combined(self, p: Prediction) -> torch.Tensor:
        """Per-band uncertainty: Laplace scale and sub-network std added in quadrature."""
        return (2 * p.aleatoric**2 + p.epistemic**2).sqrt()

    def half_width(self, p: Prediction) -> torch.Tensor:
        """Half-width of the calibrated 90% interval, in reflectance, per band."""
        q = torch.tensor(self.d["q90"], device=p.sr.device, dtype=p.sr.dtype).view(1, -1, 1, 1)
        return self.combined(p) * q

    def reliability(self, features) -> torch.Tensor:
        """[B,1,...] calibrated probability that the pixel error is within tolerance."""
        x = torch.log(features.clamp(min=1e-6))
        mu, sd, w = (features.new_tensor(self.d[k]).view(1, -1, 1, 1) for k in ("mean", "std", "weights"))
        return torch.sigmoid((((x - mu) / sd) * w).sum(1, keepdim=True) + self.d["bias"])


def fit_logistic(x: torch.Tensor, y: torch.Tensor, l2: float = 1e-3):
    """Logistic regression by Newton's method. x: [N,F] log-features, y: [N] in {0,1}."""
    x, y = x.double(), y.double()
    mu, sd = x.mean(0), x.std(0).clamp(min=1e-6)
    a = torch.cat([(x - mu) / sd, torch.ones(len(x), 1, dtype=torch.double)], 1)
    w = torch.zeros(a.shape[1], dtype=torch.double)
    reg = l2 * torch.eye(len(w), dtype=torch.double)
    reg[-1, -1] = 0
    for _ in range(30):
        p = torch.sigmoid(a @ w)
        g = a.T @ (p - y) / len(y) + reg @ w
        h = (a * (p * (1 - p))[:, None]).T @ a / len(y) + reg
        step = torch.linalg.solve(h, g)
        w = w - step
        if step.abs().max() < 1e-8:
            break
    return dict(mean=mu.tolist(), std=sd.tolist(), weights=w[:-1].tolist(), bias=float(w[-1]))


def expected_calibration_error(prob, y, bins=10):
    idx = (prob * bins).long().clamp(0, bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            conf, acc, frac = float(prob[m].mean()), float(y[m].float().mean()), float(m.float().mean())
            rows.append(dict(predicted=conf, observed=acc, fraction=frac))
            ece += frac * abs(conf - acc)
    return ece, rows


def sparsification(unc, err, steps=20):
    """Remaining mean error as the most uncertain pixels are removed.

    AUSE is the area between the curve for `unc` and the oracle that sorts by true error,
    normalised so that a random ordering scores 1 and the oracle scores 0.
    """
    n = len(err)

    def curve(order):
        c = torch.cumsum(err[order], 0)
        return [float(c[int(n * (1 - k / steps)) - 1] / int(n * (1 - k / steps))) / float(err.mean())
                for k in range(steps)]

    ours, oracle = curve(torch.argsort(unc)), curve(torch.argsort(err))
    ause = sum(a - b for a, b in zip(ours, oracle)) / sum(1 - b for b in oracle)
    return dict(ause=ause, curve=ours, oracle=oracle)


def spearman(a, b):
    ra, rb = (torch.argsort(torch.argsort(t)).double() for t in (a, b))
    return float(torch.corrcoef(torch.stack([ra, rb]))[0, 1])
