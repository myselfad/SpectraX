"""Sensor-aware 2.5 m -> 10 m observation model for Sentinel-2.

The point spread function is a Gaussian parameterised by its MTF at the 10 m Nyquist
frequency. ESA reports roughly 0.2-0.35 for the 10 m bands, so 0.3 is the nominal value
and training samples a range around it.
"""

import math

import torch
import torch.nn.functional as F

from . import SCALE

NOMINAL_MTF = 0.3
MTF_RANGE = (0.2, 0.4)


def sigma_from_mtf(mtf: float, scale: int = SCALE) -> float:
    """Gaussian sigma in HR pixels whose MTF equals `mtf` at the LR Nyquist frequency."""
    f = 1.0 / (2 * scale)
    return math.sqrt(-math.log(mtf) / (2 * math.pi**2 * f**2))


def _kernel(mtf: float, scale: int, device, dtype) -> torch.Tensor:
    # Even width, so the kernel is centred on the LR pixel (between HR pixels).
    # A kernel centred on an HR pixel would introduce a half-pixel geographic shift.
    half = 2 * scale
    x = torch.arange(-half, half, device=device, dtype=dtype) + 0.5
    k = torch.exp(-(x**2) / (2 * sigma_from_mtf(mtf, scale) ** 2))
    return k / k.sum()


def degrade(hr: torch.Tensor, mtf: float = NOMINAL_MTF, scale: int = SCALE) -> torch.Tensor:
    """[B,C,4H,4W] -> [B,C,H,W]: PSF blur then sampling at LR pixel centres."""
    c = hr.shape[1]
    k = _kernel(mtf, scale, hr.device, hr.dtype)
    pad = (len(k) - scale) // 2
    x = F.pad(hr, (pad, pad, pad, pad), mode="replicate")
    x = F.conv2d(x, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), stride=(1, scale), groups=c)
    return F.conv2d(x, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), stride=(scale, 1), groups=c)


def add_sensor_noise(lr: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """Signal-dependent noise (shot + read) at a level typical of S2 10 m bands (SNR > 100)."""
    std = torch.sqrt(1e-6 + 2.5e-5 * lr.clamp(min=0) * 0.2)
    return lr + std * torch.randn(lr.shape, device=lr.device, dtype=lr.dtype, generator=gen)


def upsample(lr: torch.Tensor, scale: int = SCALE) -> torch.Tensor:
    """Bicubic upsampling, registered so that the geographic extent is unchanged."""
    return F.interpolate(lr, scale_factor=scale, mode="bicubic", align_corners=False)


def lowpass(x: torch.Tensor, sigma: float) -> torch.Tensor:
    r = int(math.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-(t**2) / (2 * sigma**2))
    k = k / k.sum()
    c = x.shape[1]
    x = F.pad(x, (r, r, r, r), mode="replicate")
    x = F.conv2d(x, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(x, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
