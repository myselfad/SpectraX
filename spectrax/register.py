"""Sub-pixel co-registration of the 2.5 m reference to the Sentinel-2 grid.

SEN2NAIP pairs are typically offset by a few metres: small for Sentinel-2, but one to three
output pixels here. A network trained on randomly offset targets learns to blur. One rigid
shift per region is estimated against the *bicubic* input, never a model output, so the
reference does not favour any learned method.
"""

import torch
import torch.nn.functional as F

from .degrade import lowpass

MAX_SHIFT = 12  # HR pixels


def _band(x):
    return lowpass(x, 2.0) - lowpass(x, 16.0)


def _peak(a, b):
    """Cross-correlation peak of band-passed images -> (dy, dx, correlation)."""
    w = torch.hann_window(a.shape[-1])
    w = w[:, None] * w[None]
    a, b = a * w, b * w
    norm = (a.pow(2).sum((-1, -2), keepdim=True) * b.pow(2).sum((-1, -2), keepdim=True)).sqrt().clamp(min=1e-12)
    r = torch.fft.irfft2(torch.fft.rfft2(a).conj() * torch.fft.rfft2(b)) / norm
    r = torch.fft.fftshift(r.mean(1)[0])
    m, k = r.shape[0] // 2, MAX_SHIFT
    q = r[m - k : m + k + 1, m - k : m + k + 1]
    y, x = divmod(int(q.argmax()), 2 * k + 1)

    def refine(lo, mid, hi):
        d = float(lo - 2 * mid + hi)
        return float(lo - hi) / (2 * d) if d < 0 else 0.0

    dy = refine(q[y - 1, x], q[y, x], q[y + 1, x]) if 0 < y < 2 * k else 0.0
    dx = refine(q[y, x - 1], q[y, x], q[y, x + 1]) if 0 < x < 2 * k else 0.0
    return y - k + dy, x - k + dx, float(q[y, x])


def shift(x: torch.Tensor, dy: float, dx: float, pad: int = 16) -> torch.Tensor:
    """Fourier shift: moves content by (dy, dx) pixels without smoothing it."""
    x = F.pad(x, (pad,) * 4, mode="replicate")
    h, w = x.shape[-2:]
    phase = torch.fft.fftfreq(h)[:, None] * dy + torch.fft.rfftfreq(w)[None] * dx
    return torch.fft.irfft2(torch.fft.rfft2(x) * torch.exp(-2j * torch.pi * phase), s=(h, w))[..., pad:-pad, pad:-pad]


def estimate_shift(hr: torch.Tensor, lr_up: torch.Tensor, rounds: int = 3) -> tuple[float, float, float]:
    """Shift to apply to `hr` so that it matches `lr_up`. Both are [1,C,N,N] on the HR grid."""
    dy = dx = 0.0
    m = 24
    b = _band(lr_up)[..., m:-m, m:-m]
    corr = 0.0
    for _ in range(rounds):  # the parabola fit is slightly biased; iterating removes it
        ey, ex, corr = _peak(_band(shift(hr, dy, dx))[..., m:-m, m:-m], b)
        dy, dx = dy + ey, dx + ex
    return dy, dx, corr
