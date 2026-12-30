"""Image quality metrics. Inputs are reflectance tensors [B,C,H,W].

PEAK is the dynamic range for PSNR and SSIM. Land reflectance rarely exceeds 0.4; using
1.0 would add about 8 dB to every method without meaning anything.
"""

import torch
import torch.nn.functional as F

PEAK = 0.4


def psnr(a, b, peak=PEAK):
    """Per image, averaged over bands in MSE space."""
    return 10 * torch.log10(peak**2 / (a - b).pow(2).mean((1, 2, 3)).clamp(min=1e-12))


def rmse_per_band(a, b):
    return (a - b).pow(2).mean((2, 3)).sqrt()


def ssim(a, b, peak=PEAK):
    c = a.shape[1]
    t = torch.arange(11, device=a.device, dtype=a.dtype) - 5
    k = torch.exp(-(t**2) / (2 * 1.5**2))
    k = k / k.sum()

    def blur(x):
        x = F.conv2d(x, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
        return F.conv2d(x, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)

    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma**2, blur(b * b) - mb**2, blur(a * b) - ma * mb
    c1, c2 = (0.01 * peak) ** 2, (0.03 * peak) ** 2
    s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))
    return s.mean((1, 2, 3))


def sam_map(a, b, eps=1e-8):
    """Spectral angle in radians [B,H,W]. atan2 form: stable gradients near zero angle."""
    na = a / a.norm(dim=1, keepdim=True).clamp(min=1e-4)
    nb = b / b.norm(dim=1, keepdim=True).clamp(min=1e-4)
    return 2 * torch.atan2(((na - nb).pow(2).sum(1) + eps).sqrt(), ((na + nb).pow(2).sum(1) + eps).sqrt())


def ergas(a, b, scale=4):
    rel = (a - b).pow(2).mean((2, 3)) / b.mean((2, 3)).pow(2).clamp(min=1e-8)
    return 100 / scale * rel.mean(1).sqrt()


def highpass_corr(a, b, sigma=4.0):
    """Correlation of detail finer than ~40 m: does added detail match real detail?"""
    from .degrade import lowpass

    a, b = a - lowpass(a, sigma), b - lowpass(b, sigma)
    n = (a.pow(2).sum((2, 3)) * b.pow(2).sum((2, 3))).sqrt().clamp(min=1e-12)
    return ((a * b).sum((2, 3)) / n).mean(1)


def all_metrics(sr, hr):
    """Per-image metrics as CPU tensors."""
    r = rmse_per_band(sr, hr)
    out = dict(
        psnr=psnr(sr, hr), ssim=ssim(sr, hr), sam_deg=torch.rad2deg(sam_map(sr, hr).mean((1, 2))),
        ergas=ergas(sr, hr), detail_corr=highpass_corr(sr, hr),
        **{f"rmse_{n}": r[:, i] for i, n in enumerate(("B02", "B03", "B04", "B08"))},
    )
    return {k: v.float().cpu() for k, v in out.items()}
