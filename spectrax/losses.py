import torch

from .degrade import degrade

DEFAULT_WEIGHTS = dict(l1=1.0, sam=0.02, edge=0.5, ssim=0.01, consistency=0.2)


def _grad(x):
    return x[..., 1:, :] - x[..., :-1, :], x[..., 1:] - x[..., :-1]


def reconstruction_losses(sr, log_b, hr, lr, w=DEFAULT_WEIGHTS):
    """Weighted total and the unweighted terms. All terms are computed on reflectance."""
    from .metrics import sam_map, ssim

    err = (sr - hr).abs()
    terms = {"l1": err.mean()}
    if w.get("sam"):
        terms["sam"] = sam_map(sr, hr).mean()
    if w.get("edge"):
        terms["edge"] = sum((a - b).abs().mean() for a, b in zip(_grad(sr), _grad(hr))) / 2
    if w.get("ssim"):
        terms["ssim"] = 1 - ssim(sr, hr).mean()
    if w.get("consistency"):
        terms["consistency"] = (degrade(sr) - lr).abs().mean()
    if w.get("nll"):
        # Laplace NLL with a detached error, so it trains only the uncertainty head.
        terms["nll"] = (err.detach() * torch.exp(-log_b) + log_b).mean()
    return sum(w[k] * v for k, v in terms.items()), {k: v.detach() for k, v in terms.items()}
