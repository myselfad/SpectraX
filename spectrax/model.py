"""Four-band SwinIR.

Layer names follow the official SwinIR release (Liang et al., 2021, Apache-2.0,
https://github.com/JingyunLiang/SwinIR) so its RGB checkpoint can be loaded, both as an
unmodified baseline and to initialise compatible layers of the multispectral network.

Differences in the multispectral variant:
  * 4 input and 4 output bands (B02, B03, B04, B08);
  * the network predicts a residual over bicubic interpolation (zero-initialised);
  * a second head predicts a per-band Laplace scale (aleatoric uncertainty), trained as a
    separate stage on the frozen network by `spectrax.fit_scale`;
  * DropPath can be pinned to a fixed sub-network for Monte Carlo inference.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .degrade import upsample

WINDOW = 8


@dataclass
class ModelConfig:
    in_chans: int = 4
    embed_dim: int = 180
    depths: tuple[int, ...] = (6, 6, 6, 6, 6, 6)
    heads: int = 6
    mlp_ratio: float = 2.0
    drop_path: float = 0.1
    multispectral: bool = True  # residual over bicubic + uncertainty head

    def to_dict(self):
        return asdict(self)


class DropPath(nn.Module):
    """Stochastic depth. `forced` pins the outcome so a pass is one fixed sub-network."""

    def __init__(self, p: float):
        super().__init__()
        self.p = p
        self.forced: bool | None = None

    def forward(self, x):
        if self.p == 0:
            return x
        keep = 1 - self.p
        if self.forced is not None:
            return x / keep if self.forced else torch.zeros_like(x)
        if not self.training:
            return x
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


class WindowAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.relative_position_bias_table = nn.Parameter(torch.zeros((2 * WINDOW - 1) ** 2, heads))
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        c = torch.stack(torch.meshgrid(torch.arange(WINDOW), torch.arange(WINDOW), indexing="ij")).flatten(1)
        rel = (c[:, :, None] - c[:, None]).permute(1, 2, 0) + WINDOW - 1
        self.register_buffer("relative_position_index", rel[..., 0] * (2 * WINDOW - 1) + rel[..., 1])
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, mask=None):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)]
        bias = bias.view(n, n, -1).permute(2, 0, 1)[None]
        if mask is not None:
            bias = bias + mask.repeat(b // mask.shape[0], 1, 1)[:, None]
        bias = bias.expand(b, -1, -1, -1)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


def _windows(x):
    b, h, w, c = x.shape
    x = x.view(b, h // WINDOW, WINDOW, w // WINDOW, WINDOW, c)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, WINDOW * WINDOW, c)


def _unwindows(x, h, w):
    c = x.shape[-1]
    x = x.view(-1, h // WINDOW, w // WINDOW, WINDOW, WINDOW, c)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, h, w, c)


def shift_mask(h, w, device):
    img = torch.zeros((1, h, w, 1), device=device)
    s, n = (slice(0, -WINDOW), slice(-WINDOW, -WINDOW // 2), slice(-WINDOW // 2, None)), 0
    for a in s:
        for b in s:
            img[:, a, b] = n
            n += 1
    m = _windows(img).squeeze(-1)
    d = m[:, None] - m[:, :, None]
    return torch.where(d != 0, -100.0, 0.0)


class Block(nn.Module):
    def __init__(self, dim, heads, shift, mlp_ratio, dp):
        super().__init__()
        self.shift = shift
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, heads)
        self.drop_path = DropPath(dp)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x, mask):  # x: [B,H,W,C]
        h, w = x.shape[1:3]
        y = self.norm1(x)
        if self.shift:
            y = torch.roll(y, (-self.shift, -self.shift), (1, 2))
        y = _unwindows(self.attn(_windows(y), mask if self.shift else None), h, w)
        if self.shift:
            y = torch.roll(y, (self.shift, self.shift), (1, 2))
        x = x + self.drop_path(y)
        return x + self.drop_path(self.mlp(self.norm2(x)))


class _Group(nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)


class RSTB(nn.Module):
    def __init__(self, dim, depth, heads, mlp_ratio, dps):
        super().__init__()
        self.residual_group = _Group(
            Block(dim, heads, 0 if i % 2 == 0 else WINDOW // 2, mlp_ratio, dps[i]) for i in range(depth)
        )
        self.conv = nn.Conv2d(dim, dim, 3, 1, 1)

    def forward(self, x, mask):
        y = x
        for b in self.residual_group.blocks:
            y = b(y, mask)
        return x + self.conv(y.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class _PatchNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)


class SwinIR(nn.Module):
    """x4 SwinIR. Multispectral mode returns (sr, log_b); RGB mode returns (sr, None)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d, c = cfg.embed_dim, cfg.in_chans
        mean = torch.zeros(1, 4, 1, 1) if cfg.multispectral else torch.tensor([0.4488, 0.4371, 0.4040])
        self.register_buffer("mean", mean.view(1, -1, 1, 1), persistent=False)
        self.conv_first = nn.Conv2d(c, d, 3, 1, 1)
        self.patch_embed = _PatchNorm(d)
        total = sum(cfg.depths)
        dps = torch.linspace(0, cfg.drop_path, total).tolist()
        self.layers = nn.ModuleList()
        i = 0
        for depth in cfg.depths:
            self.layers.append(RSTB(d, depth, cfg.heads, cfg.mlp_ratio, dps[i : i + depth]))
            i += depth
        self.norm = nn.LayerNorm(d)
        self.conv_after_body = nn.Conv2d(d, d, 3, 1, 1)
        self.conv_before_upsample = nn.Sequential(nn.Conv2d(d, 64, 3, 1, 1), nn.LeakyReLU(inplace=True))
        self.upsample = nn.Sequential(
            nn.Conv2d(64, 256, 3, 1, 1), nn.PixelShuffle(2), nn.Conv2d(64, 256, 3, 1, 1), nn.PixelShuffle(2)
        )
        self.conv_last = nn.Conv2d(64, c, 3, 1, 1)
        if cfg.multispectral:
            # Sees the decoder features and the bicubic image: error grows with brightness,
            # which the mean-removed features alone cannot express.
            self.scale_head = nn.Sequential(
                nn.Conv2d(64 + c, 32, 3, 1, 1), nn.GELU(), nn.Conv2d(32, 32, 3, 1, 1), nn.GELU(), nn.Conv2d(32, c, 1)
            )
            nn.init.zeros_(self.conv_last.weight)
            nn.init.zeros_(self.conv_last.bias)
            nn.init.zeros_(self.scale_head[-1].weight)
            nn.init.constant_(self.scale_head[-1].bias, -4.0)  # b ~ 0.018 reflectance

    def forward(self, x, with_scale=True):
        h, w = x.shape[-2:]
        ph, pw = -h % WINDOW, -w % WINDOW
        base = x
        # Reflect padding needs more pixels than it adds; tiny inputs fall back to replicate.
        mode = "reflect" if h > ph and w > pw else "replicate"
        x = F.pad(x, (0, pw, 0, ph), mode=mode) - self.mean
        if self.cfg.multispectral:
            # Remove each tile's band means so the network models structure, not brightness.
            # The bicubic branch carries absolute radiometry.
            x = (x - x.mean((2, 3), keepdim=True)) * 5.0
        f = self.conv_first(x)
        mask = shift_mask(*f.shape[-2:], f.device)
        y = self.patch_embed.norm(f.permute(0, 2, 3, 1))
        for layer in self.layers:
            y = layer(y, mask)
        f = self.conv_after_body(self.norm(y).permute(0, 3, 1, 2)) + f
        f = self.upsample(self.conv_before_upsample(f))
        out = self.conv_last(f)[..., : h * 4, : w * 4]
        if not self.cfg.multispectral:
            return out + self.mean, None
        up = upsample(base)
        if not with_scale:
            return up + out, None
        # detach: the uncertainty head must not trade reconstruction quality for likelihood
        log_b = self.scale_head(torch.cat([f[..., : h * 4, : w * 4].detach(), up * 5.0], 1)).clamp(-9, 1)
        return up + out, log_b


@contextmanager
def subnetwork(model: nn.Module, seed: int):
    """Pin every DropPath to one sampled outcome.

    All tiles of a scene then see the *same* sub-network for a given pass. Sampling
    per tile would make the variance map jump at tile borders.
    """
    g = torch.Generator().manual_seed(seed)
    drops = [m for m in model.modules() if isinstance(m, DropPath)]
    try:
        for m in drops:
            m.forced = bool(torch.rand(1, generator=g).item() >= m.p)
        yield model
    finally:
        for m in drops:
            m.forced = None


def load_rgb_weights(path) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)["params"]
    return {k: v for k, v in state.items() if not k.endswith("attn_mask")}


def rgb_baseline(path) -> SwinIR:
    m = SwinIR(ModelConfig(in_chans=3, drop_path=0.0, multispectral=False))
    m.load_state_dict(load_rgb_weights(path), strict=True)
    return m.eval()


def init_from_rgb(model: SwinIR, path) -> list[str]:
    """Copy shape-compatible layers. The input conv is adapted, the output heads are not.

    This is initialisation only: the result is not a multispectral model until trained.
    """
    src, dst = load_rgb_weights(path), model.state_dict()
    copied = []
    for k, v in src.items():
        if k in dst and dst[k].shape == v.shape and not k.startswith("conv_last"):
            dst[k] = v
            copied.append(k)
    w = src["conv_first.weight"]  # RGB order
    if w.shape[0] == model.cfg.embed_dim:
        # ours is B,G,R,NIR; NIR starts from the mean filter; rescale to keep activations comparable
        dst["conv_first.weight"] = torch.stack([w[:, 2], w[:, 1], w[:, 0], w.mean(1)], 1) * 0.75
        dst["conv_first.bias"] = src["conv_first.bias"]
        copied += ["conv_first.weight (adapted)", "conv_first.bias"]
    model.load_state_dict(dst)
    return copied


def save_checkpoint(path, model: SwinIR, **meta):
    torch.save({"config": model.cfg.to_dict(), "state": model.state_dict(), "meta": meta}, path)


def load_checkpoint(path, device="cpu") -> tuple[SwinIR, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    cfg["depths"] = tuple(cfg["depths"])
    m = SwinIR(ModelConfig(**cfg))
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state"].items()})
    return m.to(device).eval(), ck["meta"]


def best_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
