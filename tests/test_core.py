import math

import numpy as np
import pytest
import torch

from spectrax import metrics
from spectrax.degrade import degrade, sigma_from_mtf, upsample
from spectrax.losses import reconstruction_losses
from spectrax.model import ModelConfig, SwinIR, subnetwork
from spectrax.uncertainty import fit_logistic, predict, sparsification


def small(dp=0.4):
    torch.manual_seed(0)
    m = SwinIR(ModelConfig(embed_dim=12, depths=(2, 2), heads=2, drop_path=dp))
    torch.nn.init.normal_(m.conv_last.weight, std=0.02)
    return m.eval()


def test_degrade_has_no_geographic_shift():
    """A linear ramp must keep its value at LR pixel centres."""
    x = torch.arange(128.0).view(1, 1, 1, -1).expand(1, 1, 128, -1)
    d = degrade(x)[0, 0, 16, 8:-8]
    expect = torch.arange(32.0)[8:-8] * 4 + 1.5
    assert torch.allclose(d, expect, atol=1e-4)


def test_degrade_matches_requested_mtf():
    f = 1 / 8
    x = torch.arange(512.0)
    wave = torch.cos(2 * math.pi * f * (x - 1.5))
    out = degrade(wave.view(1, 1, 1, -1).expand(1, 1, 64, -1).contiguous(), mtf=0.3)[0, 0, 8, 10:-10].abs()
    assert out.mean().item() == pytest.approx(0.3, abs=0.02)
    assert sigma_from_mtf(0.2) > sigma_from_mtf(0.4)


def test_degrade_inverts_upsample_on_smooth_input():
    y, x = torch.meshgrid(torch.arange(32.0), torch.arange(32.0), indexing="ij")
    a = (0.2 + 0.05 * torch.sin(x / 8) * torch.cos(y / 8))[None, None]
    assert (degrade(upsample(a)) - a)[..., 4:-4, 4:-4].abs().max() < 2e-3


@pytest.mark.parametrize("h,w", [(16, 16), (17, 23), (32, 40)])
def test_model_shapes(h, w):
    sr, log_b = small()(torch.rand(2, 4, h, w))
    assert sr.shape == log_b.shape == (2, 4, 4 * h, 4 * w)


def test_untrained_multispectral_model_equals_bicubic():
    x = torch.rand(1, 4, 16, 16)
    m = SwinIR(ModelConfig(embed_dim=12, depths=(2,), heads=2)).eval()
    assert torch.allclose(m(x)[0], upsample(x), atol=1e-6)


def test_stochastic_passes_differ_and_are_reproducible():
    m, x = small(), torch.rand(1, 4, 16, 16)
    with torch.no_grad():
        assert torch.equal(m(x)[0], m(x)[0])
        outs = []
        for s in range(6):
            with subnetwork(m, s):
                outs.append(m(x)[0])
        with subnetwork(m, 0):
            assert torch.equal(outs[0], m(x)[0])
    assert torch.stack(outs).std(0).max() > 1e-5
    assert all(d.forced is None for d in m.modules() if hasattr(d, "forced"))


def test_running_variance_matches_direct_computation():
    m, x = small(), torch.rand(1, 4, 16, 16)
    p = predict(m, x, passes=5)
    with torch.no_grad():
        ys = []
        for s in range(5):
            with subnetwork(m, s):
                ys.append(m(x)[0])
    assert torch.allclose(p.epistemic, torch.stack(ys).std(0), atol=1e-5)


def test_uncertainty_head_does_not_affect_reconstruction_gradients():
    m = small(0.0)
    lr, hr = torch.rand(1, 4, 16, 16), torch.rand(1, 4, 64, 64)
    grads = []
    for w in (0.0, 5.0):
        m.zero_grad()
        sr, b = m(lr)
        reconstruction_losses(sr, b, hr, lr, dict(l1=1.0, nll=w))[0].backward()
        grads.append(m.conv_first.weight.grad.clone())
    assert torch.equal(*grads)


def test_metrics_on_known_values():
    a = torch.rand(1, 4, 32, 32) * 0.3 + 0.05
    assert metrics.ssim(a, a).item() == pytest.approx(1, abs=1e-5)
    assert metrics.psnr(a, a + 0.04).item() == pytest.approx(20, abs=1e-3)
    assert metrics.ergas(a, a).item() == 0
    assert torch.rad2deg(metrics.sam_map(a, 2 * a)).max() < 0.02  # brightness does not change the angle
    u, v = torch.zeros(1, 4, 1, 1), torch.zeros(1, 4, 1, 1)
    u[0, 0], v[0, 1] = 1, 1
    assert torch.rad2deg(metrics.sam_map(u, v)).item() == pytest.approx(90, abs=0.1)


def test_logistic_recovers_probabilities():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(20000, 2, generator=g)
    p = torch.sigmoid(1.5 * x[:, 0] - 0.5 * x[:, 1] + 0.3)
    d = fit_logistic(x, (torch.rand(20000, generator=g) < p).float())
    assert np.allclose(d["weights"], [1.5, -0.5], atol=0.08)


def test_sparsification_bounds():
    e = torch.rand(5000)
    assert sparsification(e, e)["ause"] == pytest.approx(0, abs=1e-6)
    assert sparsification(torch.rand(5000), e)["ause"] == pytest.approx(1, abs=0.1)


def test_registration_recovers_known_shift():
    from spectrax.degrade import lowpass
    from spectrax.register import estimate_shift, shift

    g = torch.Generator().manual_seed(1)
    hr = lowpass(torch.randn(1, 4, 256, 256, generator=g), 1.5)
    dy, dx, corr = estimate_shift(hr, upsample(degrade(shift(hr, 3.3, -1.6))))
    assert (dy, dx) == pytest.approx((3.3, -1.6), abs=0.1) and corr > 0.9
