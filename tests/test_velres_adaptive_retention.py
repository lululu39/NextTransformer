"""Adaptive Retention starts at identity and remains independent of the write rate."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.memres_g16_momentum import MomentumSite, reference_write
from nexttransformer.methods.velres_adaptive_retention import AdaptiveRetention


def site():
    return MomentumSite(1536, AdaptiveRetention.rates, beta_scale=AdaptiveRetention.beta_scale,
                        signed_read=True, velocity_tau=.05, bounded_steps=True)


@pytest.mark.parametrize("cuda", [False, True])
def test_identity_and_slope(cuda):
    if cuda and not torch.cuda.is_available():
        pytest.skip("Triton BF16")
    device = "cuda" if cuda else "cpu"
    layer = site().to(device)
    assert not layer.token_weight.count_nonzero() and not layer.write_bias.count_nonzero()
    h = torch.ones(1, 1536, device=device, dtype=torch.bfloat16 if cuda else torch.float32)
    v = h.clone()
    x, m = layer.step(h, v, torch.zeros_like)
    assert torch.equal(h, x) and torch.equal(v, m)
    # Each 96-channel group gets its own derivative, including the pre-activated group.
    w = torch.arange(1, 17, device=device, dtype=h.dtype)
    db, = torch.autograd.grad(m, layer.write_bias, w.repeat_interleave(96)[None])
    assert db[1] == 0
    torch.testing.assert_close(db[[0, *range(2, 17)]], w.float() * 48, atol=0, rtol=0)


def compare_write(cuda, rows):
    device = "cuda" if cuda else "cpu"
    dtype = torch.bfloat16 if cuda else torch.float64
    torch.manual_seed(1729)
    h, v, f = torch.randn(3, rows, 1536, device=device, dtype=dtype)
    v[0].zero_()
    z = torch.randn(rows, 20, device=device, dtype=torch.float32 if cuda else dtype)
    args = [a.requires_grad_() for a in (h, v, f, z)]
    ref = [a.detach().double().requires_grad_() for a in args]
    x, m, force, logits = ref
    parallel = m * ((m * force).mean(-1, True) / m.square().mean(-1, True).clamp_min(1e-12))
    u = logits[:, 1:2] * (force - parallel) + logits[:, 2:3] * parallel
    beta = 2 * logits[:, [3, *range(5, 20)]].sigmoid()
    assert beta.min() < 1 < beta.max()
    expected = x + u, beta.repeat_interleave(96, -1) * m + logits[:, 4:5].sigmoid() * u
    write = reference_write
    if cuda:
        from nexttransformer.methods.memres_g16_momentum.kernels import Write
        write = Write.apply
    controls = torch.cat((z[:, :3], z[:, 3:4].sigmoid(), z[:, 4:]), -1)
    actual = write(h, v, f, controls, False, None, 2.)
    seeds = [torch.randn_like(a) for a in actual]
    grads = torch.autograd.grad(actual, args, seeds)
    targets = torch.autograd.grad(expected, ref, [a.double() for a in seeds])
    # Check the 16 retention logits and eta individually as well as all tensors.
    outputs = [*actual, *grads, *grads[-1][:, 3:].unbind(-1)]
    oracle = [*expected, *targets, *targets[-1][:, 3:].unbind(-1)]
    for a, b in zip(outputs, oracle, strict=True):
        a, b = a.double().flatten(), b.flatten()
        yield (a - b).norm() / b.norm(), F.cosine_similarity(a, b, dim=0)


@pytest.mark.parametrize("cuda", [False, True])
def test_write_matches_fp64(cuda, rows=257):
    if cuda and not torch.cuda.is_available():
        pytest.skip("Triton BF16")
    for error, cosine in compare_write(cuda, rows):
        assert error < (.01 if cuda else 1e-10)
        assert cosine > (.9999 if cuda else 1 - 1e-10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton BF16")
def test_fused_step(rows=257):
    from nexttransformer.methods.memres_g16_momentum.kernels import Write
    torch.manual_seed(37)
    layer = site().cuda()
    h, v, f = [torch.randn(rows, 1536, device="cuda", dtype=torch.bfloat16,
                           requires_grad=True) for _ in range(3)]
    with torch.no_grad():
        layer.token_weight.normal_(std=.7)
        layer.steps[1].add_(.5)
        v[0].zero_()
    seeds = torch.randn_like(h), torch.randn_like(v)
    inputs = (h, v, f, *layer.parameters())
    actual = layer.step(h, v, torch.mul, f)
    q, c = layer(h, v)
    expected = Write.apply(h, v, q * f, c, False, None, 2.)
    for a, b in zip((*actual, *torch.autograd.grad(actual, inputs, seeds)),
                    (*expected, *torch.autograd.grad(expected, inputs, seeds)), strict=True):
        assert torch.isfinite(a).all() and torch.equal(a, b)
