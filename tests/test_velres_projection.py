"""Independent checks of the complete velocity projection and terminal readout."""
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.memres_g16_momentum import FOUR_BAND, GATE_EPS, MomentumSite, reference_write
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model


def oracle(h, v, f, controls):
    _, perp, par, first, eta, *other, strength = controls.split(1, -1)
    beta = torch.cat([first, torch.cat(other, -1).sigmoid()], -1)
    beta = beta.repeat_interleave(h.size(-1) // 16, dim=-1)
    parallel = ((v * f).mean(-1, True) / v.square().mean(-1, True).clamp_min(1e-12)) * v
    step = perp * (f - parallel) + par * parallel
    x = h + step
    candidate = beta * v + eta.sigmoid() * step
    direction = F.normalize(x, dim=-1)
    radial = (direction * candidate).sum(-1, True) * direction
    return x, candidate - strength.sigmoid() * radial


def test_full_projection():
    # The old memory alone is radial. Projecting only the new displacement would miss it.
    h = torch.ones(3, 64)
    c = torch.zeros(3, 21)
    c[:, 3] = .5
    c[:, -1] = torch.logit(torch.tensor([.25, .5, .75]))
    x, v = reference_write(h, h, torch.zeros_like(h), c, False)
    torch.testing.assert_close(x, h)
    torch.testing.assert_close(v, .5 * (1 - c[:, -1:].sigmoid()) * h)
    x, v = reference_write(torch.zeros_like(h), h, torch.zeros_like(h), c, False)
    torch.testing.assert_close(v, .5 * h)


@pytest.mark.parametrize("method", ["velres_b", "velres_ab"])
def test_readout_before_existing_norm(method):
    model = build_model(debug_config(method, width=64), seed=42)
    last = model.residual_maps[-1]
    assert last.gamma_bias.item() == 0. and not last.token_weight[3].count_nonzero()
    assert last.token_weight.shape == (4, 64)
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(std=.03)
            block.mlp.c_proj.weight.normal_(std=.03)
    ids = torch.arange(12)[None]
    seen = {}
    hook = last.register_forward_hook(lambda _, inp, out: seen.update(h=inp[0], v=inp[1], gamma=out[1][..., 3:4]))
    try:
        with patch.object(model, "_readout", wraps=model._readout) as readout:
            model(ids)
            x = readout.call_args.args[0].detach()
            v = seen['v'].detach()
            assert v.count_nonzero() and not seen["gamma"].count_nonzero()
            with torch.no_grad():
                last.token_weight[3, 0] = 12.
            model(ids)
            y = readout.call_args.args[0]
            h = seen["h"].float()
            expected = last.mix_scales[2] * 12. * h[..., :1] * (h.square().mean(-1, True) + GATE_EPS).rsqrt()
            gamma = seen["gamma"]
            torch.testing.assert_close(gamma, expected)
            assert gamma.std() > 0
            torch.testing.assert_close(y, (x + gamma * v).to(x.dtype), rtol=0, atol=0)
            y.sum().backward()
            assert last.token_weight.grad[3].norm() > 0
            torch.testing.assert_close(last.gamma_bias.grad, v.float().sum().view(1), rtol=.01, atol=.01)
    finally:
        hook.remove()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 Triton")
@pytest.mark.parametrize("width,rows", [(128, 257), (1536, 256), (1536, 257)])
def test_projection_gradients(width, rows):
    from nexttransformer.methods.memres_g16_momentum.kernels import Write

    torch.manual_seed(47)
    site = MomentumSite(width, FOUR_BAND, project=True).cuda()
    with torch.no_grad():
        site.mix_scales.fill_(.12)
        site.token_weight.normal_(std=.04)
        site.steps[1].add_(.4)
        site.mu.fill_(.2)
    h, v, f = [torch.randn(rows, width, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    v[:3].zero_()
    f[3:6].zero_()
    h.requires_grad_()
    v.requires_grad_()
    f.requires_grad_()
    seeds = (torch.randn_like(h), torch.randn_like(h))
    grads = (h, v, f, *site.parameters())
    q, c = site(h, v)
    x, m = Write.apply(h, v, f * q, c, False)
    stock = torch.autograd.grad((x, m), grads, seeds)
    xf, mf = site.step(h, v, torch.mul, f)
    fused = torch.autograd.grad((xf, mf), grads, seeds)
    assert all(torch.equal(a, b) for a, b in zip((x, m, *stock), (xf, mf, *fused), strict=True))
    assert fused[5][-1].norm() > 0 and fused[-1][-1].abs() > 0

    # Isolate the write and differentiate a double precision implementation.
    inputs = (h, v, f, c.detach().requires_grad_())
    ref_inputs = [a.detach().double().requires_grad_() for a in inputs]
    expected = oracle(*ref_inputs)
    exact_grad = torch.autograd.grad(expected, ref_inputs, tuple(g.double() for g in seeds))
    for write in (reference_write, Write.apply):
        result = write(*inputs, False)
        got = torch.autograd.grad(result, inputs, seeds)
        for a, b in zip((*result, *got), (*expected, *exact_grad), strict=True):
            a, b = a.double().flatten(), b.flatten()
            assert (a-b).norm() / b.norm() < .01
            assert F.cosine_similarity(a, b, dim=0) > .9999


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 Triton")
@pytest.mark.parametrize("rows", [257, 16384])
def test_signed_readout_gradients(rows):
    from nexttransformer.methods.memres_g16_momentum.kernels import Write

    torch.manual_seed(551)
    site = MomentumSite(1536, readout=True).cuda()
    h, v, f = [torch.randn(rows, 1536, device="cuda", dtype=torch.bfloat16, requires_grad=True)
               for _ in range(3)]
    with torch.no_grad():
        site.token_weight.normal_(std=.02)
        site.steps[1].add_(.3)
        site.mix_scales[2].fill_(.2)
    seed = torch.randn_like(h)
    inputs = (h, v, f, *site.parameters())
    q, c = site(h, v)
    assert c[:, 3].min() < 0 < c[:, 3].max()
    x, _ = Write.apply(h, v, q * f, c, site.eta_first)
    grads = torch.autograd.grad(x, inputs, seed)
    y, out_v = site.step(h, v, torch.mul, f)
    got = torch.autograd.grad(y, inputs, seed)
    assert out_v is None and torch.equal(x, y)
    assert all(torch.equal(a, b) for a, b in zip(grads, got, strict=True))
    assert site.token_weight.grad is None
    assert got[5][3].norm() > 0 and got[-1].norm() > 0

    # Hold the branch fixed to check both direct readout derivatives independently.
    controls = c.detach().requires_grad_()
    force = (q * f).detach().requires_grad_()
    args = (h, v, force, controls)
    base, _ = reference_write(h, v, force, controls[:, :3], True)
    expected = (base + controls[:, 3:] * v).to(h.dtype)
    actual, _ = Write.apply(*args, True)
    ref = torch.autograd.grad(expected, args, seed)
    diff = torch.autograd.grad(actual, args, seed)
    for a, b in zip((actual, *diff), (expected, *ref), strict=True):
        assert (a.float() - b.float()).norm() / b.float().norm() < .01


def test_b_only_matches_unprojected_velres_at_initialization():
    baseline = build_model(debug_config("memres_g16_momentum", width=64), seed=42)
    candidate = build_model(debug_config("velres_b", width=64), seed=42)
    assert candidate.velocity_readout and not candidate.project_velocity
    assert all(not s.project and s.token_weight.shape == (20, 64) for s in candidate.residual_maps[:-1])
    with torch.no_grad():
        # Nonzero sublayers expose a mistakenly enabled velocity projection.
        for p, q in zip(baseline.transformer.h, candidate.transformer.h, strict=True):
            for old, new in ((p.attn, q.attn), (p.mlp, q.mlp)):
                old.c_proj.weight.normal_(std=.03)
                new.c_proj.weight.copy_(old.c_proj.weight)
        for model in (candidate, baseline):
            for site in model.residual_maps:
                site.mu.fill_(.7)
        tokens = torch.arange(12)[None]
        torch.testing.assert_close(candidate(tokens), baseline(tokens), rtol=0, atol=0)
