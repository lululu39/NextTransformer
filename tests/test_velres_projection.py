"""Independent checks of the complete velocity projection and terminal readout."""
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.memres_g16_momentum import FOUR_BAND, MomentumSite, reference_write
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


def test_readout_before_existing_norm():
    model = build_model(debug_config("velres_ab", width=64), seed=42)
    last = model.residual_maps[-1]
    assert last.gamma.item() == 0.
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(std=.03)
            block.mlp.c_proj.weight.normal_(std=.03)
    ids = torch.arange(12)[None]
    seen = {}
    hook = last.register_forward_pre_hook(lambda _, inp: seen.update(v=inp[1]))
    try:
        with patch.object(model, "_readout", wraps=model._readout) as readout:
            model(ids)
            x = readout.call_args.args[0].detach()
            v = seen['v'].detach()
            assert v.count_nonzero()
            with torch.no_grad():
                last.gamma.fill_(.75)
            model(ids)
            y = readout.call_args.args[0]
            torch.testing.assert_close(y, (x + last.gamma * v).to(x.dtype), rtol=0, atol=0)
            y.sum().backward()
            torch.testing.assert_close(last.gamma.grad, v.float().sum().view(1), rtol=.01, atol=.01)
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
