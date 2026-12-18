"""The no-velocity ablation is Flat with a zero velocity input at every site."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat import FlatSite
from nexttransformer.methods.chordres_flat_no_velocity import FlatStep
from nexttransformer.methods.chordres_flat_no_velocity.kernels import Write
from nexttransformer.methods.chordres_position_only.kernels import Write as FlatWrite

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires BF16 Triton kernels")


@pytest.mark.parametrize("terminal", (False, True))
def test_zero_velocity_equivalence(terminal):
    flat = FlatSite(1536, terminal).cuda()
    site = FlatStep(1536, terminal).cuda()
    with torch.no_grad():
        flat.token_weight.normal_(std=.01)
        flat.mix_scales.fill_(.12)
        flat.steps[0].add_(.4)
        site.steps.copy_(flat.steps[:1])
        site.token_weight.copy_(flat.token_weight[1:2])
        site.mix_scales.copy_(flat.mix_scales[1:2])
    h = (3 * torch.randn(2, 131, 1536, device="cuda")).bfloat16().requires_grad_()
    z = torch.randn_like(h, requires_grad=True)
    v = torch.zeros_like(h)
    q, a = site(h)
    q0, c = flat(h, v)
    x = Write.apply(h, z, a)
    x0, _ = FlatWrite.apply(h, v, z, c)
    torch.testing.assert_close(q, q0, rtol=0, atol=0)
    torch.testing.assert_close(a, c[..., 1:2], rtol=0, atol=0)
    torch.testing.assert_close(x, x0, rtol=0, atol=0)
    assert x.float().square().mean().sqrt() > 2.5
    assert torch.equal(Write.apply(h, torch.zeros_like(z), a), h)


@pytest.mark.parametrize("force_scale", (0., 1.e-5, 1.))
def test_forward_and_vjp(force_scale):
    site = FlatStep(1536, False).cuda()
    with torch.no_grad():
        site.token_weight.normal_(std=.008)
        site.mix_scales.fill_(.1)
    h = (torch.randn(1, 263, 1536, device="cuda") * 2).bfloat16().requires_grad_()
    z = (torch.randn_like(h) * force_scale).requires_grad_()
    q, alpha = site(h)
    out = Write.apply(h, z, alpha)
    # Independent formulation, with the same BF16 rounding at the branch input.
    x = h.float()
    unit = x / x.square().mean(-1, True).clamp_min(1.e-12).sqrt()
    qr = F.rms_norm(unit.bfloat16(), (1536,))
    projection = (x * site.token_weight).sum(-1, True) / (x.square().mean(-1, True) + 1.e-6).sqrt()
    ar = F.softplus(site.steps + site.mix_scales * projection)
    f = z.float() / (z.float().square().mean(-1, True) + .05**2).sqrt()
    ref = (x + ar * f).bfloat16()
    actual, expected = (q, alpha, out), (qr, ar, ref)
    args = [h, z, *site.parameters()]
    seeds = tuple(torch.randn_like(t) for t in actual)
    ga = torch.autograd.grad(actual, args, seeds)
    ge = torch.autograd.grad(expected, args, seeds)
    for a, b in zip(actual + ga, expected + ge, strict=True):
        error = (a.float() - b.float()).norm()
        assert torch.isfinite(a).all() and error <= .012 * b.float().norm() + 1.e-5, (a.shape, error)
