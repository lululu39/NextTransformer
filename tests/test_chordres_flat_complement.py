"""Check a token-conditioned projection against Flat and an independent oracle."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat.kernels import Write
from nexttransformer.methods.chordres_flat_complement import ComplementSite, complement_write
from nexttransformer.methods.chordres_flat_complement.kernels import ComplementWrite

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def oracle(h, m, force, controls, increment_only=False):
    def split(x, axis):
        dot = (x * axis).sum(-1, True)
        length = axis.square().sum(-1, True).clamp_min(1.e-12 * axis.size(-1))
        parallel = dot / length * axis
        return parallel, x - parallel

    _, perp, par, beta, gp, gt, logit = controls.split(1, dim=-1)
    fp, ft = split(F.rms_norm(force, (h.size(-1),), eps=.05**2), m)
    step = par * fp + perp * ft
    up, ut = split(step, m)
    increment = gp * up + gt * ut
    target = increment if increment_only else beta * m + increment
    hn = h + step
    axis = F.normalize(hn, dim=-1)
    radial = axis * (axis * target).sum(-1, True)
    return hn, beta * m + increment - logit.sigmoid() * radial


def test_projection():
    h = torch.ones(5, 1536, device="cuda", dtype=torch.bfloat16)
    m = h.clone()
    m[3, 1::2] = -1
    h[4].zero_()
    z = torch.zeros_like(h)
    controls = torch.tensor([0., .05, .05, .5, .5, .5, 0.], device="cuda").repeat(5, 1)
    controls[0, 6] = -torch.inf
    controls[2:, 6] = torch.inf
    expected = .5 * m
    expected[1] *= .5
    expected[2].zero_()
    for write in (complement_write, ComplementWrite.apply):
        hn, mn = write(h, m, z, controls)
        assert torch.equal(hn, h) and torch.equal(mn, expected)


def test_increment_preserves_history():
    # The entire write is parallel to h_next. Only beta*m should survive.
    h = torch.ones(3, 1536, device="cuda", dtype=torch.bfloat16)
    m = 2 * h
    c = torch.tensor([0., .2, .3, .25, .6, .7, torch.inf], device="cuda").repeat(3, 1)
    for fn in (complement_write, ComplementWrite.apply):
        old = m.clone().requires_grad_()
        controls = c.clone().requires_grad_()
        full_h, full_m = fn(h, old, h, controls)
        hn, mn = fn(h, old, h, controls, True)
        assert torch.equal(hn, full_h)
        assert full_m.float().abs().max() < 1.e-5
        assert torch.equal(mn, .25 * m)
        dm, dc = torch.autograd.grad(mn.float().sum(), (old, controls))
        assert torch.equal(dm, torch.full_like(m, .25))
        torch.testing.assert_close(dc[:, 3], m.float().sum(-1))
        # A zero increment leaves the retained memory intact at any lambda.
        controls = c.clone()
        controls[:, 6] = torch.tensor([-torch.inf, 0., torch.inf], device=h.device)
        _, mn = fn(h, m, torch.zeros_like(h), controls, True)
        assert torch.equal(mn, .25 * m)


@pytest.mark.parametrize("increment_only", [False, True])
@pytest.mark.parametrize("width", [128, 1536])
def test_forward_backward(width, increment_only):
    torch.manual_seed(29)
    h, m, z = [torch.randn(2, width, 87, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
               for _ in range(3)]
    m[:, :8].zero_()
    z[:, 4:16].zero_()
    h[:, 10:13].zero_()
    m[:, 16:22] = h[:, 16:22]
    z[:, 22:28] = -m[:, 22:28]
    controls = torch.randn(2, 87, 7, device="cuda")
    inputs = tuple(x.requires_grad_() for x in (h, m, z, controls))
    ref = tuple(x.detach().double().requires_grad_() for x in inputs)
    expected = oracle(*ref, increment_only)
    seeds = torch.randn_like(h), torch.randn_like(m)
    grads = torch.autograd.grad(expected, ref, tuple(x.double() for x in seeds))
    for write in (complement_write, ComplementWrite.apply):
        actual = write(*inputs, increment_only)
        got = torch.autograd.grad(actual, inputs, seeds)
        for a, b in zip(actual + got, expected + grads, strict=True):
            assert torch.isfinite(a).all()
            assert (a.double() - b).norm() < .01 * b.norm() + 1.e-6
    baseline = Write.apply(h, m, z, controls[..., :6].contiguous())
    assert torch.equal(actual[0], baseline[0])
    with torch.no_grad():
        controls[..., 6] = -torch.inf
        zero = ComplementWrite.apply(*inputs, increment_only)
        assert torch.equal(zero[1], baseline[1])


@pytest.mark.parametrize("increment_only", [False, True])
def test_token_gate(increment_only):
    torch.manual_seed(42)
    site = ComplementSite(1536, False).cuda()
    h, m, z = [torch.randn(1, 193, 1536, device="cuda", dtype=torch.bfloat16)
               for _ in range(3)]
    _, c = site(h, m)
    assert c.size(-1) == 7 and torch.all(c[..., 6].sigmoid() == .5)
    with torch.no_grad():
        site.token_weight[-1].normal_(std=.12)
        site.projection_bias.fill_(.1)
    _, c = site(h, m)
    target = (F.rms_norm(h.float(), (1536,), eps=1.e-6) * site.token_weight[-1]).sum(-1)
    target = site.projection_bias + site.mix_scales[2] * target
    torch.testing.assert_close(c[..., 6], target, atol=2.e-6, rtol=1.e-5)
    assert c[..., 6].std() > 0
    _, mn = ComplementWrite.apply(h, m, z, c, increment_only)
    params = site.token_weight, site.projection_bias, site.mix_scales
    seed = torch.randn_like(mn)
    got = torch.autograd.grad(mn, params, seed)
    reference = torch.cat((c[..., :6].detach(), target[..., None]), -1)
    _, expected = oracle(h.float(), m.float(), z.float(), reference, increment_only)
    want = torch.autograd.grad(expected, params[:2], seed.float())
    assert got[0][-1].norm() > 0
    torch.testing.assert_close(got[0][-1], want[0][-1], atol=2.e-5, rtol=.003)
    torch.testing.assert_close(got[1], want[1], atol=2.e-5, rtol=.003)
    _, last = ComplementSite(1536, True).cuda()(h, m)
    assert last.size(-1) == 3
