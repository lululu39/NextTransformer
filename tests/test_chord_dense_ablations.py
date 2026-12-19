"""GPU oracles for position-only Chord and the six-control flat ablation."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat import FlatSite, flat_write
from nexttransformer.methods.chordres_position_only import PositionSite
from nexttransformer.methods.chordres_position_only.kernels import Write
from nexttransformer.methods.chordres_unsplit import UnsplitSite
from nexttransformer.methods.chordres_update_soft_force import unit_rms, write


def _definition(site, h, v, force, normalize_position=False):
    # Independent expression using the original (unpacked) control parameters.
    x = h.float()
    a = F.linear(F.rms_norm(x, (x.shape[-1],), eps=1e-6), site.token_weight)
    z = force.float()
    f = z / (z.square().mean(-1, True) + .05**2).sqrt()
    if v is None:
        step = F.softplus(site.steps + site.mix_scales[0] * a)
        q = F.rms_norm(h, (x.shape[-1],))
        return q, step, unit_rms(x + step * f).to(h.dtype)
    v = v.float()
    mu = site.mu + site.mix_scales[0] * a[..., :1]
    steps = F.softplus(site.steps + site.mix_scales[1] * a[..., 1:3])
    q = F.rms_norm(unit_rms(x + mu * v).to(h.dtype), (x.shape[-1],))

    def parallel(z):
        return (z * v).mean(-1, True) / v.square().mean(-1, True).clamp_min(1e-12) * v

    df = parallel(f)
    move = steps[..., :1] * (f - df) + steps[..., 1:] * df
    nxt = unit_rms(x + move) if normalize_position else x + move
    if site.beta is None:
        return q, torch.cat((mu, steps), -1), nxt.to(h.dtype)
    beta = (site.beta + site.mix_scales[2] * a[..., 3:4]).sigmoid()
    gains = site.velocity_gains + site.mix_scales[2] * a[..., 4:6]
    d = parallel(move)
    velocity = beta * v + gains[..., :1] * d + gains[..., 1:] * (move - d)
    return q, torch.cat((mu, steps, beta, gains), -1), nxt.to(h.dtype), velocity.to(h.dtype)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires BF16 Triton kernels")
@pytest.mark.parametrize("kind, terminal, normalize_position", [
    (PositionSite, False, True),
    (FlatSite, False, False), (FlatSite, True, False),
    (FlatSite, False, True), (FlatSite, True, True),
])
def test_forward_and_backward(kind, terminal, normalize_position):
    site = kind(1536, terminal).cuda()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for initial in (True, False):
            def sample():
                return torch.randn(1, 263, 1536, device="cuda").bfloat16()

            h = sample()
            v = None
            if kind is FlatSite:
                v = torch.zeros_like(h) if initial else (sample() + .4 * h)
            force = torch.zeros_like(h) if initial else sample()
            if not initial:
                with torch.no_grad():
                    site.token_weight.normal_(std=.008)
                    site.mix_scales.fill_(.1)
                    if kind is FlatSite:
                        site.mu.fill_(.4)
                        site.steps[0].add_(.6)
                        if not terminal:
                            site.velocity_gains[0].fill_(.2)
            inputs = [x.requires_grad_() for x in (h, v, force) if x is not None] + list(site.parameters())
            q, controls = site(h, v)
            nxt, velocity = Write.apply(h, v, force, controls, normalize_position)
            actual = (q, controls, nxt) + (() if velocity is None else (velocity,))
            expected = _definition(site, h, v, force, normalize_position)
            torch.testing.assert_close(controls, expected[1], rtol=1e-5, atol=2e-6)
            seeds = tuple(torch.randn_like(x) for x in actual)
            got = torch.autograd.grad(actual, inputs, seeds)
            want = torch.autograd.grad(expected, inputs, seeds)
            for a, b in zip(actual + got, expected + want, strict=True):
                diff = (a.float() - b.float()).norm()
                assert torch.isfinite(a).all() and diff <= .015 * b.float().norm() + 1e-4, (a.shape, diff)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires BF16 Triton kernels")
def test_position_equals_unsplit_without_preview():
    h = unit_rms(torch.randn(1, 257, 1536, device="cuda")).bfloat16()
    v, f = torch.randn_like(h), torch.randn_like(h)
    c = PositionSite(1536, False).cuda()
    b = UnsplitSite(1536, False).cuda()
    with torch.no_grad():
        c.token_weight.normal_(std=.02)
        b.token_weight[1:2].copy_(c.token_weight)
        q, p = c(h, None)
        qb, pb = b(h, v)
        torch.testing.assert_close(q, qb, rtol=0, atol=0)
        torch.testing.assert_close(p, pb[..., 1:2], rtol=1e-5, atol=1e-6)
        nxt, velocity = Write.apply(h, None, f, p)
        assert velocity is None
        ref, _ = write(h, v, f, pb)
        assert (nxt.float() - ref.float()).norm() < .001 * ref.float().norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires BF16 Triton kernels")
def test_flat_hnorm_preserves_update_memory():
    h = torch.ones(263, 1536, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(h)
    z = torch.randn_like(h)
    c = torch.tensor([.3, .25, .7, .6, -.2, .8], device="cuda").repeat(len(h), 1)
    # A radial impulse has zero realized displacement, but must enter memory.
    v[0].zero_()
    z[0].fill_(1.)
    args = [x.requires_grad_() for x in (h, v, z, c)]
    seed = torch.randn_like(h)
    for fn in (flat_write, Write.apply):
        raw, before = fn(*args, False)
        pos, after = fn(*args, True)
        assert torch.equal(before, after)
        assert torch.equal(pos[0], h[0]) and raw[0].mean() > 1
        assert after[0].float().mean() > .19
        torch.testing.assert_close(pos.float().square().mean(-1), torch.ones_like(c[:, 0]),
                                   atol=.002, rtol=0)
        grad0 = torch.autograd.grad(before, args, seed, allow_unused=True)
        grad1 = torch.autograd.grad(after, args, seed, allow_unused=True)
        for a, b in zip(grad0, grad1, strict=True):
            assert (a is None and b is None) or torch.equal(a, b)
