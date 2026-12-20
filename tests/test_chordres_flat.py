"""Check Flat against an independent expression of both directional splits."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat import FlatSite, flat_write
from nexttransformer.methods.chordres_flat.kernels import Write
from nexttransformer.methods.chordres_update_soft_force import unit_rms

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires BF16 Triton kernels")


def _definition(site, h, v, force):
    # Independent expression using the original (unpacked) control parameters.
    x = h.float()
    a = F.linear(F.rms_norm(x, (x.shape[-1],), eps=1e-6), site.token_weight)
    z = force.float()
    f = z / (z.square().mean(-1, True) + .05**2).sqrt()
    v = v.float()
    mu = site.mu + site.mix_scales[0] * a[..., :1]
    steps = F.softplus(site.steps + site.mix_scales[1] * a[..., 1:3])
    q = F.rms_norm(unit_rms(x + mu * v).to(h.dtype), (x.shape[-1],))

    def parallel(z):
        return (z * v).mean(-1, True) / v.square().mean(-1, True).clamp_min(1e-12) * v

    df = parallel(f)
    move = steps[..., :1] * (f - df) + steps[..., 1:] * df
    nxt = x + move
    if site.beta is None:
        return q, torch.cat((mu, steps), -1), nxt.to(h.dtype)
    beta = (site.beta + site.mix_scales[2] * a[..., 3:4]).sigmoid()
    gains = site.velocity_gains + site.mix_scales[2] * a[..., 4:6]
    d = parallel(move)
    velocity = beta * v + gains[..., :1] * d + gains[..., 1:] * (move - d)
    return q, torch.cat((mu, steps, beta, gains), -1), nxt.to(h.dtype), velocity.to(h.dtype)


@pytest.mark.parametrize("terminal", [False, True])
def test_forward_and_backward(terminal):
    site = FlatSite(1536, terminal).cuda()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for initial in (True, False):
            def sample():
                return torch.randn(1, 263, 1536, device="cuda").bfloat16()

            h = sample()
            v = torch.zeros_like(h) if initial else (sample() + .4 * h)
            force = torch.zeros_like(h) if initial else sample()
            if not initial:
                with torch.no_grad():
                    site.token_weight.normal_(std=.008)
                    site.mix_scales.fill_(.1)
                    site.mu.fill_(.4)
                    site.steps[0].add_(.6)
                    if not terminal:
                        site.velocity_gains[0].fill_(.2)
            inputs = [x.requires_grad_() for x in (h, v, force)] + list(site.parameters())
            q, controls = site(h, v)
            nxt, velocity = Write.apply(h, v, force, controls)
            assert (velocity is None) == terminal
            actual = (q, controls, nxt) + (() if terminal else (velocity,))
            expected = _definition(site, h, v, force)
            torch.testing.assert_close(controls, expected[1], rtol=1e-5, atol=2e-6)
            seeds = tuple(torch.randn_like(x) for x in actual)
            got = torch.autograd.grad(actual, inputs, seeds)
            want = torch.autograd.grad(expected, inputs, seeds)
            for a, b in zip(actual + got, expected + want, strict=True):
                diff = (a.float() - b.float()).norm()
                assert torch.isfinite(a).all() and diff <= .015 * b.float().norm() + 1e-4, (a.shape, diff)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32


@pytest.mark.parametrize("write", [flat_write, Write.apply])
def test_flat_preserves_radial_updates(write):
    h = torch.ones(263, 1536, device="cuda", dtype=torch.bfloat16)
    v = torch.zeros_like(h)
    controls = torch.tensor([.3, .25, .7, .6, -.2, .8], device="cuda").repeat(len(h), 1)
    nxt, velocity = write(h, v, torch.ones_like(h), controls)
    # At rest the full update uses the perpendicular gain, including radial motion.
    expected = .25 / (1. + .05**2)**.5
    torch.testing.assert_close(nxt, torch.full_like(h, 1 + expected), rtol=0, atol=0)
    torch.testing.assert_close(velocity, torch.full_like(h, .8 * expected), rtol=0, atol=0)
