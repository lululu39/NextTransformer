"""Arc oracle in FP64, including the original chord-displacement velocity memory."""
import math

import pytest
import torch

from nexttransformer.methods.chordres_arc import reference_write
from nexttransformer.methods.chordres_arc.kernels import ArcWrite
from nexttransformer.methods.chordres_update_soft_force import FORCE_TAU, write

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires BF16 Triton kernels")


def definition(h, v, z, controls):
    def rms(x):
        return x.square().mean(-1, True).sqrt()

    def parallel(x, axis):
        return axis * ((x * axis).mean(-1, True) / axis.square().mean(-1, True).clamp_min(1e-12))

    _, ap, al, beta, gp, gt = controls.unsqueeze(-1).unbind(-2)
    f = z / (z.square().mean(-1, True) + FORCE_TAU**2).sqrt()
    p = parallel(f, v)
    update = ap * (f - p) + al * p
    tangent = update - parallel(update, h)
    theta = tangent.square().mean(-1, True).clamp_min(1e-30).sqrt()
    nxt = theta.cos() * (h / rms(h)) + torch.sinc(theta / math.pi) * tangent
    u = v - parallel(v, nxt)
    d = nxt - h
    d = d - parallel(d, nxt)
    along = parallel(d, u)
    return nxt, beta * u + gp * along + gt * (d - along)


def test_known_rotations():
    angles = [0., 1e-7, .0999, .1001, math.pi / 2, math.pi, 2 * math.pi, 7.]
    a = torch.tensor(angles, device="cuda", dtype=torch.float32)[:, None]
    h = torch.ones(len(angles), 1536, device="cuda", dtype=torch.bfloat16)
    e = h.clone()
    e[:, ::2] = -1
    p = torch.full((len(angles), 6), .5, device="cuda")
    p[:, 1:3] = a * math.sqrt(1 + FORCE_TAU**2)
    # The position rotates by a, while the projected chord has signed length sin(a).
    expected = a.cos() * h + a.sin() * e
    velocity = .5 * a.sin() * (a.cos() * e - a.sin() * h)
    for fn in (reference_write, ArcWrite.apply):
        x, v = fn(h, torch.zeros_like(h), e, p)
        torch.testing.assert_close(x.float(), expected, rtol=.004, atol=2e-6)
        torch.testing.assert_close(v.float(), velocity, rtol=.004, atol=2e-6)
        radial, _ = fn(h, torch.zeros_like(h), h, p)
        assert torch.equal(radial, h)


@pytest.mark.parametrize("scale", [0., 1e-6, .05, 1., 5.])
def test_arc_forward_and_vjp(scale):
    def sample():
        return torch.randn(1, 263, 1536, device="cuda")

    h = torch.nn.functional.rms_norm(sample(), (1536,)).bfloat16()
    v = (sample() if scale else torch.zeros_like(h)).bfloat16()
    z = (scale * sample()).bfloat16()
    c = torch.rand(1, 263, 6, device="cuda")
    c[..., 1:3] *= max(.05, scale)
    if scale == 0:
        c[..., 1:3] = .05
        c[..., 3:] = .5
    inputs = [t.requires_grad_() for t in (h, v, z, c)]
    exact = [t.detach().double().requires_grad_() for t in inputs]
    oracle = definition(*exact)
    seed = tuple(sample().bfloat16() for _ in range(2))
    refs = torch.autograd.grad(oracle, exact, [x.double() for x in seed])
    for fn in (reference_write, ArcWrite.apply):
        out = fn(*inputs)
        grads = torch.autograd.grad(out, inputs, seed)
        for a, b in zip(out + grads, oracle + refs, strict=True):
            diff = (a.double() - b).norm()
            assert torch.isfinite(a).all()
            if b.norm() > 1e-3:
                cosine = torch.nn.functional.cosine_similarity(a.flatten().double(), b.flatten(), dim=0)
                assert cosine > .9999, (scale, a.shape, cosine)
            assert diff <= .012 * b.norm() + 2e-7 * a.numel()**.5, (scale, a.shape, diff, b.norm())
    if scale == 0:
        original = write(*inputs)
        assert torch.equal(original[0], out[0])
        old_grad = torch.autograd.grad(original, inputs, seed)
        assert out[1].count_nonzero() == 0 and grads[3].count_nonzero() == 0
        # The original retraction scales the zero-step Jacobian by 1/RMS(h).
        # BF16 storage perturbs that radius slightly from one.
        rel = (grads[2].float() - old_grad[2].float()).norm() / old_grad[2].float().norm()
        assert rel < .0025, rel
