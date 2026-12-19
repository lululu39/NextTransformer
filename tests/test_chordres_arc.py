"""Check the fused start-frame write against an endpoint-frame FP64 oracle."""
import math

import pytest
import torch

from nexttransformer.methods.chordres_arc import reference_write
from nexttransformer.methods.chordres_arc.kernels import ArcWrite
from nexttransformer.methods.chordres_arc_angle import AngleSite
from nexttransformer.methods.chordres_update_soft_force import FORCE_TAU, write

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires BF16 Triton kernels")


def definition(h, v, z, controls, explicit_angle=False):
    """Transport the old velocity and the arc separately, then split at the endpoint."""
    def rms(x):
        return x.square().mean(-1, True).sqrt()

    def parallel(x, axis):
        return axis * ((x * axis).mean(-1, True) / axis.square().mean(-1, True).clamp_min(1e-12))

    _, ap, al, beta, gp, gt = controls.unsqueeze(-1).unbind(-2)
    if explicit_angle:
        p = parallel(z, v)
        direction = z - p + al.expm1() * p
        d = direction - parallel(direction, h)
        tangent = ap * d / (d.square().mean(-1, True) + FORCE_TAU**2).sqrt()
    else:
        f = z / (z.square().mean(-1, True) + FORCE_TAU**2).sqrt()
        p = parallel(f, v)
        update = ap * (f - p) + al * p
        tangent = update - parallel(update, h)
    theta = tangent.square().mean(-1, True).clamp_min(1e-30).sqrt()
    base = h / rms(h)
    nxt = theta.cos() * base + torch.sinc(theta / math.pi) * tangent
    # The half-angle form is regular even for zero steps and antipodal endpoints.
    w = v - parallel(v, h)
    cross = (w * tangent).mean(-1, True)
    u = w - cross * (torch.sinc(theta / math.pi) * base
                     + .5 * torch.sinc(theta / (2 * math.pi)).square() * tangent)
    d = theta.cos() * tangent - (theta * theta.sin()) * base
    along = parallel(d, u)
    return nxt, beta * u + gp * along + gt * (d - along)


@pytest.mark.parametrize("explicit_angle", [False, True])
def test_known_rotations(explicit_angle):
    angles = [0., 1e-7, .0999, .1001, math.pi / 2, math.pi, 2 * math.pi, 7.]
    a = torch.tensor(angles, device="cuda", dtype=torch.float32)[:, None]
    h = torch.ones(len(angles), 1536, device="cuda", dtype=torch.bfloat16)
    e = h.clone()
    e[:, ::2] = -1
    normal = h.clone()
    normal[:, :768] = -1
    p = torch.full((len(angles), 6), .5, device="cuda")
    p[:, 1:3] = a * math.sqrt(1 + FORCE_TAU**2)
    if explicit_angle:
        p[:, 2] = math.log(2.)  # softplus(0)
    expected = a.cos() * h + a.sin() * e
    direction = a.cos() * e - a.sin() * h
    for fn in (reference_write, ArcWrite.apply):
        for prior, carried in ((torch.zeros_like(h), 0.), (e + normal, direction + normal)):
            x, v = fn(h, prior, e, p, explicit_angle)
            # At a full turn the position returns, but the write still has length 2π.
            velocity = .5 * (a * direction + carried)
            torch.testing.assert_close(x.float(), expected, rtol=.004, atol=2e-6)
            torch.testing.assert_close(v.float(), velocity, rtol=.004, atol=4e-6)
        radial, _ = fn(h, torch.zeros_like(h), h, p, explicit_angle)
        assert torch.equal(radial, h)

        # Pure parallel transport preserves the norm and turns only the component
        # in the rotation plane. Velocity gains have no effect on the position.
        keep = p.clone()
        keep[:, 3] = 1.
        keep[:, 4:] = 0.
        y, transported = fn(h, e + normal, e, keep, explicit_angle)
        assert torch.equal(y, x)
        torch.testing.assert_close(transported.float(), direction + normal, rtol=.004, atol=3e-6)
        assert (transported.float() * y.float()).mean(-1).abs().max() < .004
        assert (transported.float().square().mean(-1) - 2.).abs().max() < .012


@pytest.mark.parametrize("scale", [0., 1e-6, .05, 1., 5.])
@pytest.mark.parametrize("explicit_angle", [False, True])
def test_arc_forward_and_vjp(scale, explicit_angle):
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
    else:
        # Nonzero velocity at rest, and a nonzero first step out of rest.
        z[:, :8] = 0
        v[:, 8:16] = 0
    if explicit_angle:
        c[..., 2] = torch.nn.functional.softplus(2 * c[..., 2] - scale) if scale else math.log(2.)
    inputs = [t.requires_grad_() for t in (h, v, z, c)]
    exact = [t.detach().double().requires_grad_() for t in inputs]
    oracle = definition(*exact, explicit_angle)
    seed = tuple(sample().bfloat16() for _ in range(2))
    refs = torch.autograd.grad(oracle, exact, [x.double() for x in seed])
    for fn in (reference_write, ArcWrite.apply):
        out = fn(*inputs, explicit_angle)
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


@pytest.mark.parametrize("terminal", [False, True])
def test_angle_direction(terminal):
    # Equal RMS and orthogonal: b, v and w form an orthonormal frame.
    h = torch.ones((2, 1536), device="cuda", dtype=torch.bfloat16)
    v, w = h.clone(), h.clone()
    v[:, ::2] = -1
    w[:, :768] = -1
    site = AngleSite(1536, terminal).cuda()
    _, c = site(h, v)
    torch.testing.assert_close(c[:, 1], torch.full_like(c[:, 1], .05))
    torch.testing.assert_close(c[:, 2], torch.full_like(c[:, 2], math.log(2.)))
    with torch.no_grad():
        site.steps[1].fill_(math.log(2.))
    _, c = site(h, v)
    # The parallel gain doubles, and a large radial force must not shrink the turn.
    z = 8 * (v + w)
    z[1] += 64 * h[1]
    y, _ = ArcWrite.apply(h, v, z, c, True)
    direction = (2 * v.float() + w.float()) / math.sqrt(5)
    angle = .05 / math.sqrt(1 + FORCE_TAU**2 / 320)
    target = math.cos(angle) * h.float() + math.sin(angle) * direction
    torch.testing.assert_close(y.float(), target, rtol=.004, atol=2e-6)
    assert torch.equal(y[0], y[1])
