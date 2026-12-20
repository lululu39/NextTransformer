"""Token-local Kalman recurrence, its two covariance projections and their gradients."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat_complement_delta.kernels import DeltaWrite
from nexttransformer.methods.chordres_flat_delta_erase import DeltaGateSite
from nexttransformer.methods.chordres_flat_kalman_iso import Q_OFFSET, R_FLOOR, R_OFFSET, kalman_write
from nexttransformer.methods.chordres_flat_kalman_iso.kernels import KalmanWrite

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def oracle(h, m, p, z, c):
    """Independent, unnormalized observation and information-form posterior."""
    _, perp, par, beta, q, r = c.split(1, -1)
    width = h.size(-1)
    f = F.rms_norm(z, (width,), eps=.05**2)
    axis = F.normalize(m, dim=-1)
    fp = axis * (axis * f).sum(-1, True)
    step = par * fp + perp * (f - fp)
    pos = F.normalize(h + step, dim=-1)
    u = step - pos * (step * pos).sum(-1, True)
    length = u.square().sum(-1, True)
    valid = length > 1.e-12 * step.square().sum(-1, True)
    length = torch.where(valid, length, 1.)
    u = torch.where(valid, u, 0.)
    prior = p * beta.square() + F.softplus(q + Q_OFFSET)
    noise = R_FLOOR + F.softplus(r + R_OFFSET)
    b = beta * m
    den = noise * length + (prior * u.square()).sum(-1, True)
    mean = b + prior * u * ((length - (b * u).sum(-1, True)) / den)
    info = width * u.square() / (noise * length)
    if p.size(-1) == 1:
        info = info.mean(-1, True)
    return h + step, mean, 1. / (1. / prior + info)


def compare(width, diagonal):
    h, m, z = [torch.randn(2, width, 83, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
               for _ in range(3)]
    m[:, :8].zero_()
    z[:, 4:16].zero_()
    h[:, 12:20].zero_()
    c = torch.randn(2, 83, 6, device=h.device)
    c[..., 1:3] = F.softplus(c[..., 1:3])
    c[..., 3].sigmoid_()
    p = torch.randn(2, 83, width if diagonal else 1, device=h.device).exp()
    inputs = tuple(x.requires_grad_() for x in (h, m, p, z, c))
    ref = tuple(x.detach().double().requires_grad_() for x in inputs)
    want = oracle(*ref)
    seeds = torch.randn_like(h), torch.randn_like(m), torch.randn_like(p)
    exact = torch.autograd.grad(want, ref, tuple(x.double() for x in seeds))
    for fn in (kalman_write, KalmanWrite.apply):
        out = fn(*inputs)
        assert torch.all(out[2] > 0)
        grads = torch.autograd.grad(out, inputs, seeds)
        stats = []
        for i, (a, b) in enumerate(zip(out + grads, want + exact, strict=True)):
            a, b = a.detach().double(), b.detach()
            rel = float((a - b).norm() / b.norm().clamp_min(1.e-12))
            cos = float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0))
            assert rel < .01 and cos > .9999, (i, rel, cos)
            stats.append((i, rel, cos))
        assert torch.all(grads[-1][..., 3:].flatten(0, 1).norm(dim=0) > 0)
    return stats


@pytest.mark.parametrize("width", [128, 1536])
@pytest.mark.parametrize("diagonal", [False, True])
def test_forward_backward(width, diagonal):
    torch.manual_seed(44)
    compare(width, diagonal)


def test_variance_projections():
    # The first row observes a single channel, the second has uniform
    # squared key components. The remaining two give no valid observation.
    z = torch.ones(4, 1536, device="cuda", dtype=torch.bfloat16)
    z[0, 1:] = 0.
    z[2].zero_()
    h = torch.zeros_like(z)
    h[0, 1] = 1.
    h[1, ::2] = 1.
    h[1, 1::2] = -1.
    h[3] = 2 * z[3]
    h[:2] -= z[:2]
    m = torch.zeros_like(z)
    c = torch.zeros(4, 6, device=h.device)
    c[:, 1:3] = (z.float().square().mean(-1, True) + .05**2).sqrt()
    c[:, 3] = .5
    for fn in (kalman_write, KalmanWrite.apply):
        iso = fn(h, m, torch.ones_like(c[:, :1]), z, c)
        diag = fn(h, m, torch.ones_like(z, dtype=torch.float32), z, c)
        torch.testing.assert_close(iso[2].flatten(), c.new_tensor([.5, .5, 1., 1.]))
        expected = torch.ones_like(diag[2])
        expected[0, 0] = 1. / 1537
        expected[1] = .5
        torch.testing.assert_close(diag[2], expected)
        assert torch.equal(iso[1], diag[1])
        # Cancelling h against the RMS-normalized step leaves FP32 roundoff.
        torch.testing.assert_close(iso[1][:2], .5 * z[:2], rtol=0, atol=1.e-6)
        assert not iso[1][2:].count_nonzero()
        assert torch.equal(iso[0], DeltaWrite.apply(h, m, z, c[..., :5])[0])


@pytest.mark.parametrize("diagonal", [False, True])
def test_feedback(diagonal):
    # Only the second mean enters the outer loss. Check that the earlier
    # uncertainty path receives a gradient even when the first write is empty.
    torch.manual_seed(21)
    h = torch.randn(2, 65, 1536, device="cuda", dtype=torch.bfloat16)
    m = torch.zeros_like(h)
    p = torch.ones(2, 65, 1536 if diagonal else 1, device=h.device)
    z = torch.randn_like(h)
    site = DeltaGateSite(1536, False).cuda()
    _, c = site(h, m)
    _, _, prior = KalmanWrite.apply(h, m, p, torch.zeros_like(z), c)
    _, after, _ = KalmanWrite.apply(h, m, prior, z, c.detach())
    dw, db = torch.autograd.grad(after.float().square().sum(), (site.token_weight, site.write_bias))
    assert torch.isfinite(dw).all() and torch.isfinite(db).all()
    assert torch.all(dw[3:5].norm(dim=-1) > 0)
    assert db[0] > 0 and db[1] > 0 and db[2] == 0
