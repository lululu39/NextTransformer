"""Verify the memory-of-inputs update, including the direct gradient into the previous query."""

import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.delta_read_g16 import DeltaReadSite, reference_read, reference_write
from nexttransformer.methods.velres_simple_g16 import reference_read as signed_read


def test_delta_read():
    site = DeltaReadSite(64).double()
    h, m = torch.randn(2, 8, 64, dtype=torch.double)
    m[:, :4] = 0.
    q, g = site(h, m)
    assert g.shape == (8, 33) and torch.all(g[:, :32] == .5)
    torch.testing.assert_close(g[:, -1], torch.full_like(g[:, -1], .05))
    torch.testing.assert_close(q.square().mean(-1), torch.ones(8, dtype=q.dtype))
    torch.testing.assert_close((q * m).view(8, 16, 4).sum(-1), torch.zeros(8, 16, dtype=q.dtype))
    q.requires_grad_()
    _, new = reference_write(h, m, torch.zeros_like(h), q, g)
    torch.testing.assert_close(new, .5 * (m + q))
    torch.testing.assert_close(torch.autograd.grad(new.sum(), q)[0], .5 * torch.ones_like(q))


def boundary_errors(rows, kind, soft=False, read_only=False, coupled=True):
    from nexttransformer.methods.delta_read_g16.kernels import DeltaBoundary

    torch.manual_seed(107 + torch.cuda.current_device())
    h, m, f, q0 = torch.randn(4, rows, 1536, device="cuda", dtype=torch.bfloat16)
    width = 49 if soft else 33
    prev = torch.rand(rows, width, device="cuda")
    prev[:, -1] *= 2
    if kind == "initial":
        m.zero_()
        f = q0 = prev = None
    else:
        m[0:4, :96] = 0
        q0[0:4, :96] = 0
        m[4:10] *= 1.e-4
        q0[4:10] *= 1.e-4
    k = 16 if kind == "head" else width
    w = torch.randn(k, 1536, device="cuda") * .03
    b = torch.randn(k, device="cuda") * .2
    scales = torch.tensor([.07, -.2, .3, -.1], device="cuda")[:1 if k == 16 else (k+15)//16]
    args = [t.requires_grad_() if t is not None else None for t in (h, m, f, q0, prev, w, b, scales)]
    actual = DeltaBoundary.apply(*args, coupled)
    ref = [t.detach().double().requires_grad_() if t is not None else None for t in args]
    x, v, force, read, c, weight, bias, s = ref
    if force is not None:
        x = (x + c[:, -1:] * force).bfloat16().double()
        v = (c[:, :16].repeat_interleave(96, 1) * v + c[:, 16:32].repeat_interleave(96, 1) * read).bfloat16().double()
    if k == 16:
        q, gates = signed_read(x, v, weight, bias, s, summed=True)
    else:
        q, gates = reference_read(x, v, weight, bias, s, coupled=coupled)
    expected = (x.bfloat16(), v.bfloat16(), q.bfloat16(), gates)
    seeds = [torch.randn_like(t) for t in actual]
    use = (2,) if k == 16 or read_only else range(4)

    def gradients(outputs, params):
        return torch.autograd.grad([outputs[i] for i in use], [p for p in params if p is not None],
                                   [seeds[i].to(outputs[i]) for i in use])

    labels = ["h", "m", "q", "gates", "dh", "dm"]
    if f is not None:
        labels.extend(["dforce", "dprevious_q", "dprev"])
    labels.extend(["dw", "dbias", "dscales"])
    result = {}
    for label, a, b in zip(labels, (*actual, *gradients(actual, args)),
                          (*expected, *gradients(expected, ref)), strict=True):
        a, b = a.detach().double().flatten(), b.detach().double().flatten()
        rel = (a - b).norm() / b.norm().clamp_min(1.e-30)
        cos = F.cosine_similarity(a, b, dim=0) if b.count_nonzero() else a.new_tensor(1.)
        result[label] = (rel.item(), cos.item())
        assert rel < .01 and cos > .9999, (label, rel.item(), cos.item())
    return result


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 Triton")
@pytest.mark.parametrize("kind", ["initial", "middle", "head"])
@pytest.mark.parametrize("soft,coupled", [(False, True), (True, True), (True, False)])
def test_boundary(kind, soft, coupled):
    boundary_errors(257, kind, soft, coupled=coupled)


def test_soft_delta_reference():
    from nexttransformer.methods.soft_delta_read_g16 import SoftDeltaReadSite
    site = SoftDeltaReadSite(64).double()
    h, m = torch.randn(2, 17, 64, dtype=torch.double)
    m[:2, :4] = 0.
    q, g = site(h, m)
    assert g.shape == (17, 49)
    assert torch.all(g[:, :32] == .5) and torch.all(g[:, 32:48] == .25)
    torch.testing.assert_close(g[:, -1], torch.full_like(g[:, -1], .05))
    with torch.no_grad():
        site.token_weight.normal_(std=.2)
        site.mix_scales.fill_(.25)
        site.bias.normal_(std=.2)
    q, g = site(h, m)
    u = F.rms_norm(h, (64,), eps=1.e-6) + F.rms_norm(m, (64,), eps=.05**2)
    z = F.linear(u, site.token_weight) * .25 + site.bias
    beta, eta, fraction, alpha = z.sigmoid().split((16, 16, 16, 1), -1)
    lam = beta * fraction
    torch.testing.assert_close(g, torch.cat([beta, eta, lam, 2 * alpha], -1))
    direction = F.normalize(m.view(-1, 16, 4), dim=-1)
    proj = direction * (h.view_as(direction) * direction).sum(-1, True)
    expected = F.rms_norm(h - (lam[..., None] * proj).flatten(1), (64,), eps=0.)
    torch.testing.assert_close(q, expected)
    grad, = torch.autograd.grad(q.sum(), site.bias)
    assert grad[:16].abs().min() > 0 and grad[32:48].abs().min() > 0
    assert not grad[16:32].count_nonzero() and not grad[-1]
    with torch.no_grad():
        site.bias[32:48].fill_(80.)
        site.bias[:8].fill_(-1200.)
        q, g = site(h, m)
        assert torch.isfinite(q).all() and torch.all(g[:, 32:48] < g[:, :16])


def test_free_delta_reference():
    from nexttransformer.methods.free_delta_read_g16 import FreeDeltaReadSite
    site = FreeDeltaReadSite(64).double()
    h, m = torch.randn(2, 17, 64, dtype=torch.double)
    m[:3, :4] = 0.
    q, g = site(h, m)
    assert g.shape == (17, 49)
    assert torch.all(g[:, :48] == .5)
    torch.testing.assert_close(g[:, 48], torch.full_like(g[:, 48], .05))
    torch.testing.assert_close(site(h, h)[0], F.rms_norm(h, (64,), eps=0.))
    with torch.no_grad():
        site.bias[:16].fill_(-3.)
        site.bias[32:48].fill_(1.)
    q, g = site(h, m)
    assert (g[:, 32:48] > g[:, :16]).all()
    direction = F.normalize(m.view(-1, 16, 4), dim=-1)
    proj = (direction * h.view_as(direction)).sum(-1, True) * direction
    expected = F.rms_norm(h - site.bias[32].sigmoid() * proj.flatten(1), (64,), eps=0.)
    torch.testing.assert_close(q, expected)
    grad, = torch.autograd.grad(q.sum(), site.bias)
    assert not grad[:32].count_nonzero() and not grad[-1]
    assert grad[32:48].abs().min() > 0
