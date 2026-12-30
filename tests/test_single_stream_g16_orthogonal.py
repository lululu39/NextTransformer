"""Numerics of the shared Cayley solve and the per-token fused operations."""

import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.single_stream_g16_orthogonal import (
    ResidualMaps, _CayleyGradient, delta_reference,
)


def oracle(a):
    s = a - a.transpose(-1, -2)
    eye = torch.eye(a.size(-1), dtype=a.dtype, device=a.device)
    return torch.linalg.solve(eye - s, eye + s)


@pytest.mark.parametrize("g", [16, 8, 4])
def test_cayley(g):
    torch.manual_seed(455)
    a = (.16 * torch.randn(5, g, g, dtype=torch.double)).requires_grad_()
    q = oracle(a)
    delta = delta_reference(a)
    torch.testing.assert_close(delta + torch.eye(g), q, atol=2e-14, rtol=1e-12)
    z = _CayleyGradient.apply(a, delta.detach())
    seed = torch.randn_like(z)
    true, = torch.autograd.grad(q, a, seed)
    for v in (z, delta):
        actual, = torch.autograd.grad(v, a, seed)
        torch.testing.assert_close(actual, true, atol=2e-14, rtol=1e-12)


def metrics(x, target):
    a, b = x.detach().double().flatten(), target.detach().double().flatten()
    return float((a-b).norm() / b.norm()), float(F.cosine_similarity(a, b, dim=0))


def check_gpu(g, n):
    from nexttransformer.methods.single_stream_g16_orthogonal.kernels import Mix

    torch.manual_seed(9211 + torch.cuda.current_device())
    bank = ResidualMaps(1536, g, 2).cuda()
    site = bank[0]
    h, f, dy, dq = torch.randn(4, n, 1536, device="cuda", dtype=torch.bfloat16)
    h.requires_grad_()
    f.requires_grad_()
    with torch.no_grad():
        a = bank.deltas()
        assert not a.count_nonzero()
        assert not site.weight.count_nonzero()
        assert torch.all(site.scales == .01)
        q, gates = site(F.rms_norm(h, (1536,)))
        assert torch.equal(q, F.rms_norm(h, (1536,)))
        for x, value in zip(gates.split((g, g, g, 1), -1), (.99, 1., 1., .05), strict=True):
            torch.testing.assert_close(x, torch.full_like(x, value))
        y = Mix.apply(h, f, gates, a[0])
        torch.testing.assert_close(y, (.99*h.float()+.05*f.float()).bfloat16(), atol=.016, rtol=.008)
        site.weight.normal_(std=.025)
        site.bias.uniform_(-.9, .9)
        site.scales.copy_(torch.tensor([.13, -.29, .46, .08], device=h.device))
        bank.A.normal_(std=.08)
    delta = bank.deltas()
    assert delta.data_ptr() == bank.deltas().data_ptr() and delta.data_ptr() != a.data_ptr()
    assert delta.dtype == torch.float32
    rot = oracle(bank.A.detach().double())
    torch.testing.assert_close(delta.double() + torch.eye(g, device=h.device), rot, rtol=1e-5, atol=5e-7)
    x, inv = torch.ops.aten._fused_rms_norm(h, [1536], None, None)
    q, gates = site(x, h, inv)
    y = Mix.apply(h, f, gates, delta[0])
    params = (h, f, site.weight, site.bias, site.scales, bank.A)
    grads = torch.autograd.grad((q, y), params, (dq, dy))

    # Evaluate the real-valued oracle at the BF16 projection weights and
    # pre-norm input used by the forward pass. Preserve the norm Jacobian.
    hh, ff, w, b, s, aa = [p.detach().double().requires_grad_() for p in params]
    x0 = F.rms_norm(hh, (1536,), eps=torch.finfo(torch.float32).eps)
    x0 = x0 + (x.double() - x0).detach()
    ww = w + (w.bfloat16().double() - w).detach()
    raw = F.linear(x0, ww)
    logits = raw * torch.cat((s[:3].repeat_interleave(g), s[3:])) + b
    be, et, mu, al = logits.split((g, g, g, 1), -1)
    beta, eta, read, alpha = be.sigmoid(), 2 * et.sigmoid(), 2 * mu.sigmoid(), 2 * al.sigmoid()
    refq = (read[..., None] * x0.view(n, g, -1)).reshape_as(hh)
    kept = beta[..., None] * hh.view(n, g, -1)
    refy = (oracle(aa[0]) @ kept + eta[..., None] * (alpha * ff).view(n, g, -1)).reshape_as(hh)
    target = torch.autograd.grad((refq, refy), (hh, ff, w, b, s, aa), (dq.double(), dy.double()))
    stats = {}
    for name, v, ref in zip(("q", "h_next", "dh", "df", "dw", "db", "ds", "dA"),
                            (q, y, *grads), (refq, refy, *target), strict=True):
        err, cos = metrics(v, ref)
        assert err < .01 and cos > .9999, (name, err, cos)
        stats[name] = (err, cos)
    assert torch.equal(grads[-1], -grads[-1].transpose(-1, -2))
    return stats


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 tensor cores")
@pytest.mark.parametrize("g", [16, 8, 4])
def test_gpu(g):
    check_gpu(g, 257)
