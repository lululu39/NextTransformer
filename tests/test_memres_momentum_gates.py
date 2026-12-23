"""Retention granularity and source for the Momentum controls."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.memres_g1_momentum import GateSite, reference_write
from nexttransformer.methods.memres_g1_momentum.kernels import Write
from nexttransformer.methods.memres_d_beta75 import MemResSite, reference_read
from nexttransformer.methods.memres_g16_momentum.kernels import Write as G16Write

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
BANDS = (.2, .4, .6, .8)
RATES = {1: (.75,), 4: BANDS, 16: tuple(p for p in BANDS for _ in range(4))}


def oracle(h, m, f, weight, bias, static):
    width = h.size(-1)
    z = F.linear(F.rms_norm(h, (width,), eps=1e-6), weight)
    if static:
        z = F.pad(z, (0, 16))
    z = z + bias
    q = F.rms_norm(h + z[..., :1] * m, (width,), eps=0.)
    perp, par = F.softplus(z[..., 1:3]).chunk(2, -1)
    axis = F.normalize(m, dim=-1)
    parallel = axis * (axis * f).sum(-1, keepdim=True)
    step = perp * (f - parallel) + par * parallel
    eta = z[..., 3:4].sigmoid()
    beta = z[..., 4:].sigmoid().repeat_interleave(width // (z.size(-1) - 4), -1)
    return q, h + step, beta * m + eta * step


@pytest.mark.parametrize("groups", [1, 4, 16])
@pytest.mark.parametrize("width", [128, 1536])
def test_gradients(groups, width):
    torch.manual_seed(42)
    static = groups == 16
    h, m, f = [torch.randn(2, width, 127, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
               for _ in range(3)]
    m[:, :5].zero_()
    f[:, 5:9].zero_()
    w = torch.randn(4 if static else 4 + groups, width, device=h.device) * .01
    b = torch.randn(4 + groups, device=h.device)
    inputs = tuple(t.requires_grad_() for t in (h, m, f, w, b))
    exact = tuple(t.detach().double().requires_grad_() for t in inputs)
    expected = oracle(*exact, static)
    seeds = tuple(torch.randn_like(h) for _ in expected)
    grads = torch.autograd.grad(expected, exact, tuple(s.double() for s in seeds))
    from nexttransformer.methods.memres_d_beta75.kernels import Read
    for read, write in ((reference_read, reference_write), (Read.apply, Write.apply)):
        q, c = read(h, m, w, b[:w.size(0)])
        if static:
            c = torch.cat((c, b[4:].expand(*c.shape[:-1], -1)), -1)
        out = (q, *write(h, m, f, c))
        got = torch.autograd.grad(out, inputs, seeds)
        for a, target in zip(out + got, expected + grads, strict=True):
            a, target = a.detach().double().flatten(), target.detach().double().flatten()
            rel = (a - target).norm() / target.norm()
            cos = F.cosine_similarity(a, target, dim=0)
            assert rel < .01 and cos > .9999, (rel, cos)


@pytest.mark.parametrize("groups", [1, 4, 16])
def test_site(groups):
    width = 1536
    site = GateSite(width, RATES[groups], static_beta=groups == 16).cuda()
    h, m, f = [torch.randn(2, 31, width, dtype=torch.bfloat16, device="cuda") for _ in range(3)]
    base = MemResSite(width).cuda()
    rates = torch.tensor(RATES[groups], device=h.device)
    with torch.no_grad():
        base.write_bias[[0, *range(2, 17)]] = site.write_bias[1:].repeat_interleave(16 // groups)
    q, c = site(h, m)
    qb, cb = base(h, m)
    assert torch.equal(q, qb) and torch.all(c[..., 3] == .5)
    torch.testing.assert_close(c[..., 4:].sigmoid(), rates.expand_as(c[..., 4:]))
    x, mn = Write.apply(h, m, f, c)
    xb, mb = G16Write.apply(h, m, f, cb, False)
    torch.testing.assert_close(x, xb, rtol=0, atol=0)
    torch.testing.assert_close(mn, mb, rtol=0, atol=0)
    with torch.no_grad():
        site.token_weight.normal_()
    _, perturbed = site(h, m)
    assert perturbed[..., 3].std() > 0
    if groups == 16:
        assert torch.equal(perturbed[..., 4:], c[..., 4:])
    else:
        assert (perturbed[..., 4:].std(dim=(0, 1)) > 0).all()
    dw, db = torch.autograd.grad(perturbed[..., 4].sum(), (site.token_weight, site.write_bias))
    assert db.count_nonzero() == 1 and db[1] != 0
    if groups == 16:
        assert not dw.count_nonzero()
    else:
        assert (dw[4].reshape(16, -1).norm(dim=1) > 0).all()
