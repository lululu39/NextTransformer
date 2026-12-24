"""Retention granularity and source for the Momentum controls."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.memres_g16_momentum import (
    FOUR_BAND, GroupMomentum, MomentumSite, reference_read, reference_write,
)
from nexttransformer.methods.memres_g16_momentum.kernels import Read, Write
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
BANDS = (.2, .4, .6, .8)
RATES = {1: (.75,), 4: BANDS, 16: tuple(p for p in BANDS for _ in range(4))}


def oracle(h, m, f, weight, bias, groups, static):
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
    if not groups:
        return q, h + step
    if groups == 16 and not static:
        z = z[..., [*range(3), 4, 3, *range(5, 20)]]
    eta = z[..., 3:4].sigmoid()
    beta = z[..., 4:].sigmoid().repeat_interleave(width // groups, -1)
    return q, h + step, beta * m + eta * step


@pytest.mark.parametrize("groups,static", [(0, False), (1, False), (4, False), (16, False), (16, True)])
@pytest.mark.parametrize("width", [128, 1536])
def test_gradients(groups, static, width):
    torch.manual_seed(42)
    h, m, f = [torch.randn(2, width, 127, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
               for _ in range(3)]
    m[:, :5].zero_()
    f[:, 5:9].zero_()
    rows = 4 + groups if groups else 3
    w = torch.randn(4 if static else rows, width, device=h.device) * .01
    b = torch.randn(rows, device=h.device)
    inputs = tuple(t.requires_grad_() for t in (h, m, f, w, b))
    exact = tuple(t.detach().double().requires_grad_() for t in inputs)
    expected = oracle(*exact, groups, static)
    seeds = tuple(torch.randn_like(h) for _ in expected)
    grads = torch.autograd.grad(expected, exact, tuple(s.double() for s in seeds))
    for read, write in ((reference_read, reference_write), (Read.apply, Write.apply)):
        q, c = read(h, m, w, b[:w.size(0)])
        if static:
            c = torch.cat((c, b[4:].expand(*c.shape[:-1], -1)), -1)
        x, updated = write(h, m, f, c, static or groups != 16)
        assert (updated is None) == (groups == 0)
        out = (q, x, updated) if groups else (q, x)
        got = torch.autograd.grad(out, inputs, seeds)
        for a, target in zip(out + got, expected + grads, strict=True):
            a, target = a.detach().double().flatten(), target.detach().double().flatten()
            rel = (a - target).norm() / target.norm()
            cos = F.cosine_similarity(a, target, dim=0)
            assert rel < .01 and cos > .9999, (rel, cos)


@pytest.mark.parametrize("groups", [1, 4, 16])
def test_site(groups):
    width = 1536
    site = MomentumSite(width, RATES[groups], static_beta=groups == 16).cuda()
    h, m, f = [torch.randn(2, 31, width, dtype=torch.bfloat16, device="cuda") for _ in range(3)]
    base = MomentumSite(width, FOUR_BAND).cuda()
    rates = torch.tensor(RATES[groups], device=h.device)
    with torch.no_grad():
        base.write_bias[[0, *range(2, 17)]] = site.write_bias[1:].repeat_interleave(16 // groups)
    q, c = site(h, m)
    qb, cb = base(h, m)
    assert torch.equal(q, qb) and torch.all(c[..., 3] == .5)
    torch.testing.assert_close(c[..., 4:].sigmoid(), rates.expand_as(c[..., 4:]))
    x, mn = Write.apply(h, m, f, c, site.eta_first)
    xb, mb = Write.apply(h, m, f, cb, base.eta_first)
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


@pytest.mark.parametrize("method,groups,rows", [
    ("memres_g16_momentum", 16, 20),
    ("memres_g16_momentum_beta75", 16, 20),
    ("memres_g1_momentum", 1, 5),
    ("memres_g4_momentum", 4, 8),
    ("memres_g16_momentum_static", 16, 4),
])
def test_initialization(method, groups, rows):
    model = build_model(debug_config(method, width=128, sequence_len=64), "cuda", seed=42)
    assert isinstance(model, GroupMomentum)
    rates = (.75,) * groups if groups == 1 or method.endswith("beta75") else RATES[groups]
    h = torch.randn(3, 128, device="cuda", dtype=torch.bfloat16)
    m = torch.ones_like(h)
    for site in model.residual_maps[:-1]:
        assert site.token_weight.shape == (rows, 128)
        q, c = site(h, m)
        assert c.size(-1) == 4 + groups
        eta = c[..., 3] if site.eta_first else c[..., 4].sigmoid()
        assert (eta == .5).all()
        x, mem = Write.apply(h, m, torch.zeros_like(h), c, site.eta_first)
        expected = h.new_tensor(rates).repeat_interleave(128 // groups)
        assert torch.equal(x, h) and torch.equal(mem, expected.expand_as(mem))
    assert model.residual_maps[-1].token_weight.shape == (3, 128)
    assert not hasattr(model.residual_maps[-1], "write_bias")
