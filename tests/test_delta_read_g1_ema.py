"""Read/write order, scalar initialization, and complete fused gradients."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.delta_read_g1_ema import ReadEMA


def test_g1_ema():
    torch.manual_seed(107)
    site = ReadEMA(32).double()
    h, m = torch.randn(2, 5, 32, dtype=torch.double)
    first = ReadEMA(32, first=True).double()
    _, start, q, c = first(h, m * 0)
    torch.testing.assert_close(start, q)
    torch.testing.assert_close(q, F.rms_norm(h, (32,), eps=0.))
    torch.testing.assert_close(c, c.new_tensor([.5, .75]).expand_as(c))
    with torch.no_grad():
        site.lambda_gate.weight.normal_(std=.17)
        site.beta_gate.weight.normal_(std=.23)
    _, nxt, q, gates = site(h, m)
    norm_h = F.rms_norm(h, (32,), eps=1e-6)
    lam = site.lambda_gate(torch.cat([norm_h, m], -1)).sigmoid()
    p = (h * m).sum(-1, True) * m / (m.square().sum(-1, True) + 1e-6)
    expected = F.rms_norm(h - lam * p, (32,), eps=0.)
    beta = site.beta_gate(torch.cat([expected, m], -1)).sigmoid()
    torch.testing.assert_close(gates, torch.cat([lam, beta], dim=-1))
    torch.testing.assert_close(q, expected)
    torch.testing.assert_close(nxt, beta * m + (1. - beta) * q)
    assert not torch.allclose(beta, site.beta_gate(torch.cat([norm_h, m], -1)).sigmoid())
    assert torch.autograd.grad(beta.sum(), site.lambda_gate.weight)[0].norm() > 0


def boundary_errors(n, mode):
    torch.manual_seed(812 + torch.cuda.current_device())
    first = mode == "first"
    site = ReadEMA(1536, first).cuda()
    with torch.no_grad():
        for gate in (site.lambda_gate, site.beta_gate):
            gate.weight.normal_(std=.022)
    h, m, f = torch.randn(3, n, 1536, device="cuda", dtype=torch.bfloat16)
    if first:
        m.zero_()
    else:
        m[0].zero_()
        m[1] = h[1]
        m[2:6] *= 1e-5
        m[6:10] *= 3.
    args = [z.requires_grad_() for z in ((h, m) if first else (h, m, f))]
    oracle = ReadEMA(1536, first).cuda().double()
    oracle.load_state_dict(site.state_dict())
    inputs = [z.detach().clone().requires_grad_() for z in args]
    actual = site(*args)
    expected = oracle.reference(*inputs)
    use = {"all": (0, 1, 2, 3), "first": (0, 1, 2, 3), "memory": (1,), "terminal": (0, 2),
           "beta": (3,)}[mode]
    seeds = [torch.randn_like(t) for t in actual]
    if mode == "beta":
        seeds[3][:, 0] = 0

    def gradients(out, tensors):
        results = torch.autograd.grad([out[i] for i in use], tensors, [seeds[i].to(out[i]) for i in use],
                                      allow_unused=True)
        return [torch.zeros_like(t) if z is None else z for t, z in zip(tensors, results)]

    ag = gradients(actual, args + list(site.parameters()))
    eg = gradients(expected, inputs + list(oracle.parameters()))
    if mode == "beta":
        assert ag[-4].norm() > 0  # beta -> q -> lambda, without branch or EMA gradients
    names = ["h", "memory", "q", "gates", "dh", "dm"]
    if not first:
        names.append("dresidual")
    names += ["dw_lambda", "db_lambda", "dw_beta", "db_beta"]
    errors = {}
    for k, a, b in zip(names, (*actual, *ag), (*expected, *eg), strict=True):
        a, b = a.detach().double().flatten(), b.detach().double().flatten()
        rel = float((a-b).norm() / b.norm().clamp_min(1.e-30))
        cos = float(F.cosine_similarity(a, b, dim=0)) if b.count_nonzero() else 1.
        errors[k] = (rel, cos)
        assert rel < .01 and cos > .9999, (mode, k, rel, cos)
    return errors


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 Triton")
@pytest.mark.parametrize("mode", ["first", "all", "beta", "memory", "terminal"])
def test_g1_boundary(mode):
    boundary_errors(257, mode)
