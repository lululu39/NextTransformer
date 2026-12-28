"""Paired G16 gates and an independent scalar on the full raw branch."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.single_stream_g16_dual import DualGate
from nexttransformer.methods.single_stream_g16_dual_step import DualStepGate


def test_step_initialization():
    m = DualStepGate(96, 0)
    baseline = DualGate(96, 0)
    assert torch.equal(m.weight, baseline.weight) and torch.equal(m.bias, baseline.bias)
    assert not m.step.weight.count_nonzero() and m.step.scale.item() == pytest.approx(.01)
    h, q, f = torch.randn(3, 2, 17, 96)
    y, (beta, eta, alpha) = m(h, q, f)
    assert beta.shape == eta.shape == (2, 17, 16) and alpha.shape == (2, 17, 1)
    torch.testing.assert_close(beta, torch.full_like(beta, .99))
    torch.testing.assert_close(eta, torch.ones_like(eta))
    torch.testing.assert_close(alpha, torch.full_like(alpha, .05))
    torch.testing.assert_close(y, .99 * h + .05 * f)
    with torch.no_grad():
        m.step.weight[0, -1] = 10.
    y, (b, e, a) = m(h, q, f)
    assert torch.equal(b, beta) and torch.equal(e, eta) and a.std() > 0
    torch.testing.assert_close(y, .99 * h + a * f)


def cuda_errors(n, init):
    torch.manual_seed(910 + torch.cuda.current_device())
    m = DualStepGate(1536, 0).cuda()
    h, q, f = torch.randn(3, n, 1536, device="cuda", dtype=torch.bfloat16)
    if not init:
        with torch.no_grad():
            m.weight.normal_(std=.016)
            m.bias.uniform_(-.3, .3)
            m.step.weight.normal_(std=.4)
            m.step.bias.fill_(-1.)
            m.step.scale.fill_(.07)
    inputs = h.requires_grad_(), q.requires_grad_(), f.requires_grad_(), *m.parameters()
    ref = [a.detach().double().requires_grad_() for a in inputs]
    x, z, u, w, b, sw, sb, s = ref
    beta, eta = F.linear(z, w, b).sigmoid().chunk(2, -1)
    eta = 2 * eta
    alpha = 2 * (s * F.linear(z, sw) + sb).sigmoid()
    expected = beta.repeat_interleave(96, -1) * x + eta.repeat_interleave(96, -1) * (alpha * u)
    y, gates = m(h, q, f)
    dy = torch.randn_like(f)
    grads = torch.autograd.grad(y, inputs, dy)
    gold = torch.autograd.grad(expected, ref, dy.double())
    stats = {}
    names = ("output", "beta", "eta", "alpha", "h", "q", "f", *dict(m.named_parameters()))
    for name, test, target in zip(names, (y, *gates, *grads), (expected, beta, eta, alpha, *gold), strict=True):
        a, r = test.double().flatten(), target.double().flatten()
        if r.count_nonzero() == 0:
            assert a.count_nonzero() == 0, name
            continue
        err, cos = ((a - r).norm() / r.norm()).item(), F.cosine_similarity(a, r, dim=0).item()
        assert err < .01 and cos > .9999, (name, err, cos)
        stats[name] = err, cos
    return stats


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 Triton")
@pytest.mark.parametrize("init", [False, True])
def test_cuda_step(init):
    cuda_errors(257, init)
