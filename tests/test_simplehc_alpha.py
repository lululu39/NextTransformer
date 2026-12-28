"""Check the independent scalar step before SimpleHC consumes each branch."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.simplehc_alpha import BranchStep


def test_token_step():
    step = BranchStep(96)
    x, u = torch.randn(2, 3, 5, 96)
    y, alpha = step(x, u)
    assert alpha.shape == (3, 5, 1)
    torch.testing.assert_close(alpha, torch.full_like(alpha, .05))
    torch.testing.assert_close(y, .05 * u)
    assert step.scale.item() == pytest.approx(.01)
    with torch.no_grad():
        step.weight[0, -1] = 25.
    y, alpha = step(x, u)
    assert alpha.std() > 0 and alpha.min() > 0 and alpha.max() < 2
    torch.testing.assert_close(y, alpha * u)


def errors(rows, init):
    torch.manual_seed(117 + torch.cuda.current_device())
    m = BranchStep(1536).cuda()
    with torch.no_grad():
        if not init:
            m.weight.normal_(std=.3)
            m.bias.fill_(-.2)
            m.scale.fill_(.08)
    x, f = torch.randn(2, rows, 1536, device="cuda", dtype=torch.bfloat16)
    inputs = (x.requires_grad_(), f.requires_grad_(), *m.parameters())
    ref = [a.detach().double().requires_grad_() for a in inputs]
    q, u, w, b, s = ref
    a = 2 * (F.linear(q, w) * s + b).sigmoid()
    expected = (u * a).bfloat16(), a
    actual = m(x, f)
    dy = torch.randn_like(f)
    # The production backward receives only a gradient for the modulated output.
    grad = torch.autograd.grad(actual[0], inputs, dy)
    oracle = torch.autograd.grad(expected[0], ref, dy)
    stats = {}
    for key, t, r in zip(("output", "gate", "q", "f", "w", "b", "s"),
                         actual + grad, expected + oracle, strict=True):
        t, r = t.double().flatten(), r.double().flatten()
        if not r.count_nonzero():
            assert not t.count_nonzero(), key
            continue
        error = ((t - r).norm() / r.norm()).item()
        cosine = F.cosine_similarity(t, r, dim=0).item()
        assert error < .01 and cosine > .9999, (key, error, cosine)
        stats[key] = (error, cosine)
    return stats


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 Triton")
@pytest.mark.parametrize("init", [True, False])
def test_fused_step(init):
    errors(257, init)
