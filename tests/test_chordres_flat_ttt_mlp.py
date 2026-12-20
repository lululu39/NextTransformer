"""Compare both levels of the token-local update to nested autograd."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat_aligned import AlignedSite
from nexttransformer.methods.chordres_flat_ttt_mlp import LOSS_DIVISOR, predict, ttt_write
from nexttransformer.methods.chordres_flat_ttt_mlp.kernels import Predict, Update

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def oracle(h, memory, force, controls):
    x = F.rms_norm(h, (h.size(-1),), eps=1.e-6).reshape(-1, 16, 8)
    a, b = memory.reshape(-1, 16, 8).chunk(2, 1)
    p = (F.silu(x + x @ a) @ b).reshape_as(h)
    _, perp, par, beta, logit = controls.split(1, dim=-1)
    f = F.rms_norm(force, (h.size(-1),), eps=.05**2)
    length = p.square().sum(-1, True).clamp_min(1.e-12 * h.size(-1))
    parallel = p * ((p * f).sum(-1, True) / length)
    step = par * parallel + perp * (f - parallel)
    # Independent variables for the inner differentiation. The outer derivative
    # still reaches h and memory through both the prediction and the target.
    aa, bb = a.clone(), b.clone()
    trial = F.silu(x + x @ aa) @ bb
    loss = (trial - step.reshape_as(trial)).square().sum() / (2 * LOSS_DIVISOR)
    ga, gb = torch.autograd.grad(loss, (aa, bb), create_graph=True)
    grad = torch.cat((ga, gb), dim=1).reshape_as(memory)
    return p, h + step, beta * memory - logit.sigmoid() * grad


def _compare(width, fused):
    h, m, z = [torch.randn(2, width, 79, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
               for _ in range(3)]
    m *= .09
    m[:, :5].zero_()
    z[:, 3:8].zero_()
    c = torch.rand(2, 79, 5, device=h.device)
    c[:, 20:25, 4] = -25.
    c[:, 25:30, 4] = 25.
    inputs = tuple(v.requires_grad_() for v in (h, m, z, c))
    ref = tuple(v.detach().double().requires_grad_() for v in inputs)
    expected = oracle(*ref)
    if fused:
        p = Predict.apply(h, m)
        actual = (p, *Update.apply(h, m, p, z, c))
    else:
        p = predict(*ref[:2])
        actual = (p, *ttt_write(*ref[:2], p, *ref[2:]))
    seeds = tuple(torch.randn_like(v) for v in actual)
    exact = torch.autograd.grad(expected, ref, tuple(v.double() for v in seeds))
    gradients = torch.autograd.grad(actual, inputs if fused else ref, seeds)
    stats = []
    for i, (out, want) in enumerate(zip(actual + gradients, expected + exact, strict=True)):
        out, want = out.detach().double(), want.detach()
        rel = float((out - want).norm() / want.norm().clamp_min(1.e-12))
        cos = float(F.cosine_similarity(out.flatten(), want.flatten(), dim=0))
        assert rel < (.012 if fused else 1.e-10) and cos > .9999, (i, rel, cos)
        stats.append((i, rel, cos))
    return stats


@pytest.mark.parametrize("width", [128, 1536])
def test_forward_backward(width):
    torch.manual_seed(42)
    _compare(width, False)
    _compare(width, True)


def test_learning_from_zero():
    torch.manual_seed(17)
    h = torch.randn(1, 127, 1536, device="cuda", dtype=torch.bfloat16)
    m = torch.zeros_like(h)
    site = AlignedSite(1536, False).cuda()
    p = Predict.apply(h, m)
    assert not p.count_nonzero()
    _, c = site(h, p)
    assert torch.all(c[..., 3] == .5) and torch.all(c[..., 4] == 0.)
    hn, mn = Update.apply(h, m, p, torch.zeros_like(h), c)
    assert torch.equal(hn, h) and torch.equal(mn, m)
    hn, mn = Update.apply(h, m, p, torch.randn_like(h), c)
    a, b = mn.reshape(-1, 16, 8).chunk(2, dim=1)
    assert not a.count_nonzero() and b.norm() > 0
    p = Predict.apply(hn, mn)
    assert p.norm() > 0
    _, twice = Update.apply(hn, mn, p, torch.randn_like(h), c)
    assert twice.reshape(-1, 16, 8)[:, :8].norm() > 0


@pytest.mark.parametrize("beta", [.5, 0.])
def test_outer_memory_gradient(beta):
    # Only the new memory feeds this loss. Both hidden-state paths, the
    # predicted direction, the branch output and the gate logits must train.
    torch.manual_seed(39)
    h, m, z = [torch.randn(1, 193, 1536, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    m *= .04
    c = torch.tensor([.3, .05, .08, beta, .1], device=h.device).expand(1, 193, 5).contiguous()
    inputs = tuple(v.requires_grad_() for v in (h, m, z, c))
    p = Predict.apply(h, m)
    _, mn = Update.apply(h, m, p, z, c)
    ref = tuple(v.detach().double().requires_grad_() for v in inputs)
    truth = oracle(*ref)[2]
    seed = torch.randn_like(m)
    got = torch.autograd.grad(mn, inputs, seed)
    want = torch.autograd.grad(truth, ref, seed.double())
    for i, (a, b) in enumerate(zip(got[:3] + got[3].split(1, -1)[1:],
                                   want[:3] + want[3].split(1, -1)[1:], strict=True)):
        assert b.norm() > 0
        rel = float((a.double() - b).norm() / b.norm())
        assert rel < .02, (i, rel)
