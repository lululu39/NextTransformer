"""Independent channel-wise reference for the packed low-rank projections."""
import math

import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.single_stream_lr64 import ChannelGate
from nexttransformer.methods.single_stream_lr16 import Rank16Gate


def oracle(h, q, u, down, up, bias):
    db, da = down.chunk(2, 0)
    b = F.linear(F.linear(q, db), up[0], bias[0]).sigmoid()
    a = 2 * F.linear(F.linear(q, da), up[1], bias[1]).sigmoid()
    return b * h + a * u


@pytest.mark.parametrize("kind, rank", [(ChannelGate, 64), (Rank16Gate, 16)])
def test_initialization_and_paths(kind, rank):
    gate = kind(1536, 0)
    assert gate.down.shape == (2 * rank, 1536) and gate.up.shape == (2, 1536, rank)
    assert not torch.equal(*gate.down.chunk(2, 0))
    assert not gate.up.count_nonzero() and not gate.bias[1].count_nonzero()
    h, q, u = torch.randn(3, 4, 1536)
    y, (beta, alpha) = gate(h, q, u)
    torch.testing.assert_close(beta, torch.full_like(h, .99))
    assert (alpha == 1).all()
    torch.testing.assert_close(y, .99 * h + u)
    y.sum().backward()
    assert not gate.down.grad.count_nonzero()
    assert gate.up.grad[0].norm() > 0 and gate.up.grad[1].norm() > 0
    with torch.no_grad():
        gate.up[1, 7, 2] = 1.
    _, (b, a) = gate(h, q, u)
    assert torch.equal(beta, b)
    assert (a != alpha).any(0).nonzero().flatten().tolist() == [7]


def compare(rows, cuda, kind=ChannelGate):
    torch.manual_seed(42)
    device = "cuda" if cuda else "cpu"
    dtype = torch.bfloat16 if cuda else torch.float64
    gate = kind(1536, 0).to(device=device, dtype=torch.float32 if cuda else dtype)
    with torch.no_grad():
        gate.up.normal_(std=.075)
        gate.bias[0].fill_(math.log(99.))
        gate.bias[1].uniform_(-.7, .7)
    h, q, u, dy = torch.randn(4, rows, 1536, device=device, dtype=dtype)
    inputs = [v.requires_grad_() for v in (h, q, u, gate.down, gate.up, gate.bias)]
    y, _ = gate(h, q, u)
    actual = torch.autograd.grad(y, inputs, dy)
    ref = [x.detach().double().requires_grad_() for x in inputs]
    expected = oracle(*ref)
    target = torch.autograd.grad(expected, ref, dy.double())
    for i, (value, gold) in enumerate(zip((y, *actual), (expected, *target), strict=True)):
        # Report each half of every gate parameter separately.
        halves = 2 if i >= 4 else 1
        for a, b in zip(value.chunk(halves), gold.chunk(halves), strict=True):
            a, b = a.flatten().double(), b.flatten()
            yield (a - b).norm() / b.norm(), F.cosine_similarity(a, b, dim=0)


@pytest.mark.parametrize("cuda", [False, True])
@pytest.mark.parametrize("kind", [ChannelGate, Rank16Gate])
def test_update(cuda, kind):
    if cuda and not torch.cuda.is_available():
        pytest.skip("Triton BF16")
    for error, cosine in compare(257, cuda, kind):
        assert error < (.01 if cuda else 1e-10)
        assert cosine > (.9999 if cuda else 1 - 1e-10)


def test_kimi_style_init():
    from types import SimpleNamespace
    from nexttransformer.methods.single_stream_lr64_kda import init

    torch.manual_seed(42)
    gate = ChannelGate(1536, 0)
    bias = gate.bias.detach().clone()
    init(SimpleNamespace(residual_maps=[gate]))
    assert torch.equal(gate.bias, bias)
    for weights in (gate.down, gate.up):
        halves = weights.view(2, -1)
        torch.testing.assert_close(halves.std(1), torch.full((2,), .02), atol=.0003, rtol=0.)
        assert not torch.equal(*halves)
    h, q, u = torch.randn(3, 8, 1536)
    y, (beta, alpha) = gate(h, q, u)
    assert beta.std() > 0 and alpha.std() > 0
    y.sum().backward()
    for p in (gate.down, gate.up):
        assert (p.grad.view(2, -1).norm(dim=1) > 0).all()
