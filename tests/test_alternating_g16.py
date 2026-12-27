"""Check group order, full-width inputs, independent gates and the exact skip path."""
import math

import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.alternating_g16 import AlternatingGate, reference_update


def oracle(h, q, branch, weight, bias, parity):
    beta = F.linear(q, weight, bias).sigmoid()
    groups = h.chunk(16, dim=-1)
    skip = [x * beta[..., i // 2, None] if i % 2 == parity else x for i, x in enumerate(groups)]
    return torch.cat(skip, dim=-1) + branch, beta


@pytest.mark.parametrize("block", [0, 1, 22])
def test_mapping(block):
    gate = AlternatingGate(1536, block)
    assert gate.weight.shape == (8, 1536) and gate.bias.shape == (8,)
    assert not gate.weight.count_nonzero()
    torch.testing.assert_close(gate.bias, torch.full_like(gate.bias, math.log(99.)))
    h, q, f = torch.randn(3, 2, 5, 1536)
    y, beta = gate(h, q, f)
    torch.testing.assert_close(beta, torch.full_like(beta, .99))
    for i, actual in enumerate(y.chunk(16, -1)):
        prior = h.chunk(16, -1)[i]
        expected = prior * .99 if i % 2 == block % 2 else prior
        torch.testing.assert_close(actual, expected + f.chunk(16, -1)[i])
    # Every output responds to the same remote input channel.
    with torch.no_grad():
        gate.weight[:, -1] = torch.linspace(-1., 1., 8)
    q.zero_()
    q[..., -1] = 1.
    assert gate(h, q, f)[1][0, 0].unique().numel() == 8


def compare_update(rows, parity, cuda):
    device = "cuda" if cuda else "cpu"
    dtype = torch.bfloat16 if cuda else torch.float64
    torch.manual_seed(87)
    h, q, f = torch.randn(3, rows, 1536, device=device, dtype=dtype)
    w = torch.randn(8, 1536, device=device, dtype=torch.float32 if cuda else dtype) * .035
    b = torch.linspace(-2., math.log(99.), 8, device=device, dtype=w.dtype)
    inputs = [x.requires_grad_() for x in (h, q, f, w, b)]
    ref = [x.detach().double().requires_grad_() for x in inputs]
    update = reference_update
    if cuda:
        from nexttransformer.methods.alternating_g16.kernels import AlternatingAdd
        update = AlternatingAdd.apply
    y, beta = update(*inputs, parity)
    expected, gates = oracle(*ref, parity)
    grad = torch.randn_like(y)
    actual = torch.autograd.grad(y, inputs, grad)
    target = torch.autograd.grad(expected, ref, grad.double())
    assert torch.equal(actual[2], grad)
    for i in range(1 - parity, 16, 2):
        sl = slice(i * 96, (i + 1) * 96)
        assert torch.equal(y[..., sl], h[..., sl] + f[..., sl])
        assert torch.equal(actual[0][..., sl], grad[..., sl])
    for a, b in zip((y, beta, *actual, *actual[-2]), (expected, gates, *target, *target[-2]), strict=True):
        a, b = a.double().flatten(), b.flatten()
        yield (a - b).norm() / b.norm(), F.cosine_similarity(a, b, dim=0)


@pytest.mark.parametrize("parity", [0, 1])
@pytest.mark.parametrize("cuda", [False, True])
def test_update(parity, cuda):
    if cuda and not torch.cuda.is_available():
        pytest.skip("Triton BF16")
    for error, cosine in compare_update(257, parity, cuda):
        assert error < (.01 if cuda else 1e-10)
        assert cosine > (.9999 if cuda else 1 - 1e-10)
