"""An independent split-projection oracle for aligned G64 with the next RMSNorm."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.single_stream_g64 import GroupGate


def test_groups_and_initialization():
    gate = GroupGate(1536, 0)
    assert gate.weight.shape == (128, 1536) and not gate.weight.count_nonzero()
    h, q, u = torch.ones(3, 2, 1536)
    y, (beta, alpha), normed = gate(h, q, u)
    torch.testing.assert_close(beta, torch.full_like(beta, .99))
    assert (alpha == 1).all()
    torch.testing.assert_close(y, .99 * h + u)
    torch.testing.assert_close(normed, F.rms_norm(y, (1536,)))
    with torch.no_grad():
        gate.weight[4, -1] = -1.
        gate.weight[64 + 4, -1] = 1.
    q[0, -1] = 0
    y, (beta, alpha), last = gate(h, q, u, False)
    assert last is None and beta[0, 4] > beta[1, 4] and alpha[0, 4] < alpha[1, 4]
    assert torch.equal(torch.where(y[0] != y[1])[0], torch.arange(96, 120))


def compare(rows, cuda, next_norm):
    torch.manual_seed(64)
    device = "cuda" if cuda else "cpu"
    dtype = torch.bfloat16 if cuda else torch.float64
    gate = GroupGate(1536, 0).to(device=device, dtype=torch.float32 if cuda else dtype)
    with torch.no_grad():
        gate.weight.normal_(std=.035)
        gate.bias.uniform_(-2., 2.)
    h, q, u, dy, dn = torch.randn(5, rows, 1536, device=device, dtype=dtype)
    inputs = [v.requires_grad_() for v in (h, q, u, gate.weight, gate.bias)]
    y, (beta, alpha), normalized = gate(h, q, u, next_norm)
    ref = [v.detach().double().requires_grad_() for v in inputs]
    hr, qr, ur, w, b = ref
    br = F.linear(qr, w[:64], b[:64]).sigmoid()
    ar = 2 * F.linear(qr, w[64:], b[64:]).sigmoid()
    expected = hr * br.repeat_interleave(24, -1) + ur * ar.repeat_interleave(24, -1)
    if next_norm:
        nr = F.rms_norm(expected, (1536,), eps=torch.finfo(torch.float32).eps if cuda else None)
        got = torch.autograd.grad((y, normalized), inputs, (dy, dn))
        gold = torch.autograd.grad((expected, nr), ref, (dy.double(), dn.double()))
        yield match(normalized, nr)
    else:
        assert normalized is None
        got = torch.autograd.grad(y, inputs, dy)
        gold = torch.autograd.grad(expected, ref, dy.double())
    for a, r in zip((y, beta, alpha, *got), (expected, br, ar, *gold), strict=True):
        yield match(a, r)


def match(a, r):
    a, r = a.flatten().double(), r.flatten().double()
    return (a - r).norm() / r.norm(), F.cosine_similarity(a, r, dim=0)


@pytest.mark.parametrize("cuda", [False, True])
@pytest.mark.parametrize("next_norm", [False, True])
def test_forward_backward(cuda, next_norm):
    if cuda and not torch.cuda.is_available():
        pytest.skip("Triton BF16")
    for err, cosine in compare(257, cuda, next_norm):
        assert err < (.01 if cuda else 1e-10)
        assert cosine > (.9999 if cuda else 1 - 1e-10)
