"""An independent split-projection oracle for aligned G32 and G64 with the next RMSNorm."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.single_stream_g64 import GroupGate


@pytest.mark.parametrize('groups', [32, 64])
def test_groups_and_initialization(groups):
    gate = GroupGate(1536, 0, groups)
    assert gate.weight.shape == (groups * 2, 1536) and not gate.weight.count_nonzero()
    h, q, u = torch.ones(3, 2, 1536)
    y, (beta, alpha), normed = gate(h, q, u)
    torch.testing.assert_close(beta, torch.full_like(beta, .99))
    assert (alpha == 1).all()
    torch.testing.assert_close(y, .99 * h + u)
    torch.testing.assert_close(normed, F.rms_norm(y, (1536,)))
    with torch.no_grad():
        gate.weight[4, -1] = -1.
        gate.weight[groups + 4, -1] = 1.
    q[0, -1] = 0
    y, (beta, alpha), last = gate(h, q, u, False)
    assert last is None and beta[0, 4] > beta[1, 4] and alpha[0, 4] < alpha[1, 4]
    width = h.size(-1) // groups
    assert torch.equal(torch.where(y[0] != y[1])[0], torch.arange(4 * width, 5 * width))


def compare(rows, cuda, next_norm, groups=64):
    torch.manual_seed(64)
    device = "cuda" if cuda else "cpu"
    dtype = torch.bfloat16 if cuda else torch.float64
    gate = GroupGate(1536, 0, groups).to(device=device, dtype=torch.float32 if cuda else dtype)
    with torch.no_grad():
        gate.weight.normal_(std=.035)
        gate.bias.uniform_(-2., 2.)
    h, q, u, dy, dn = torch.randn(5, rows, 1536, device=device, dtype=dtype)
    inputs = [v.requires_grad_() for v in (h, q, u, gate.weight, gate.bias)]
    y, (beta, alpha), normalized = gate(h, q, u, next_norm)
    ref = [v.detach().double().requires_grad_() for v in inputs]
    hr, qr, ur, w, b = ref
    br = F.linear(qr, w[:groups], b[:groups]).sigmoid()
    ar = 2 * F.linear(qr, w[groups:], b[groups:]).sigmoid()
    width = h.size(-1) // groups
    expected = hr * br.repeat_interleave(width, -1) + ur * ar.repeat_interleave(width, -1)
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
@pytest.mark.parametrize('groups', [32, 64])
def test_forward_backward(cuda, next_norm, groups):
    if cuda and not torch.cuda.is_available():
        pytest.skip("Triton BF16")
    for err, cosine in compare(257, cuda, next_norm, groups):
        assert err < (.01 if cuda else 1e-10)
        assert cosine > (.9999 if cuda else 1 - 1e-10)
