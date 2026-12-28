"""Scalar and grouped write gates share q with G16 retention and train independently."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.single_stream_g16_alpha import WriteGate
from nexttransformer.methods.single_stream_g16_uniform import UniformGate
from nexttransformer.methods.single_stream_g16_dual import DualGate


def check_initialization(cuda, groups=1):
    device = "cuda" if cuda else "cpu"
    dtype = torch.bfloat16 if cuda else torch.float32
    gate_type = WriteGate if groups == 1 else DualGate
    base, new = UniformGate(1536, 0).to(device), gate_type(1536, 0).to(device)
    assert not new.weight[16:].count_nonzero() and not new.bias[16:].count_nonzero()
    h, q, u = torch.randn(3, 257, 1536, device=device, dtype=dtype)
    # Test alpha=1 with nonzero branches and varied retention values too.
    with torch.no_grad():
        base.weight.normal_(std=.03)
        new.weight[:16].copy_(base.weight)
    old, old_beta = base(h, q, u)
    y, (beta, alpha) = new(h, q, u)
    assert alpha.shape == (257, groups) and (alpha == 1).all()
    assert torch.equal(beta, old_beta) and torch.equal(y, old)


def compare_update(rows, cuda, groups=1):
    torch.manual_seed(76)
    device = "cuda" if cuda else "cpu"
    dtype = torch.bfloat16 if cuda else torch.float64
    gate_type = WriteGate if groups == 1 else DualGate
    gate = gate_type(1536, 0).to(device=device, dtype=torch.float32 if cuda else dtype)
    with torch.no_grad():
        gate.weight.normal_(std=.035)
        gate.bias.copy_(torch.linspace(-2., 2., 16 + groups, device=device))
    h, q, u = torch.randn(3, rows, 1536, device=device, dtype=dtype)
    inputs = [x.requires_grad_() for x in (h, q, u, gate.weight, gate.bias)]
    ref = [x.detach().double().requires_grad_() for x in inputs]
    y, (beta, alpha) = gate(h, q, u)
    w, b = ref[3:]
    retention = F.linear(ref[1], w[:16], b[:16]).sigmoid()
    write = 2 * F.linear(ref[1], w[16:], b[16:]).sigmoid()
    scales = write if groups == 1 else write.repeat_interleave(96, -1)
    expected = retention.repeat_interleave(96, -1) * ref[0] + scales * ref[2]
    grad = torch.randn_like(y)
    actual = torch.autograd.grad(y, inputs, grad)
    target = torch.autograd.grad(expected, ref, grad.double())
    assert (actual[3].norm(dim=1) > 0).all() and (actual[4].abs() > 0).all()
    for value, oracle in zip((y, beta, alpha, *actual, *actual[3], actual[4][-1]),
                             (expected, retention, write, *target, *target[3], target[4][-1]), strict=True):
        a, r = value.double().flatten(), oracle.flatten()
        yield (a - r).norm() / r.norm(), F.cosine_similarity(a, r, dim=0)


@pytest.mark.parametrize("cuda", [False, True])
@pytest.mark.parametrize("groups", [1, 16])
def test_write_gate(cuda, groups):
    if cuda and not torch.cuda.is_available():
        pytest.skip("Triton BF16")
    check_initialization(cuda, groups)
    for error, cosine in compare_update(257, cuda, groups):
        assert error < (.01 if cuda else 1e-10)
        assert cosine > (.9999 if cuda else 1 - 1e-10)


def test_aligned_groups():
    gate = DualGate(1536, 0)
    assert gate.weight.shape == (32, 1536)
    with torch.no_grad():
        gate.weight[3, -1] = -1.
        gate.weight[16 + 3, -1] = 1.
    h = torch.ones(2, 1536)
    q = torch.zeros_like(h)
    q[1, -1] = 1.
    y, (beta, alpha) = gate(h, q, h)
    assert beta[1, 3] < beta[0, 3] and alpha[1, 3] > alpha[0, 3]
    changed = (y[1] != y[0]).nonzero().flatten()
    assert torch.equal(changed, torch.arange(3 * 96, 4 * 96))
    torch.testing.assert_close(y[:, 3 * 96], beta[:, 3] + alpha[:, 3])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton BF16")
@torch.no_grad()
def test_merged_projection_matches_two_g16_projections():
    h, q, u = torch.randn(3, 257, 1536, device="cuda", dtype=torch.bfloat16)
    dual = DualGate(1536, 0).cuda()
    single = UniformGate(1536, 0).cuda()
    dual.weight.normal_(std=.035)
    dual.bias.uniform_(-2., 2.)
    _, (beta, alpha) = dual(h, q, u)
    for offset, expected in ((0, beta), (16, alpha * .5)):
        single.weight.copy_(dual.weight[offset:offset + 16])
        single.bias.copy_(dual.bias[offset:offset + 16])
        _, observed = single(h, q, u)
        assert torch.equal(observed, expected)
