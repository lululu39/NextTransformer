"""The G16 retention and scalar write gates share q and train independently."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.single_stream_g16_alpha import WriteGate
from nexttransformer.methods.single_stream_g16_uniform import UniformGate


def check_initialization(cuda):
    device = "cuda" if cuda else "cpu"
    dtype = torch.bfloat16 if cuda else torch.float32
    base, new = UniformGate(1536, 0).to(device), WriteGate(1536, 0).to(device)
    assert not new.weight[-1].count_nonzero() and new.bias[-1] == 0
    h, q, u = torch.randn(3, 257, 1536, device=device, dtype=dtype)
    # Test alpha=1 with nonzero branches and varied retention values too.
    with torch.no_grad():
        base.weight.normal_(std=.03)
        new.weight[:16].copy_(base.weight)
    old, old_beta = base(h, q, u)
    y, (beta, alpha) = new(h, q, u)
    assert alpha.shape == (257, 1) and (alpha == 1).all()
    assert torch.equal(beta, old_beta) and torch.equal(y, old)


def compare_update(rows, cuda):
    torch.manual_seed(76)
    device = "cuda" if cuda else "cpu"
    dtype = torch.bfloat16 if cuda else torch.float64
    gate = WriteGate(1536, 0).to(device=device, dtype=torch.float32 if cuda else dtype)
    with torch.no_grad():
        gate.weight.normal_(std=.035)
        gate.bias.copy_(torch.linspace(-2., 2., 17, device=device))
    h, q, u = torch.randn(3, rows, 1536, device=device, dtype=dtype)
    inputs = [x.requires_grad_() for x in (h, q, u, gate.weight, gate.bias)]
    ref = [x.detach().double().requires_grad_() for x in inputs]
    y, (beta, alpha) = gate(h, q, u)
    w, b = ref[3:]
    retention = F.linear(ref[1], w[:16], b[:16]).sigmoid()
    write = 2 * F.linear(ref[1], w[16:], b[16:]).sigmoid()
    expected = retention.repeat_interleave(96, -1) * ref[0] + write * ref[2]
    grad = torch.randn_like(y)
    actual = torch.autograd.grad(y, inputs, grad)
    target = torch.autograd.grad(expected, ref, grad.double())
    assert actual[3][-1].norm() > 0 and actual[4][-1].abs() > 0
    for value, oracle in zip((y, beta, alpha, *actual, *actual[3], actual[4][-1]),
                             (expected, retention, write, *target, *target[3], target[4][-1]), strict=True):
        a, r = value.double().flatten(), oracle.flatten()
        yield (a - r).norm() / r.norm(), F.cosine_similarity(a, r, dim=0)


@pytest.mark.parametrize("cuda", [False, True])
def test_write_gate(cuda):
    if cuda and not torch.cuda.is_available():
        pytest.skip("Triton BF16")
    check_initialization(cuda)
    for error, cosine in compare_update(257, cuda):
        assert error < (.01 if cuda else 1e-10)
        assert cosine > (.9999 if cuda else 1 - 1e-10)
