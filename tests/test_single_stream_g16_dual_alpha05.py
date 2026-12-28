"""Paired initialization of the aligned Dual G16 write gates."""
import pytest
import torch

from nexttransformer.methods.single_stream_g16_dual import DualGate
from nexttransformer.methods.single_stream_g16_dual_alpha05 import SmallWriteGate


@pytest.mark.parametrize("cuda", [False, True])
def test_initial_step(cuda):
    if cuda and not torch.cuda.is_available():
        pytest.skip("BF16 Triton")
    device = "cuda" if cuda else "cpu"
    dtype = torch.bfloat16 if cuda else torch.float32
    parent = DualGate(1536, 0).to(device)
    gate = SmallWriteGate(1536, 0).to(device)
    assert torch.equal(gate.weight, parent.weight)
    assert torch.equal(gate.bias[:16], parent.bias[:16])
    h, q, u = torch.randn(3, 257, 1536, device=device, dtype=dtype)
    y, (beta, alpha) = gate(h, q, u)
    torch.testing.assert_close(beta, torch.full_like(beta, .99))
    torch.testing.assert_close(alpha, torch.full_like(alpha, .05))
    expected = .99 * h.float() + .05 * u.float()
    assert (y.float() - expected).norm() / expected.norm() < (.003 if cuda else 1.e-6)
    with torch.no_grad():
        gate.weight[16, -1] = 1.
    _, (new_beta, new_alpha) = gate(h, q, u)
    assert torch.equal(beta, new_beta) and torch.equal(alpha[..., 1:], new_alpha[..., 1:])
    assert new_alpha[..., 0].std() > 0
