"""Only the direct skip VJP differs from the ordinary forgetting gate."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.single_stream_forgetting import ForgetGate
from nexttransformer.methods.single_stream_forgetting_ste import STEGate


def test_ste_through_shared_norm():
    torch.manual_seed(42)
    gate = STEGate(64).double()
    with torch.no_grad():
        gate.weight.normal_(std=.2)
        gate.bias.zero_()
    h = torch.randn(8, 64, dtype=torch.double, requires_grad=True)
    q = F.rms_norm(h, (64,))
    u = q.sin()
    grad = torch.randn_like(h)
    beta = F.linear(q, gate.weight, gate.bias).sigmoid()
    actual, measured = gate(h, q, u)
    expected = h + u - (1 - beta) * h.detach()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(measured, beta)
    params = (h, gate.weight, gate.bias)
    dh, dw, db = torch.autograd.grad(actual, params, grad, retain_graph=True)
    for a, b in zip((dh, dw, db), torch.autograd.grad(expected, params, grad, retain_graph=True), strict=True):
        torch.testing.assert_close(a, b)
    # The branch and predictor still differentiate through their shared RMSNorm.
    original = torch.autograd.grad(beta * h + u, h, grad)[0]
    torch.testing.assert_close(dh - original, (1 - beta) * grad)
    assert dw.norm() > 0 and db.norm() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton BF16")
@pytest.mark.parametrize("rows", [257, 16384])
def test_fused_ste(rows):
    torch.manual_seed(42)
    base, ste = ForgetGate(1536).cuda(), STEGate(1536).cuda()
    with torch.no_grad():
        base.weight.normal_(std=.035)
        base.bias.fill_(.2)
        ste.load_state_dict(base.state_dict())
    h, q, u, grad = torch.randn(4, rows, 1536, device="cuda", dtype=torch.bfloat16)
    inputs = [x.requires_grad_() for x in (h, q, u)]
    y0, beta0 = base(*inputs)
    y, beta = ste(*inputs)
    assert torch.equal(y, y0) and torch.equal(beta, beta0)
    original = torch.autograd.grad(y0, (*inputs, base.weight, base.bias), grad)
    actual = torch.autograd.grad(y, (*inputs, ste.weight, ste.bias), grad)
    assert torch.equal(actual[0], grad) and torch.equal(actual[2], grad)
    assert not torch.equal(original[0], actual[0])
    for a, b in zip(original[1:], actual[1:], strict=True):
        assert torch.equal(a, b) and b.norm() > 0
