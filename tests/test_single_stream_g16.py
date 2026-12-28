"""Full-width four-band retention on every channel of both sublayers."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.single_stream_g16 import GroupGate, reference_update


def test_bands_and_full_input():
    gate = GroupGate(1536, 0)
    assert not gate.weight.count_nonzero()
    h = torch.ones(2, 1536, requires_grad=True)
    q = torch.zeros_like(h)
    y, beta = gate(h, q, torch.zeros_like(h))
    init = torch.tensor([.2, .4, .6, .8]).repeat_interleave(4)
    torch.testing.assert_close(beta, init.expand(2, 16))
    expected = init.repeat_interleave(96).expand_as(h)
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close(torch.autograd.grad(y.sum(), h)[0], expected)
    with torch.no_grad():
        gate.weight[:, -1] = torch.arange(1, 17) * .1
    q[1, -1] = 1
    _, beta = gate(h, q, torch.zeros_like(h))
    assert (beta[1] > beta[0]).all()


def compare_update(rows, cuda):
    device = "cuda" if cuda else "cpu"
    dtype = torch.bfloat16 if cuda else torch.float64
    torch.manual_seed(87)
    h, q, u = torch.randn(3, rows, 1536, device=device, dtype=dtype)
    w = torch.randn(16, 1536, device=device, dtype=torch.float32 if cuda else dtype) * .035
    b = torch.linspace(-2., 2., 16, device=device, dtype=w.dtype)
    inputs = [x.requires_grad_() for x in (h, q, u, w, b)]
    ref = [x.detach().double().requires_grad_() for x in inputs]
    update = reference_update
    if cuda:
        from nexttransformer.methods.single_stream_g16.kernels import GroupAdd
        update = GroupAdd.apply
    y, beta = update(*inputs)
    gates = F.linear(ref[1], ref[3], ref[4]).sigmoid()
    expected = gates.repeat_interleave(96, -1) * ref[0] + ref[2]
    grad = torch.randn_like(y)
    actual = torch.autograd.grad(y, inputs, grad)
    target = torch.autograd.grad(expected, ref, grad.double())
    assert torch.equal(actual[2], grad)
    for value, oracle in zip((y, beta, *actual, *actual[3]), (expected, gates, *target, *target[3]), strict=True):
        a, r = value.double().flatten(), oracle.flatten()
        yield (a - r).norm() / r.norm(), F.cosine_similarity(a, r, dim=0)


@pytest.mark.parametrize("cuda", [False, True])
def test_update(cuda):
    if cuda and not torch.cuda.is_available():
        pytest.skip("Triton BF16")
    for error, cosine in compare_update(257, cuda):
        assert error < (.01 if cuda else 1e-10)
        assert cosine > (.9999 if cuda else 1 - 1e-10)


def test_uniform_gate():
    from nexttransformer.methods.single_stream_g16_uniform import UniformGate

    gate = UniformGate(1536, 0)
    assert gate.weight.shape == (16, 1536) and not gate.weight.count_nonzero()
    h = torch.ones(2, 1536, requires_grad=True)
    q = torch.zeros_like(h)
    y, beta = gate(h, q, torch.zeros_like(h))
    torch.testing.assert_close(beta, torch.full((2, 16), .99))
    torch.testing.assert_close(y, .99 * h)
    torch.testing.assert_close(torch.autograd.grad(y.sum(), h)[0], .99 * torch.ones_like(h))
    with torch.no_grad():
        gate.weight[0, -1] = 1
    q[1, -1] = 1
    _, beta = gate(h, q, torch.zeros_like(h))
    assert beta[1, 0] > beta[0, 0]
    assert torch.equal(beta[1, 1:], beta[0, 1:])
