"""Check both single-stream updates against an independent unit-key formulation."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.memres_single import reference_write
from nexttransformer.methods.memres_single.kernels import Write

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def oracle(h, force, gates):
    x = F.normalize(h + force, dim=-1)
    u = force - (force * x).sum(-1, keepdim=True) * x
    key = F.normalize(u, dim=-1)
    b = h if gates.size(-1) == 1 else h * gates[..., 1:].repeat_interleave(h.size(-1) // 16, -1)
    return b + gates[..., :1] * (u - (key * b).sum(-1, keepdim=True) * key)


@pytest.mark.parametrize("count", [1, 17])
@pytest.mark.parametrize("width", [128, 1536])
def test_single_write(count, width):
    torch.manual_seed(42)
    h, f, seed = [torch.randn(2, width, 37, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
                  for _ in range(3)]
    gates = torch.randn(2, 37, count, device="cuda").sigmoid()
    inputs = tuple(x.requires_grad_() for x in (h, f, gates))
    full = tuple(x.detach().double().requires_grad_() for x in inputs)
    y = oracle(*full)
    expected = (y, *torch.autograd.grad(y, full, seed.double()))
    for write in (reference_write, Write.apply):
        pred = write(*inputs)
        grads = torch.autograd.grad(pred, inputs, seed)
        for got, target in zip((pred, *grads), expected, strict=True):
            a, b = got.detach().double().flatten(), target.detach().flatten()
            assert (a - b).norm() < .01 * b.norm()
            assert F.cosine_similarity(a, b, dim=0) > .9999


@pytest.mark.parametrize("count", [1, 17])
def test_zero_output(count):
    h = torch.randn(3, 1536, device="cuda", dtype=torch.bfloat16)
    f = torch.zeros_like(h, requires_grad=True)
    c = torch.full((3, count), .5, device=h.device)
    if count == 17:
        c[:, 1:] = torch.tensor([.2, .4, .6, .8], device=h.device).repeat_interleave(4)
    for write in (reference_write, Write.apply):
        y = write(h, f, c)
        target = h if count == 1 else (h.float() * c[:, 1:].repeat_interleave(96, -1)).bfloat16()
        torch.testing.assert_close(y, target, rtol=0, atol=0)
        df, = torch.autograd.grad(y.sum(), f)
        assert torch.isfinite(df).all() and df.norm() > 0
        torch.testing.assert_close(write(h, h, c), target, rtol=0, atol=0)


def test_matching_unit_retention():
    h, f = [torch.randn(5, 1536, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    c = torch.ones(5, 17, device=h.device)
    c[:, 0].uniform_()
    for write in (reference_write, Write.apply):
        torch.testing.assert_close(write(h, f, c), write(h, f, c[:, :1]), rtol=0, atol=0)
