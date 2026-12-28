"""Compare FoldRes against the literal PyTorch expression, including its kinks."""
from types import SimpleNamespace

import pytest
import torch

from launch.train_foldres import FoldCounts
from nexttransformer.methods.foldres import Fold


def check_fold(device, dtype):
    h, u = torch.randn(2, 17, 1536, device=device, dtype=dtype)
    # Both clamp boundaries, the interior, both exterior regions and u = 0.
    h[0, :9] = h.new_tensor([-1, 1, -1, 1, 0, 0, 1, 2, -2])
    u[0, :9] = u.new_tensor([4, 4, -4, -4, 1, 0, 0, -1, 1])
    h.requires_grad_()
    u.requires_grad_()
    b = 0.5 * u.abs()
    expected = h + u - torch.clamp(2 * h, min=-b, max=b)
    actual = Fold()(h, u)
    grad = torch.randn_like(h)
    assert torch.equal(actual, expected)
    for a, b in zip(*(torch.autograd.grad(z, (h, u), grad) for z in (expected, actual)), strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_fold(dtype):
    check_fold("cpu", dtype)


def test_strict_fraction():
    block = SimpleNamespace(attn_add=Fold(), ffn_add=Fold())
    model = SimpleNamespace(config=SimpleNamespace(width=4), transformer=SimpleNamespace(h=[block]),
                            resid_lambdas=torch.ones(1))
    counts = FoldCounts(model)
    for _ in range(2):
        h = torch.tensor([-1., 1., 0., 2.])
        block.attn_add(h, torch.full_like(h, 4.))
        block.ffn_add(h, torch.zeros_like(h))
    assert counts.finish(2) == {"attn_01": .25, "ffn_01": 0.}
    assert block.attn_add.counts is None and block.ffn_add.counts is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires CUDA")
def test_fused_fold():
    check_fold("cuda", torch.bfloat16)
    # A partial final quartet exercises both packing and zero padding in the count.
    h, u, grad = torch.randn(3, 4099, device="cuda", dtype=torch.bfloat16)
    h[::5] = .25 * u[::5]
    u[::7] = 0
    h.requires_grad_()
    u.requires_grad_()
    site = Fold()
    site.counts = torch.zeros(256, device=h.device, dtype=torch.int64)
    pred = site(h, u)
    b = .5 * u.abs()
    expected = h + u - torch.clamp(2 * h, min=-b, max=b)
    assert torch.equal(pred, expected)
    for a, ref in zip(*(torch.autograd.grad(y, (h, u), grad) for y in (pred, expected)), strict=True):
        assert torch.equal(a, ref)
    n = (2 * h.abs() < b).sum()
    assert site.counts.sum() == n
    with torch.no_grad():
        assert torch.equal(site(h, u), expected)
        assert site.counts.sum() == n
        assert torch.equal(site.eval()(h, u), expected)
        assert site.counts.sum() == 2 * n
