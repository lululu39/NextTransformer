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
    assert not block.attn_add._forward_hooks and not block.ffn_add._forward_hooks
