"""Single-stream gate, shared pre-norm, initialization and validation diagnostics."""
import math

import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.single_stream_forgetting import ForgetGate, reference_update


def test_identity_initialization():
    layer = ForgetGate(64)
    assert not layer.weight.count_nonzero()
    assert layer.bias.item() == pytest.approx(math.log(99.))
    h, q, branch = torch.randn(3, 2, 5, 64)
    y, beta = layer(h, q, branch)
    torch.testing.assert_close(beta, torch.full_like(beta, .99))
    torch.testing.assert_close(y, .99 * h + branch)


def test_gate_histogram():
    from launch.train_single_stream_forgetting import summarize
    sampled = torch.tensor([[.125, .375, .625, .875], [0., .5, 1., 1.]])
    stats = summarize(sampled, 1)
    assert list(stats) == ["attn_01", "ffn_01"]
    for row, summary in zip(sampled, stats.values(), strict=True):
        assert sum(summary["counts"]) == 4
        assert summary["mean"] == pytest.approx(row.mean().item())
        assert summary["std"] == pytest.approx(row.std(correction=0).item())
    assert stats["ffn_01"]["counts"][-1] == 2


def compare_update(rows):
    from nexttransformer.methods.single_stream_forgetting.kernels import GatedAdd
    torch.manual_seed(42)
    h, q, f = torch.randn(3, rows, 1536, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(1, 1536, device="cuda") * .035
    b = torch.tensor([math.log(99.)], device="cuda")
    inputs = [x.requires_grad_() for x in (h, q, f, w, b)]
    ref = [x.detach().double().requires_grad_() for x in inputs]
    y, beta = GatedAdd.apply(*inputs)
    expected, gate = reference_update(*ref)
    grad = torch.randn_like(y)
    actual = torch.autograd.grad(y, inputs, grad)
    target = torch.autograd.grad(expected, ref, grad.double())
    assert torch.equal(actual[2], grad)
    for a, b in zip((y, beta, *actual), (expected, gate, *target), strict=True):
        a, b = a.double().flatten(), b.flatten()
        yield (a - b).norm() / b.norm(), F.cosine_similarity(a, b, dim=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton BF16")
def test_gated_add(rows=257):
    for error, cosine in compare_update(rows):
        assert error < .01
        assert cosine > .9999
