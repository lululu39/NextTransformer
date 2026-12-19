"""Independent GPU checks of the fused step and self-conditioning across blocks."""
from dataclasses import replace

import pytest
import torch

from nexttransformer.methods.endpoint_residual import transition
from nexttransformer.methods.endpoint_residual.kernels import Step
from nexttransformer.models.backbone import norm
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("remaining,gain", [(23, 0.), (13, -.35), (2, 1.)])
def test_step(remaining, gain):
    torch.manual_seed(81)
    data = [torch.randn(2, 1536, 37, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
            for _ in range(3)]
    inputs = [x.requires_grad_() for x in [*data, torch.tensor(gain, device="cuda")]]
    ref = transition(*inputs, remaining)
    actual = Step.apply(*inputs, remaining)
    seed = (torch.randn_like(data[0]), torch.randn_like(data[1]))
    grads = torch.autograd.grad(actual, inputs, seed)
    expected = torch.autograd.grad(ref, inputs, seed)
    for a, b in zip(actual + grads, ref + expected, strict=True):
        torch.testing.assert_close(a.float(), b.float(), rtol=.02, atol=.016)


def test_endpoint_feedback():
    config = replace(debug_config("endpoint_residual", width=128, sequence_len=64), layers=4)
    model = build_model(config, "cuda", seed=42)
    assert torch.count_nonzero(model.feedback) == 0
    with torch.no_grad():
        model.feedback.copy_(torch.tensor([.25, -.5, .75], device="cuda"))
        for layer in model.transformer.h:
            for branch in (layer.attn, layer.mlp):
                branch.c_proj.weight.normal_(std=.03)
    ids = torch.randint(0, config.vocab_size, (2, 64), device="cuda")
    actual, cached = model._ordinary_hidden(ids)
    assert cached is None

    # Carry the previous endpoint explicitly, using the backbone's native attention.
    h = m = model._embed_reference(ids)
    for i, layer in enumerate(model.transformer.h):
        q = h if i == 0 else (h.float() + model.feedback[i-1] * (m.float() - h.float())).to(h.dtype)
        y = h + model._attention_branch(q, ids, i)
        m = y + layer.mlp(norm(y))
        n = config.n_layer - i
        h = m if n == 1 else (h.float() + (m.float() - h.float()) / n).to(h.dtype)
    torch.testing.assert_close(actual.float(), m.float(), rtol=.01, atol=.02)
    params = (model.feedback, model.transformer.h[0].mlp.c_proj.weight)
    upstream = torch.randn_like(m)
    grads = torch.autograd.grad(actual, params, upstream)
    expected = torch.autograd.grad(m, params, upstream)
    assert torch.all(grads[0] != 0)
    for a, b in zip(grads, expected, strict=True):
        assert (a - b).norm() < .025 * b.norm()
