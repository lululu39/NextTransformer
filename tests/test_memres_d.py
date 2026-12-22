"""MemRes-D keeps the smeared residual and normalizes only the branch read."""
from unittest.mock import patch

import pytest
import torch

from nexttransformer.methods.chordres_update_soft_force import unit_rms
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model


PAIRS = [
    ("memres_d", "chordres_flat_group16_single_norm"),
    ("memres_d_beta75", "chordres_flat_single_norm_beta75"),
]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("method,control", PAIRS)
def test_direct_smear(method, control):
    def build(name):
        config = debug_config(name, width=128, sequence_len=64)
        return build_model(config, "cuda", seed=42)

    model, old = build(method), build(control)
    ids = torch.arange(64, device="cuda").repeat(2, 1)
    with torch.no_grad():
        # Make the difference observable even with the zero-initialized output projections.
        model.smear_lambda.fill_(.7)
        old.load_state_dict(model.state_dict(), strict=True)
        smeared = model._embed_reference(ids)
        h, memory = model._ordinary_hidden(ids)
        old_h, _ = old._ordinary_hidden(ids)
        assert memory is None
        assert torch.equal(h, smeared)
        assert not torch.equal(old_h, smeared)
        assert torch.equal(old_h, unit_rms(smeared).to(smeared.dtype))

        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        for site in model.residual_maps:
            site.token_weight.normal_(std=.04)
            site.mu.fill_(.3)
        old.load_state_dict(model.state_dict(), strict=True)

    # Compare to the original recurrence with only the initial state replaced.
    with patch("nexttransformer.methods.chordres_flat_complement_delta.initial_state",
               side_effect=lambda x, groups: (x, torch.zeros_like(x))):
        expected, _ = old._ordinary_hidden(ids)
    actual, _ = model._ordinary_hidden(ids)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    seed = torch.randn_like(actual)

    def grads(net, output):
        return torch.autograd.grad(output, (net.smear_lambda, net.smear_gate.weight,
                                             net.residual_maps[1].token_weight), seed)

    for a, b in zip(grads(model, actual), grads(old, expected), strict=True):
        assert torch.isfinite(a).all() and a.count_nonzero()
        torch.testing.assert_close(a, b, rtol=0, atol=0)
