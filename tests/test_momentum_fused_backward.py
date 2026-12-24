"""Dynamic G16 training uses the fused backward and preserves the original gradients."""
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from nexttransformer.methods.memres_g16_momentum import FOUR_BAND, MomentumSite
from nexttransformer.methods.memres_g16_momentum.fused_backward import ReadForWrite, read_for_write
from nexttransformer.methods.memres_g16_momentum.kernels import Write
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("width", [1024, 1536])
@pytest.mark.parametrize("rows", [1, 257, 1024])
def test_fused_gradients(width, rows):
    torch.manual_seed(42)
    site = MomentumSite(width, FOUR_BAND).cuda()
    h, m, f = [torch.randn(width, rows, device="cuda", dtype=torch.bfloat16).T.requires_grad_()
               for _ in range(3)]
    with torch.no_grad():
        site.token_weight.normal_(std=.03)
        site.mu.fill_(.4)
        site.steps[1].add_(.5)
        if rows > 1:
            m[:5].zero_()
            f[5:10].zero_()
    seeds = tuple(torch.randn_like(h) for _ in range(3))

    def evaluate(fused):
        q, c, x, mem = read_for_write(site, h, m) if fused else (*site(h, m), h, m)
        # Include both the branch and direct state paths in the adjoint.
        out = (q, *Write.apply(x, mem, q * f, c, False))
        grads = torch.autograd.grad(out, (h, m, f, *site.parameters()), seeds)
        return (c, *out, *grads)

    for stock, fused in zip(evaluate(False), evaluate(True), strict=True):
        assert torch.equal(stock, fused)


def test_fallback():
    h, m = [torch.randn(7, 1024, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    for rates, static in [((), False), ((.75,), False), (FOUR_BAND, True)]:
        site = MomentumSite(1024, rates, static_beta=static).cuda()
        q, c, x, mem = read_for_write(site, h, m)
        expected_q, expected_c = site(h, m)
        assert x is h and mem is m
        assert torch.equal(q, expected_q) and torch.equal(c, expected_c)


@pytest.mark.parametrize("method,enabled", [
    ("memres_g16_momentum", True),
    ("memres_g16_momentum_beta75", True),
    ("memres_g1_momentum", False),
    ("memres_g4_momentum", False),
    ("memres_g16_momentum_static", False),
])
def test_model_dispatch(method, enabled):
    config = replace(debug_config(method, width=1024, sequence_len=64), heads=8)
    model = build_model(config, "cuda", seed=42)
    ids = torch.arange(64, device="cuda").reshape(1, -1)
    with patch.object(ReadForWrite, "apply", wraps=ReadForWrite.apply) as fused:
        model.eval()
        model(ids)
        model.train()
        with torch.no_grad():
            model(ids)
        assert fused.call_count == 0
        model(ids, ids.roll(-1, 1)).backward()
        expected = 2 * config.n_layer - 1 if enabled else 0
        assert fused.call_count == expected
