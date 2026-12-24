"""All Momentum training sites use the fused backward and preserve the original gradients."""
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from nexttransformer.methods.memres_g16_momentum import FOUR_BAND, MomentumSite
from nexttransformer.methods.memres_g16_momentum.fused_backward import ReadForWrite, read_for_write
from nexttransformer.methods.memres_g16_momentum.kernels import Read, Write
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("width", [768, 1024, 1536, 2048])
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


@pytest.mark.parametrize("rates,static", [
    ((), False),
    ((.75,), False),
    ((.2, .4, .6, .8), False),
    (FOUR_BAND, False),
    (FOUR_BAND, True),
])
def test_shared_step(rates, static):
    torch.manual_seed(42)
    # A partial final 128-column tile covers widths outside the initial benchmark.
    width = 832
    site = MomentumSite(width, rates, static_beta=static).cuda()
    h, m = [torch.randn(257, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            for _ in range(2)]
    with torch.no_grad():
        site.token_weight.normal_(std=.03)
        site.mu.fill_(.4)
        site.steps[1].add_(.5)
    seeds = (torch.randn_like(h), torch.randn_like(m))

    def evaluate(fused):
        if fused:
            x, mem = site.step(h, m, torch.mul, other=.25)
        else:
            q, c = site(h, m)
            x, mem = Write.apply(h, m, q * .25, c, site.eta_first)
        outputs = (x, mem) if rates else (x,)
        grads = torch.autograd.grad(outputs, (h, m, *site.parameters()), seeds[:len(outputs)])
        return (*outputs, *grads)

    with patch.object(ReadForWrite, "apply", wraps=ReadForWrite.apply) as fused:
        candidate = evaluate(True)
        assert fused.call_count == 1
    for a, b in zip(candidate, evaluate(False), strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("method", [
    "memres_g16_momentum", "memres_g16_momentum_beta75",
    "memres_g1_momentum", "memres_g4_momentum", "memres_g16_momentum_static",
])
def test_model_dispatch(method):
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
        assert fused.call_count == 2 * config.n_layer


@pytest.mark.parametrize("rates,static", [
    ((), False), ((.75,), False), ((.2, .4, .6, .8), False),
    (FOUR_BAND, False), (FOUR_BAND, True),
])
def test_bf16_scale_reduction(rates, static):
    """BF16-sharded scales must sum over their projection rows in FP32."""
    torch.manual_seed(42)
    site = MomentumSite(1024, rates, static_beta=static).to(device="cuda", dtype=torch.bfloat16)
    h, m, f = [torch.randn(257, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
               for _ in range(3)]
    with torch.no_grad():
        site.token_weight.normal_(std=.035)
        site.mu.fill_(.28)
        site.steps[1].add_(.52)
        site.mix_scales.fill_(.11)
    seeds = (torch.randn_like(h), torch.randn_like(m))

    def evaluate(fused):
        if fused:
            x, mem = site.step(h, m, torch.mul, f)
        else:
            # Match the MoE reference: promote each shared scalar before broadcasting.
            scales = site.mix_scales.float()
            rows = [scales[:1], scales[1:2].expand(2)]
            biases = [site.mu, site.steps]
            if rates:
                count = 1 if static else 1 + len(rates)
                rows.append(scales[2:].expand(count))
                biases.append(site.write_bias[:count])
            weight = site.token_weight.float() * torch.cat(rows)[:, None]
            q, c = Read.apply(h, m, weight, torch.cat(biases).float())
            if static:
                c = torch.cat((c, site.write_bias[1:].expand(h.size(0), -1)), -1)
            x, mem = Write.apply(h, m, q * f, c, site.eta_first)
        outputs = (x, mem) if rates else (x,)
        grads = torch.autograd.grad(outputs, (h, m, f, *site.parameters()), seeds[:len(outputs)])
        return (*outputs, *grads)

    for a, b in zip(evaluate(False), evaluate(True), strict=True):
        assert torch.equal(a, b)
