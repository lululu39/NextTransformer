"""Check full-width GDN decay with independent group speeds and one global correction."""
from copy import deepcopy

import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat_single_norm_gdn import DecaySite, reference_write
from nexttransformer.methods.chordres_flat_single_norm_gdn.kernels import Write


def compare(rows):
    def state():
        return torch.randn(1536, rows, device="cuda", dtype=torch.bfloat16).T

    site = DecaySite(1536, False).cuda()
    with torch.no_grad():
        site.log_decay.copy_(torch.linspace(.1, 15., 16, device="cuda").log())
        site.write_bias[[0, *range(2, 17)]] = torch.linspace(-7., 1., 16, device="cuda")
        site.token_weight.normal_(std=.2)
        site.mu.fill_(.4)
    h, m, z = state(), state(), state()
    m[:7].zero_()
    z[8:17].zero_()
    seeds = (state(), state(), state())

    def run(module, dtype, write):
        inputs = [t.to(dtype).requires_grad_() for t in (h, m, z)]
        q, c, x, v = module(*inputs[:2])
        out = q, *write(x, v, inputs[2], c)
        grads = torch.autograd.grad(out, [*inputs, *module.parameters()], tuple(t.to(dtype) for t in seeds))
        return tuple(t.detach().double().flatten() for t in (*out, c, *grads))

    actual = run(site, torch.bfloat16, Write.apply)
    target = run(deepcopy(site).double(), torch.float64, reference_write)
    stats = []
    for a, b in zip(actual, target, strict=True):
        rel = float((a - b).norm() / b.norm().clamp_min(1.e-12))
        cos = float(F.cosine_similarity(a, b, dim=0))
        assert rel < .01 and cos > .9999, (rel, cos)
        stats.append((rel, cos))
    return stats


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rows", [513, 1024])
def test_gdn_kernel(rows):
    torch.manual_seed(42)
    compare(rows)


def test_group_speeds():
    site = DecaySite(1536, False).double()
    h = torch.ones(2, 1536, dtype=torch.float64)
    with torch.no_grad():
        site.log_decay.copy_(torch.arange(1, 17, dtype=torch.float64).log())
    _, c, _, _ = site(h, torch.zeros_like(h))
    rates = c[:, [3, *range(5, 20)]].exp()
    expected = .5 ** torch.arange(1, 17, dtype=torch.float64)
    torch.testing.assert_close(rates, expected.expand_as(rates))
    assert not hasattr(DecaySite(1536, True), "log_decay")
