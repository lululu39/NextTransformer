"""Uniform retention changes only the initial 16 beta logits."""
import pytest
import torch

from nexttransformer.methods.chordres_flat_single_norm_bias import BiasSite
from nexttransformer.methods.chordres_flat_single_norm_uniform import UniformSite


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_uniform_retention():
    site = UniformSite(1536, False).cuda()
    control = BiasSite(1536, False).cuda()
    h = torch.randn(1, 19, 1536, device="cuda", dtype=torch.bfloat16)
    m = torch.randn_like(h)
    rates = torch.linspace(.1, .9, 16, device=h.device)
    for _ in range(2):
        q, c = site(h, m)
        ref_q, ref = control(h, m)
        torch.testing.assert_close(q, ref_q, atol=0, rtol=0)
        torch.testing.assert_close(c[..., [0, 1, 2, 4]], ref[..., [0, 1, 2, 4]], atol=0, rtol=0)
        beta = torch.cat((c[..., 3:4], c[..., 5:].sigmoid()), -1)
        torch.testing.assert_close(beta, rates.expand_as(beta))
        assert site.write_bias.requires_grad and not site.token_weight.count_nonzero()
        assert site.token_weight.shape == (20, 1536)
        dw, db = torch.autograd.grad(beta.sum(), (site.token_weight, site.write_bias))
        rows = [3, *range(5, 20)]
        assert torch.all(dw[rows].reshape(16, 16, 96).norm(dim=-1) > 0)
        assert torch.all(db[[0, *range(2, 17)]] > 0) and db[1] == 0
        with torch.no_grad():
            site.write_bias.fill_(1.)
        site.reset_parameters()
    assert not hasattr(UniformSite(1536, True), "write_bias")
