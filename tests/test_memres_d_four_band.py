"""Verify the G16 initialization through the actual read, write and backward."""
import pytest
import torch

from nexttransformer.methods.memres_d_beta75.kernels import Write
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_four_band_retention():
    model = build_model(debug_config("memres_d_four_band", width=128), "cuda", seed=42)
    h = torch.randn(2, 17, 128, device="cuda", dtype=torch.bfloat16)
    m = torch.ones_like(h)
    rates = torch.tensor([.2, .4, .6, .8], device=h.device).repeat_interleave(4)
    for site in model.residual_maps[:-1]:
        _, controls = site(h, m)
        beta = torch.cat((controls[..., 3:4], controls[..., 5:].sigmoid()), -1)
        torch.testing.assert_close(beta, rates.expand_as(beta))
        assert not controls[..., 4].count_nonzero()
        # A zero force isolates retention on the old memory.
        _, kept = Write.apply(h, m, torch.zeros_like(h), controls)
        torch.testing.assert_close(kept, rates.repeat_interleave(8).to(m.dtype).expand_as(m))
        # One group can learn independently of the other three in its band.
        dw, db = torch.autograd.grad(beta[..., 1].sum(), (site.token_weight, site.write_bias))
        assert torch.count_nonzero(db) == 1 and db[2] > 0
        assert torch.all(dw[5].reshape(16, 8).norm(dim=-1) > 0)
    assert not hasattr(model.residual_maps[-1], "write_bias")
