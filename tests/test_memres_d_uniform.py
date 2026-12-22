"""Check the 16 initial G16 probabilities in the actual control layout."""
import pytest
import torch

from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_uniform_memres_d():
    cfg = debug_config("memres_d_uniform_02_08", width=128, sequence_len=64)
    model = build_model(cfg, "cuda", seed=42)
    ids = torch.arange(64, device="cuda").repeat(2, 1)
    rates = .2 + .04 * torch.arange(16, device="cuda")
    with torch.no_grad():
        model.smear_lambda.fill_(.7)
        h = model._embed_reference(ids)
        actual, terminal_memory = model._ordinary_hidden(ids)
        assert terminal_memory is None and torch.equal(actual, h)
    for site in model.residual_maps[:-1]:
        assert site.write_bias.requires_grad and not site.token_weight.count_nonzero()
        _, c = site(h, torch.zeros_like(h))
        beta = torch.cat((c[..., 3:4], c[..., 5:].sigmoid()), -1)
        torch.testing.assert_close(beta, rates.expand_as(beta))
        assert not c[..., 4].count_nonzero()
        grad, = torch.autograd.grad(beta.sum(), site.write_bias)
        assert grad[1] == 0 and torch.all(grad[[0, *range(2, 17)]] > 0)
    assert not hasattr(model.residual_maps[-1], "write_bias")
