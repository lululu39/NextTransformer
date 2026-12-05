"""Checks specific to shared depth, the MoE optimizer and the tiled vocabulary head."""
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from moe.methods.chord.loss import linear_ce
from moe.model import build_model as build_moe
from moe.optim import group_of
from moe.plugins import config_for
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model


@pytest.mark.parametrize("method", ["chord_fixed_recursive", "chord_multihead_fixed_recursive"])
def test_recursive_state_crosses_the_shared_block_boundary(method):
    config = debug_config(method, width=64)
    model = build_model(config, seed=42)
    assert model.block_order == (0, 1, 1, 2)
    snapshots = []
    site = model.residual_maps[2]
    hook = site.register_forward_pre_hook(lambda _, state: snapshots.append(tuple(t.detach().clone() for t in state)))
    # Nonzero forces make resetting the carried velocity observable.
    with torch.no_grad():
        for layer in model.transformer.h:
            layer.attn.c_proj.weight.normal_(std=.02)
            layer.mlp.c_proj.weight.normal_(std=.02)
    ids = torch.arange(config.sequence_len)[None]
    try:
        model(ids, ids).backward()
    finally:
        hook.remove()
    assert len(snapshots) == 2
    assert all(v.count_nonzero() for _, v in snapshots)
    assert not torch.equal(snapshots[0][1], snapshots[1][1])
    blocks = [r for r in model.last_trace if r["kind"] == "block"]
    assert [r["physical"] for r in blocks] == list(model.block_order)
    assert [r["virtual"] for r in blocks] == list(range(4))
    assert torch.isfinite(site.token_weight.grad).all()


@pytest.mark.parametrize("method,groups", [("chord", 1), ("chord_multihead", 4)])
def test_moe_controls_match_mhc_optimizer_and_preserve_marin_initialization(method, groups):
    def build(name):
        torch.manual_seed(42)
        return build_moe(config_for(name, "d1024-240tpp", debug=True)).train()
    baseline, model = build("baseline"), build(method)
    original = dict(baseline.named_parameters())
    for name, p in model.named_parameters():
        if ".attn_site." in name or ".ffn_site." in name:
            if name.endswith(".weight"):
                assert group_of(name, p) == "muonh"
                assert p.ndim == (2 if groups == 1 else 3)
            else:
                assert group_of(name, p) == "adam"
        else:
            base_name = name.replace(".block.", ".")
            torch.testing.assert_close(p, original[base_name], rtol=0, atol=0)
            assert group_of(name, p) == group_of(base_name, original[base_name])
    b = model.blocks[0].attn_site.bias.view(groups, 6)
    expected = [.5] if groups == 1 else [.2, .4, .6, .8]
    torch.testing.assert_close(b[:, 3].sigmoid(), b.new_tensor(expected))
    assert model.config.option("init_std") == config_for("mhc", "d1024-240tpp").option("init_std")
    sites = [s for block in model.blocks for s in (block.attn_site, block.ffn_site)]
    weights = torch.cat([s.weight.detach().flatten() for s in sites])
    assert abs(weights.mean()) < .0005 and abs(weights.std() - .006) < .0005
    for s in sites:
        torch.testing.assert_close(s.scales, torch.full_like(s.scales, .01))
        assert s.weight.shape[-2:] == (s.count, model.config.width // groups)
    assert model.blocks[-1].ffn_site.count == 3
    ids = torch.arange(24).view(2, 12)
    ids[:, :3] = model.config.document_token % model.config.vocab_size
    with torch.no_grad():
        model.eval()
        torch.testing.assert_close(model.next_token_logits(ids), model(ids)[:, -1], rtol=0, atol=0)


@pytest.mark.parametrize("method", ["chord", "chord_multihead"])
def test_saved_moe_config_without_init_std_keeps_flat_adam_checkpoints(method):
    old = replace(config_for(method, "d1024-240tpp", debug=True), options=())
    model = build_moe(old)
    for block in model.blocks:
        for site in (block.attn_site, block.ffn_site):
            assert site.weight.ndim == 1 and site.weight.count_nonzero() == 0
            assert group_of("weight", site.weight) == "adam"
    build_moe(old).load_state_dict(model.state_dict(), strict=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 CUDA tiled linear CE")
def test_tiled_head_loss_and_gradients():
    dev = torch.device("cuda", torch.cuda.current_device())
    with torch.autocast("cuda", dtype=torch.bfloat16):
        head = torch.nn.Linear(64, 384, bias=False, device=dev, dtype=torch.bfloat16)
        x = torch.randn(2, 609, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
        labels = torch.randint(384, (2, 609), device=dev)
        labels[0, ::9] = -1
        for reduction in ("sum", "mean"):
            actual = linear_ce(head, x, labels, reduction)
            expected = F.cross_entropy(head(x).float().flatten(0, 1), labels.flatten(),
                                       ignore_index=-1, reduction=reduction)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
            for a, b in zip(torch.autograd.grad(actual * .5, (x, head.weight)),
                            torch.autograd.grad(expected * .5, (x, head.weight)), strict=True):
                assert (a.float() - b.float()).norm() / b.float().norm() < .006
        labels.fill_(-1)
        missing = linear_ce(head, x, labels, "mean")
        assert missing.isnan()
        assert all(g.count_nonzero() == 0 for g in torch.autograd.grad(missing, (x, head.weight)))
