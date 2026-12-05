"""Compare the tied recursion to the native residual algorithm expanded in virtual depth."""
from dataclasses import replace
from types import MethodType, SimpleNamespace

import pytest
import torch

from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import ReferenceLM, build_model


def expanded_hidden(model, idx, parent):
    # The native trunk sees separate list entries at each virtual index, which
    # reference the same physical parameters on each traversal of the core.
    cfg = model.config
    order = [*range(cfg.pre_layers),
             *(list(range(cfg.pre_layers, cfg.pre_layers + cfg.core_layers)) * cfg.loops),
             *range(cfg.pre_layers + cfg.core_layers, cfg.n_layer)]
    groups = {"attnres_groups": cfg.option("history_groups")} if parent == "attnres" else {}
    base = replace(cfg, method=parent, options=(), layers=len(order), window_pattern="L", **groups)
    native = SimpleNamespace(
        config=base, transformer=SimpleNamespace(h=[model.transformer.h[i] for i in order]),
        value_embeds={str(j): model.value_embeds[str(i)] for j, i in enumerate(order) if str(i) in model.value_embeds},
        cos=model.cos, sin=model.sin, _window=model._window, _embed_reference=model._embed_reference,
        _record=lambda *args, **kwargs: None,
    )
    native._attention_branch = MethodType(ReferenceLM._attention_branch, native)
    if parent == "attnres":
        native.depth_queries = torch.stack([model.depth_queries[2 * i + s] for i in order for s in (0, 1)]
                                            + [model.depth_queries[-1]])
    elif parent == "mhc":
        native.residual_maps = [model.residual_maps[2 * i + s] for i in order for s in (0, 1)]
    return ReferenceLM._residual_hidden(native, idx)


@pytest.mark.parametrize("parent", ["residual_standard", "attnres", "mhc"])
def test_tied_forward_and_gradients_match_native_expansion(parent):
    cfg = debug_config(parent + "_fixed_recursive", width=64)
    model = build_model(cfg, seed=42)
    shell = build_model(replace(model.config, method="fixed_recursive", options=()), seed=42)
    initialized = dict(model.named_parameters())
    for name, p in shell.named_parameters():
        torch.testing.assert_close(initialized[name], p, atol=0, rtol=0)
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        if parent == "attnres":
            model.depth_queries.normal_(std=.07)
        elif parent == "mhc":
            for site in model.residual_maps:
                site.projection.normal_(std=.03)
    if parent == "residual_standard":
        assert set(initialized) == set(dict(shell.named_parameters()))
        assert {n for n, p in model.named_parameters() if not p.requires_grad} == {
            "resid_lambdas", "x0_lambdas", "backout_lambda"
        }
    idx = torch.arange(cfg.sequence_len)[None]
    actual, _ = model._ordinary_hidden(idx)
    blocks = [event for event in model.last_trace if event["kind"] == "block"]
    assert [b["physical"] for b in blocks] == [0, 1, 1, 2]
    assert [b["virtual"] for b in blocks] == list(range(4))
    if parent == "attnres":
        assert model.group_starts == (0, 2)
        assert [e["sources"] for e in model.last_trace if e["kind"] == "depth_read"] == [1, 2, 2, 2, 2, 3, 3, 3, 3]
    expected = expanded_hidden(model, idx, parent)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    probe = torch.randn_like(expected)
    params = [p for name, p in model.named_parameters() if p.requires_grad and name != "lm_head.weight"]
    left = torch.autograd.grad(actual, params, probe)
    right = torch.autograd.grad(expected, params, probe)
    for a, b in zip(left, right, strict=True):
        torch.testing.assert_close(a, b)
