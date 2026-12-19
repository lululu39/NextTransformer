"""Numerical and initialization checks for token-dependent joint rotations."""
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.joint_rotation import transition
from nexttransformer.methods.joint_rotation.kernels import Step
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def oracle(h, v, u, weight, bias, terminal):
    x = h.double()
    theta = F.linear(F.rms_norm(x, (x.size(-1),), eps=2**-23), weight.double(), bias.double())
    c, s = theta.cos(), theta.sin()
    velocity = v.double() + u.double()
    hn = (c * x + s * velocity).to(h.dtype)
    if terminal:
        return (hn,)
    vn = (c * velocity - s * x).to(h.dtype)
    read = F.rms_norm(hn.double(), (hn.size(-1),), eps=2**-23).to(h.dtype)
    return hn, vn, read


@pytest.mark.parametrize("terminal", [False, True])
@pytest.mark.parametrize("initial", [False, True])
def test_step(terminal, initial):
    torch.manual_seed(42)
    h, v, u = [torch.randn(2, 1536, 79, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
               for _ in range(3)]
    w = torch.randn(1, 1536, device="cuda") * .012
    bias = torch.tensor([.01], device="cuda")
    if initial:
        w.zero_()
        v.zero_()
        u.zero_()
    else:
        h[:, :4].zero_()
        h[:, 4:8] *= .0001
        u[:, 8:12] = -v[:, 8:12]
    inputs = tuple(t.requires_grad_() for t in (h, v, u, w, bias))
    expected = oracle(*inputs, terminal)
    seed = tuple(torch.randn_like(t) for t in expected)
    exact = torch.autograd.grad(expected, inputs, seed)
    for fn in (transition, Step.apply):
        out = fn(*inputs, terminal)
        if terminal:
            assert out[1:] == (None, None)
            out = out[:1]
        grads = torch.autograd.grad(out, inputs, seed)
        for a, b in zip(out + grads, expected + exact, strict=True):
            assert torch.isfinite(a).all()
            assert (a.float() - b.float()).norm() < .012 * b.float().norm() + 1.e-5
        assert torch.equal(grads[1], grads[2])
        assert grads[2].float().norm() > 0
        if not terminal:
            before = h.float().square() + (u.float() + v.float()).square()
            after = out[0].float().square() + out[1].float().square()
            torch.testing.assert_close(after, before, rtol=.009, atol=1.e-6)


def test_token_angles():
    config = replace(debug_config("joint_rotation", width=128, sequence_len=64), layers=3)
    model = build_model(config, "cuda", seed=42)
    ids = torch.randint(0, config.vocab_size, (2, 64), device="cuda")
    with torch.no_grad():
        for site in model.residual_maps:
            assert site.weight.count_nonzero() == 0
            assert (site.scale == .01).all() and (site.bias == .01).all()
            site.weight.normal_(std=.1)
        for layer in model.transformer.h:
            for branch in (layer.attn, layer.mlp):
                branch.c_proj.weight.normal_(std=.03)
    got, cached = model._ordinary_hidden(ids)
    assert cached is None
    h = model._embed_reference(ids)
    v = torch.zeros_like(h)
    for i, layer in enumerate(model.transformer.h):
        for j in (2*i, 2*i+1):
            site = model.residual_maps[j]
            u = model._attention_branch(h, ids, i) if j % 2 == 0 else layer.mlp(F.rms_norm(h, (128,)))
            theta = site.bias + site.scale * F.linear(F.rms_norm(h.float(), (128,)), site.weight)
            c, s = theta.cos(), theta.sin()
            w = v.float() + u.float()
            h, v = (c * h + s * w).to(h.dtype), (c * w - s * h).to(v.dtype)
    params = (*model.residual_maps[0].parameters(), model.transformer.h[0].attn.c_proj.weight,
              model.transformer.h[-1].mlp.c_proj.weight)
    seed = torch.randn_like(h)
    grads = torch.autograd.grad(got, params, seed)
    exact = torch.autograd.grad(h, params, seed)
    assert (got.float() - h.float()).norm() < .01 * h.float().norm()
    for a, b in zip(grads, exact, strict=True):
        assert (a - b).norm() < .03 * b.norm()
