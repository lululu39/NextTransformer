"""Check the rank-two update independently of the fused implementation."""
from dataclasses import replace

import pytest
import torch

from nexttransformer.methods.rotational_memory import rotate, transition
from nexttransformer.methods.rotational_memory.kernels import Step
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def matrix_rotation(h, m, u, eta):
    outer = u.unsqueeze(-1) * h.unsqueeze(-2)
    generator = (outer - outer.transpose(-1, -2)) * (eta / h.size(-1))
    return (torch.matrix_exp(generator) @ m.unsqueeze(-1)).squeeze(-1)


@pytest.mark.parametrize("strength", [0., 1.e-4, -.7, 2.])
def test_exponential(strength):
    torch.manual_seed(42)
    h, m, u = torch.randn(3, 8, 16, dtype=torch.float64, device="cuda").unbind()
    u[0].zero_()
    h[1].zero_()
    u[2] = 2 * h[2]
    u[3] = -h[3] + 1.e-8 * u[3]
    eta = h.new_tensor(strength)
    inputs = tuple(v.requires_grad_() for v in (h, m, u, eta))
    got, want = rotate(*inputs), matrix_rotation(*inputs)
    seed = torch.randn_like(m)
    grads = torch.autograd.grad(got, inputs, seed)
    exact = torch.autograd.grad(want, inputs, seed)
    for a, b in zip((got, *grads), (want, *exact), strict=True):
        torch.testing.assert_close(a, b, rtol=1.e-9, atol=1.e-10)
    torch.testing.assert_close(got.norm(dim=-1), m.norm(dim=-1), rtol=1.e-11, atol=1.e-11)


def test_order():
    h, a, b = torch.eye(3, device="cuda", dtype=torch.float64)
    eta = h.new_tensor(3.)
    def path(first, second):
        m = rotate(h, a, first, eta)
        return h + first + second, rotate(h + first, m, second, eta)

    end1, m1 = path(a, b)
    end2, m2 = path(b, a)
    assert torch.equal(end1, end2) and (m1 - m2).norm() > .1


@pytest.mark.parametrize("strength,gain", [(0., .5), (1., 0.), (-.9, .28)])
def test_step(strength, gain):
    torch.manual_seed(123)
    h, m, u = [torch.randn(2, 1536, 73, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
               for _ in range(3)]
    u[:, :5].zero_()
    h[:, 5:10].zero_()
    u[:, 10:15] = -2 * h[:, 10:15]
    u[:, 15:20] *= .01
    m[:, 20:30] += h[:, 20:30]
    scalars = [torch.tensor(v, device=h.device) for v in (strength, gain)]
    inputs = tuple(x.requires_grad_() for x in (h, m, u, *scalars))
    got = Step.apply(*inputs)
    ref = transition(*inputs)
    seed = tuple(torch.randn_like(x) for x in (h, m, u))
    grads = torch.autograd.grad(got, inputs, seed)
    exact = torch.autograd.grad(ref, inputs, seed)
    for a, b in zip(got + grads, ref + exact, strict=True):
        assert torch.isfinite(a).all()
        assert (a.float() - b.float()).norm() <= .01 * b.float().norm() + 1.e-5
    assert torch.equal(got[0], h + u)
    assert torch.equal(got[1][:, :15], m[:, :15])


def test_feedback():
    config = replace(debug_config("rotational_memory", width=128, sequence_len=64), layers=3)
    model = build_model(config, "cuda", seed=42)
    with torch.no_grad():
        model.read_gain.fill_(.25)
        for layer in model.transformer.h:
            for branch in (layer.attn, layer.mlp):
                branch.c_proj.weight.normal_(std=.03)
    ids = torch.randint(0, config.vocab_size, (2, 64), device="cuda")
    actual, cached = model._ordinary_hidden(ids)
    assert cached is None
    h = model._embed_reference(ids)
    m = model.initial_memory.to(h.dtype).expand_as(h)
    for i, layer in enumerate(model.transformer.h):
        for j in (2*i, 2*i+1):
            q = (h.float() + model.read_gain[j] * m.float()).to(h.dtype)
            u = model._attention_branch(q, ids, i) if j % 2 == 0 else layer.mlp(torch.nn.functional.rms_norm(q, (128,)))
            if j < len(model.turn):
                m = rotate(h, m, u, model.turn[j]).to(h.dtype)
            h = h + u
    params = (model.initial_memory, model.turn, model.read_gain, model.transformer.h[0].attn.c_proj.weight)
    seed = torch.randn_like(h)
    grads = torch.autograd.grad(actual, params, seed)
    exact = torch.autograd.grad(h, params, seed)
    assert (actual.float() - h.float()).norm() < .01 * h.float().norm()
    for a, b in zip(grads, exact, strict=True):
        assert (a - b).norm() < .03 * b.norm()
    assert torch.all(grads[1] != 0)
