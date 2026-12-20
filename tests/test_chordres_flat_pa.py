"""Independent projection, Flat compatibility and recurrence checks on CUDA."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat.kernels import Write
from nexttransformer.methods.chordres_flat_pa import pa_write, project_memory
from nexttransformer.methods.chordres_flat_pa.kernels import PAWrite
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_projection():
    m = torch.tensor([[0, 0], [.25, 3], [-2, -3], [1, 2], [2, 1], [0, 2], [0, 0]],
                     device="cuda", dtype=torch.float64, requires_grad=True)
    step = m.new_tensor([[1, 0]] * 5 + [[0, 0]] * 2, requires_grad=True)
    result = project_memory(m, step)
    target = m.new_tensor([[1, 0], [1, 3], [1, -3], [1, 2], [2, 1], [0, 2], [0, 0]])
    assert torch.equal(result, target)
    assert torch.equal(project_memory(result, step), result)
    dm, du = torch.autograd.grad(result.sum(), (m, step))
    # Inactive, equality and zero-step rows. From rest the first write is U.
    assert torch.equal(dm[3:], torch.ones_like(dm[3:]))
    assert du[3:6].count_nonzero() == 0 and torch.equal(du[6], torch.ones_like(du[6]))


def oracle(h, m, force, controls):
    # Derive the shortest correction by measuring signed distance to the plane.
    f = F.rms_norm(force, (force.size(-1),), eps=.05**2)
    parallel = m * ((m * f).sum(-1, True) / m.square().sum(-1, True).clamp_min(1.e-12 * m.size(-1)))
    step = controls[..., 1:2] * (f - parallel) + controls[..., 2:3] * parallel
    length = step.norm(dim=-1, keepdim=True)
    direction = step / torch.where(length > 0, length, 1.)
    distance = (length - (m * direction).sum(-1, True)).relu()
    at_rest = (length == 0) & (m.square().sum(-1, True) == 0)
    correction = torch.where(at_rest, step, distance * direction)
    return h + step, m + correction


@pytest.mark.parametrize("width", [128, 1536])
def test_forward_backward(width):
    torch.manual_seed(17)
    h, m, z = [torch.randn(2, width, 71, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
               for _ in range(3)]
    m[:, :8].zero_()
    z[:, 4:12].zero_()
    m[:, 12:20] = z[:, 12:20] * 3
    m[:, 20:28] = -z[:, 20:28] * 3
    z[:, 28:32] *= 1.e-5
    c = torch.rand(2, 71, 3, device="cuda") + .1
    inputs = tuple(x.requires_grad_() for x in (h, m, z, c))
    ref = tuple(x.detach().double().requires_grad_() for x in inputs)
    expected = oracle(*ref)
    seeds = (torch.randn_like(h), torch.randn_like(m))
    grads = torch.autograd.grad(expected, ref, tuple(v.double() for v in seeds))
    for fn in (pa_write, PAWrite.apply):
        out = fn(*inputs)
        actual = torch.autograd.grad(out, inputs, seeds)
        for x, y in zip(out + actual, expected + grads, strict=True):
            assert torch.isfinite(x).all()
            assert (x.double() - y).norm() < .01 * y.norm() + 1.e-6
        assert torch.equal(out[1][:, 4:20], m[:, 4:20])
    baseline, _ = Write.apply(h, m, z, c)
    assert torch.equal(baseline, out[0])


def test_model_recurrence():
    config = debug_config("chordres_flat_pa", width=128, sequence_len=64)
    model = build_model(config, "cuda", seed=42)
    ids = torch.randint(config.vocab_size, (2, 64), device="cuda")
    with torch.no_grad():
        for layer in model.transformer.h:
            layer.attn.c_proj.weight.normal_(std=.03)
            layer.mlp.c_proj.weight.normal_(std=.03)
        for site in model.residual_maps:
            assert site.token_weight.shape == (3, config.width)
            site.mu.fill_(.5)
            site.steps[0].add_(.6)
            site.token_weight.normal_(std=.05)
    actual, _ = model._ordinary_hidden(ids)
    h = F.rms_norm(model._embed_reference(ids).float(), (128,), eps=0.).bfloat16()
    m = torch.zeros_like(h)
    for i, layer in enumerate(model.transformer.h):
        for j in (2*i, 2*i+1):
            site = model.residual_maps[j]
            z = F.linear(F.rms_norm(h.float(), (128,), eps=1.e-6), site.token_weight)
            mu = site.mu + site.mix_scales[0] * z[..., :1]
            alpha = F.softplus(site.steps + site.mix_scales[1] * z[..., 1:])
            q = F.rms_norm(h.float() + mu * m.float(), (128,), eps=0.).bfloat16()
            f = model._attention_branch(q, ids, i) if j % 2 == 0 else layer.mlp(F.rms_norm(q, (128,)))
            p, v = oracle(h.float(), m.float(), f.float(), torch.cat((mu, alpha), -1))
            h, m = p.bfloat16(), v.bfloat16()
    assert (actual.float() - h.float()).norm() < .01 * h.float().norm()
    seed = torch.randn_like(actual)
    params = (model.transformer.h[0].attn.c_proj.weight, model.residual_maps[1].token_weight)
    for a, b in zip(torch.autograd.grad(actual, params, seed), torch.autograd.grad(h, params, seed), strict=True):
        assert (a - b).norm() < .03 * b.norm()
