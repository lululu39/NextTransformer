from dataclasses import replace

import pytest
import torch

from nexttransformer.methods.chordres_velocity_drift import reference_write
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model
from nexttransformer.training.optimizer import build_optimizer


def definition(h, v, force, c, rho):
    def parallel(x, axis):
        scale = (x * axis).sum(-1, keepdim=True) / axis.square().sum(-1, keepdim=True).clamp_min(axis.shape[-1] * 1e-12)
        return scale * axis

    def tangent(x, at):
        return x - (x * at).mean(-1, keepdim=True) * at

    _, ap, aa, beta, gp, gt = c.unsqueeze(-1).unbind(-2)
    delta = force / torch.sqrt(force.square().mean(-1, keepdim=True) + 0.05**2)
    along = parallel(delta, v)
    raw = h + aa * along + ap * (delta - along) + rho * v
    nxt = raw / raw.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    u, d = tangent(v, nxt), tangent(nxt - h, nxt)
    part = parallel(d, u)
    return nxt, beta * u + gp * part + gt * (d - part)


def test_init_optimizer_and_drift_without_force():
    cfg = debug_config("chordres_velocity_drift")
    model = build_model(cfg, seed=42)
    parent = build_model(replace(cfg, method="chordres_update_soft_force"), seed=42)
    params, shared = dict(model.named_parameters()), dict(parent.named_parameters())
    drift = {f"residual_maps.{i}.drift_write.rho" for i in range(2 * cfg.n_layer)}
    assert params.keys() == shared.keys() | drift
    assert all(torch.equal(params[k], p) for k, p in shared.items())
    assert all(params[k].numel() == 1 and params[k].item() == 0 for k in drift)
    def groups(m):
        return {k: {a: b for a,b in g.items() if a not in ("params", "parameter_names")}
                for g in build_optimizer(m).param_groups for k in g["parameter_names"]}
    g, old = groups(model), groups(parent)
    assert all(g[k] == value for k, value in old.items())
    assert all(g[k] == g["residual_maps.0.mu"] for k in drift)
    h = torch.tensor([[1., 1., 1., 1.]], dtype=torch.float64)
    v = torch.tensor([[1., -1., 1., -1.]], dtype=h.dtype)
    c = torch.tensor([[0., .05, .05, .5, .5, .5]], dtype=h.dtype)
    actual = reference_write(h, v, torch.zeros_like(h), c, torch.tensor([.3], dtype=h.dtype))
    expected = definition(h, v, torch.zeros_like(h), c, torch.tensor([.3], dtype=h.dtype))
    for a,b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b)
    assert not torch.equal(actual[0], h)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires the fused CUDA implementation")
def test_cuda_drift_vjp():
    from nexttransformer.methods.chordres_update_soft_force.kernels import SoftUpdateWrite
    from nexttransformer.methods.chordres_velocity_drift.kernels import VelocityDriftWrite

    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(819 + device.index)
    def sample(shape):
        return torch.randn(shape, device=device, generator=gen)
    h = sample((12, 1536))
    h = (h / h.square().mean(-1, keepdim=True).sqrt()).bfloat16().requires_grad_()
    v = sample(h.shape)
    v[0].zero_()
    v = v.bfloat16().requires_grad_()
    f = sample(h.shape)
    f[1].zero_()
    f[2:5] *= .01
    f = f.bfloat16().requires_grad_()
    c = (sample((12, 6)) * .15 + torch.tensor([0., .17, .09, .6, .4, .72], device=device)).requires_grad_()
    args = (h, v, f, c)
    upstream = tuple(sample(h.shape).bfloat16() for _ in range(2))
    for rho_value in (0., -.27, .19):
        rho = torch.tensor([rho_value], device=device, requires_grad=True)
        inputs = (*args, rho)
        y = VelocityDriftWrite.apply(*inputs)
        grads = torch.autograd.grad(y, inputs, upstream)
        oracle = tuple(a.detach().double().requires_grad_() for a in inputs)
        truth = definition(*oracle)
        exact = torch.autograd.grad(truth, oracle, tuple(x.double() for x in upstream))
        for a, b in zip((*y, *grads), (*truth, *exact), strict=True):
            error = (a.double()-b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-7)
            assert torch.isfinite(a).all() and error.max() < .012, (a.shape, error.max())
        if rho_value == 0.:
            parent = SoftUpdateWrite.apply(*args)
            parent_grads = torch.autograd.grad(parent, args, upstream)
            for a, b in zip((*y, *grads[:-1]), (*parent, *parent_grads), strict=True):
                torch.testing.assert_close(a, b, rtol=1e-5, atol=3e-6)
