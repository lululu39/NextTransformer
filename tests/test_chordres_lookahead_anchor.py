from dataclasses import replace

import pytest
import torch

from nexttransformer.methods.chordres_lookahead_anchor import reference_write
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model
from nexttransformer.training.optimizer import build_optimizer


def definition(h, v, f, c, p):
    def parallel(x, axis):
        scale = (x * axis).sum(-1, keepdim=True) / axis.square().sum(-1, keepdim=True).clamp_min(1e-12 * axis.size(-1))
        return scale * axis
    def tangent(x, unit):
        return x - (x * unit).mean(-1, keepdim=True) * unit

    _, aperp, apar, beta, gpar, gperp = c.unsqueeze(-1).unbind(-2)
    delta = f / torch.sqrt(f.square().mean(-1, keepdim=True) + .05**2)
    aligned = parallel(delta, v)
    x = p + apar * aligned + aperp * (delta - aligned)
    nxt = x / x.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    u, d = tangent(v, nxt), tangent(nxt - h, nxt)
    along = parallel(d, u)
    return nxt, beta * u + gpar * along + gperp * (d - along)


def test_matched_parameters_and_zero_force():
    cfg = debug_config("chordres_lookahead_anchor")
    model = build_model(cfg, seed=42)
    parent = build_model(replace(cfg, method="chordres_update_soft_force"), seed=42)
    states, ref = model.state_dict(), parent.state_dict()
    assert states.keys() == ref.keys()
    assert all(torch.equal(p, ref[k]) for k, p in states.items())
    def groups(m):
        return [{k: v for k, v in g.items() if k != "params"} for g in build_optimizer(m).param_groups]
    assert groups(model) == groups(parent)
    h = torch.ones(1, 4, dtype=torch.float64)
    v = torch.tensor([[1., -1., 1., -1.]], dtype=h.dtype)
    mu = torch.tensor(.25, dtype=h.dtype, requires_grad=True)
    p = (h + mu*v) / (1 + mu.square()).sqrt()
    c = torch.tensor([[.25, .05, .05, 0., 1., 1.]], dtype=h.dtype)
    nxt, velocity = reference_write(h, v, torch.zeros_like(h), c, p)
    torch.testing.assert_close(nxt, p)
    actual = nxt - h
    torch.testing.assert_close(velocity, actual - (actual*nxt).mean(-1, keepdim=True)*nxt)
    dmu, = torch.autograd.grad((nxt*v).sum(), mu)
    assert dmu > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires the fused CUDA write")
def test_cuda_anchor_vjp():
    from nexttransformer.methods.chordres_lookahead_anchor.kernels import LookaheadAnchorWrite
    from nexttransformer.methods.chordres_update_soft_force.kernels import SoftUpdateWrite

    dev = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=dev).manual_seed(941 + dev.index)
    def sample(shape):
        return torch.randn(shape, device=dev, generator=gen)
    h = sample((12,1536))
    h = (h/h.square().mean(-1,keepdim=True).sqrt()).bfloat16().requires_grad_()
    v = sample(h.shape)
    v[0].zero_()
    v = v.bfloat16().requires_grad_()
    f = sample(h.shape)
    f[1].zero_()
    f[2:5] *= .01
    f = f.bfloat16().requires_grad_()
    c = (sample((12,6))*.15 + torch.tensor([0.,.17,.09,.6,.4,.72], device=dev)).requires_grad_()
    anchor = h.detach().float() + c[:,0:1].detach()*v.detach().float()
    anchor = (anchor/anchor.square().mean(-1,keepdim=True).sqrt()).bfloat16().requires_grad_()
    args = (h,v,f,c,anchor)
    upstream = tuple(sample(h.shape).bfloat16() for _ in range(2))
    actual = LookaheadAnchorWrite.apply(*args)
    grads = torch.autograd.grad(actual,args,upstream)
    oracle = tuple(x.detach().double().requires_grad_() for x in args)
    target = definition(*oracle)
    expected = torch.autograd.grad(target,oracle,tuple(x.double() for x in upstream))
    for x,y in zip((*actual,*grads),(*target,*expected),strict=True):
        error = (x.double()-y).norm(dim=-1)/y.norm(dim=-1).clamp_min(1e-7)
        assert torch.isfinite(x).all() and error.max()<.012,(x.shape,error.max())
    # Supplying h explicitly must recover the parent forward on the same BF16 inputs.
    old = SoftUpdateWrite.apply(h,v,f,c)
    anchored = LookaheadAnchorWrite.apply(h,v,f,c,h)
    assert all(torch.equal(a,b) for a,b in zip(old,anchored,strict=True))
