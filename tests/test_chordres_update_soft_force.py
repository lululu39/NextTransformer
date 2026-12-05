import pytest
import torch

from torch.nn import functional as F

from nexttransformer.methods.chordres_update_soft_force import ChordSite, token_reference_write
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model


def definition(h, v, f, c):
    def project(x, direction):
        den = direction.square().mean(-1, keepdim=True).clamp_min(1e-12)
        return (x * direction).mean(-1, keepdim=True) / den * direction
    def tangent(x, unit):
        return x - (x * unit).mean(-1, keepdim=True) * unit

    delta = f / torch.sqrt(f.square().mean(-1, keepdim=True) + .05**2)
    parallel = project(delta, v)
    mu, perp, par, beta, gp, gt = c.unsqueeze(-1).unbind(-2)
    position = h + par * parallel + perp * (delta - parallel)
    nxt = position / position.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    carried = tangent(v, nxt)
    chord = tangent(nxt - h, nxt)
    along = project(chord, carried)
    return nxt, beta * carried + gp * along + gt * (chord - along)


def test_model_backward_and_reference_write():
    cfg = debug_config("chordres_update_soft_force")
    model = build_model(cfg, seed=42)
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
    ids=torch.arange(cfg.sequence_len).reshape(1,-1)
    loss=model(ids,ids)
    loss.backward()
    assert torch.isfinite(loss) and model.transformer.h[0].attn.c_proj.weight.grad.norm()>0
    h,v,f=torch.randn(3,4,17,dtype=torch.double)
    c=torch.randn(4,6,dtype=torch.double)
    a,b=token_reference_write(h,v,f,c)
    x,y=definition(h,v,f,c)
    torch.testing.assert_close(a,x)
    torch.testing.assert_close(b,y)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="requires the Triton BF16 write")
def test_cuda_oracle():
    from nexttransformer.methods.chordres_update_soft_force.kernels import SoftUpdateWrite
    dev=torch.device('cuda',torch.cuda.current_device())
    gen=torch.Generator(device=dev).manual_seed(701+dev.index)
    def sample(shape):
        return torch.randn(shape,device=dev,generator=gen)
    width=1536
    h=sample((12,width))
    h=(h/h.square().mean(-1,keepdim=True).sqrt()).bfloat16().requires_grad_()
    v=sample(h.shape)
    v[0].zero_()
    v=v.bfloat16().requires_grad_()
    f=sample(h.shape)*torch.tensor([0.,1e-8,.001,.01,.05,.1,.25,1.,4.,.03,.045,.055],device=dev)[:,None]
    f=f.bfloat16().requires_grad_()
    c=sample((12,6))*.15+torch.tensor([0.,.17,.09,.6,.4,.72],device=dev)
    c.requires_grad_()
    args=(h,v,f,c)
    y=SoftUpdateWrite.apply(*args)
    exact=[x.detach().double().requires_grad_() for x in args]
    ref=definition(*exact)
    dy=tuple(sample(x.shape).bfloat16() for x in y)
    grad=torch.autograd.grad(y,args,dy)
    correct=torch.autograd.grad(ref,exact,tuple(x.double() for x in dy))
    for a,b in zip((*y,*grad),(*ref,*correct),strict=True):
        # Check each force magnitude independently, including the zero row.
        err=(a.double()-b).norm(dim=-1)/b.norm(dim=-1).clamp_min(1e-7)
        assert torch.isfinite(a).all() and err.max()<.012,(a.shape,err)
    # A unit-RMS h with exactly representable entries gives the analytic
    # force-to-position VJP at the neutral, zero-initialized site.
    h0=torch.ones((1,width),device=dev,dtype=torch.bfloat16)
    f0=torch.zeros_like(h0,requires_grad=True)
    c0=torch.tensor([[0.,.05,.05,.5,.5,.5]],device=dev)
    nxt,nv=SoftUpdateWrite.apply(h0,torch.zeros_like(h0),f0,c0)
    assert torch.equal(nxt,h0) and nv.count_nonzero()==0
    probe=sample(h0.shape).bfloat16()
    df,=torch.autograd.grad(nxt,f0,probe)
    want=(probe.float()-probe.float().mean(-1,keepdim=True)).bfloat16()
    torch.testing.assert_close(df,want,rtol=.004,atol=1e-5)


def expected_read(site, h, v, terminal):
    normalized = F.rms_norm(h.float(),(h.shape[-1],),eps=1e-6)
    proj = F.linear(normalized,site.token_weight)
    groups = [0,1,1] if terminal else [0,1,1,2,2,2]
    biases = [site.mu,site.steps]
    if not terminal:
        biases.extend((site.beta,site.velocity_gains))
    z = torch.cat(biases) + proj * site.mix_scales[groups]
    tail = torch.full_like(z,.5) if terminal else torch.cat((z[...,3:4].sigmoid(),z[...,4:]),-1)
    controls = torch.cat((z[...,:1],F.softplus(z[...,1:3]),tail),-1)
    offset=controls[...,:1]*v.float()
    read=(h.float()+offset)*(1+offset.square().mean(-1,keepdim=True)).rsqrt()
    return F.rms_norm(read.bfloat16(),(h.shape[-1],)), controls


@pytest.mark.skipif(not torch.cuda.is_available(),reason="requires the fused BF16 gates")
def test_cuda_read_oracle():
    tf32=torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32=False
    try:
        for width,terminal in ((1536,False),(96,True)):
            site=ChordSite(width,terminal).cuda()
            # Include a remainder in both the tile and reduction dimensions.
            h,v=[torch.randn(1,263,width,device="cuda").bfloat16().requires_grad_() for _ in range(2)]
            for starting in (True,False):
                if not starting:
                    with torch.no_grad():
                        site.token_weight.normal_(std=.4/width**.5)
                        scales=[0.,-.12] if terminal else [0.,-.12,.18]
                        site.mix_scales.copy_(torch.tensor(scales,device="cuda"))
                        site.mu.fill_(.2)
                args=[h,v,*site.parameters()]
                q,c=site(h,v)
                rq,rc=expected_read(site,h,v,terminal)
                torch.testing.assert_close(c,rc,atol=2e-6,rtol=1e-5)
                assert (q.float()-rq.float()).norm()/rq.float().norm()<.004
                for dq in (torch.zeros_like(q),torch.randn_like(q)):
                    dc=torch.randn_like(c)
                    got=torch.autograd.grad((q,c),args,(dq,dc),retain_graph=True)
                    want=torch.autograd.grad((rq,rc),args,(dq,dc),retain_graph=True)
                    for p,a,b in zip(args,got,want,strict=True):
                        err=(a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-8)
                        assert torch.isfinite(a).all() and err<.015,(a.shape,err)
                        if p is site.mix_scales:
                            if starting: assert a.count_nonzero()==0
                            else: assert torch.all(a!=0)
    finally:
        torch.backends.cuda.matmul.allow_tf32=tf32
