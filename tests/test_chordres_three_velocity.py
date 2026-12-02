import pytest
import torch

from nexttransformer.methods.chordres_three_velocity import (
    GATE_EPS, ThreeVelocitySite, coefficients, reference_write,
)
from nexttransformer.methods.chordres_update_soft_force import token_reference_write


def test_coincident_axes_recover_parent():
    torch.manual_seed(431)
    h, v, f = torch.randn(3, 8, 24, dtype=torch.double).unbind()
    h = h / h.square().mean(-1, keepdim=True).sqrt()
    c = torch.randn(8, 6, dtype=h.dtype)
    weights = torch.randn(8, 3, dtype=h.dtype).softmax(-1)
    packed = torch.cat((c[:, :3], weights, *(c[:, k:k+1].expand(-1, 3) for k in (3,4,5))), -1)
    n, bank = reference_write(h, v.unsqueeze(-2).expand(-1,3,-1), f, packed)
    old_n, old_v = token_reference_write(h, v, f, c)
    torch.testing.assert_close(n, old_n)
    torch.testing.assert_close(bank, old_v.unsqueeze(-2).expand_as(bank))
    site = ThreeVelocitySite(24, False)
    init = coefficients(torch.zeros(8,15),site.bias,site.mix_scales)
    torch.testing.assert_close(init[:,6:9], torch.tensor([.2,.5,.9]).expand(8,-1))
    torch.testing.assert_close(init[:,9:], torch.full((8,6),.5))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA BF16")
def test_cuda_three_velocity_vjp():
    from nexttransformer.methods.chordres_three_velocity.kernels import GateProjection, Read, Write, fused_coefficients
    dev = torch.device('cuda',torch.cuda.current_device())
    generator = torch.Generator(device=dev).manual_seed(617 + dev.index)
    def draw(shape):
        return torch.randn(shape,device=dev,generator=generator)
    h = draw((19,1536))
    h = (h * h.square().mean(-1,keepdim=True).rsqrt()).bfloat16()
    v = draw((19,3,1536)).bfloat16()
    v[0].zero_()
    v[1,1] = v[1,0]
    f = draw(h.shape).bfloat16()
    f[0].zero_()
    f[1:4] *= .001
    def compare(actual, expected, tolerance):
        diff = (actual.double()-expected.double()).norm()
        scale = expected.double().norm().clamp_min(1e-8)
        assert diff/scale < tolerance, (actual.shape, (diff/scale).item())

    for k in (15,6):
        weight = draw((k,1536))*.016
        bias, scales = draw((k-3,))*.3, draw((3 if k==15 else 2,))*.35
        args = tuple(x.detach().requires_grad_() for x in (h,v,f,weight,bias,scales))
        x,bank,force,w,b,s = args
        z = GateProjection.apply(x,w)
        c = fused_coefficients(z,b,s)
        q = Read.apply(x,bank,c)
        n,nv = Write.apply(x,bank,force,c)
        outputs = (q,n) if nv is None else (q,n,nv)
        upstream = tuple(draw(t.shape).bfloat16() for t in outputs)
        grads = torch.autograd.grad(outputs,args,upstream)

        ref = tuple(x.detach().double().requires_grad_() for x in args)
        x,bank,force,w,b,s = ref
        z0 = (x @ w.T) * (x.square().mean(-1,keepdim=True)+GATE_EPS).rsqrt()
        c0 = coefficients(z0,b,s)
        off = c0[:,:1]*(bank*c0[:,3:6,None]).sum(-2)
        preview = ((x+off)*(1+off.square().mean(-1,keepdim=True)).rsqrt()).bfloat16().double()
        q0 = preview*(preview.square().mean(-1,keepdim=True)+torch.finfo(torch.float32).eps).rsqrt()
        n0,nv0 = reference_write(x,bank,force,c0)
        target = (q0,n0) if nv0 is None else (q0,n0,nv0)
        grads0 = torch.autograd.grad(target,ref,tuple(g.double() for g in upstream))
        for a,y in zip((*outputs,*grads),(*target,*grads0),strict=True):
            compare(a,y,.018)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA inference kernel")
@torch.no_grad()
def test_variable_length_inference_coefficients():
    from nexttransformer.methods.chordres_three_velocity.kernels import fused_coefficients
    from nexttransformer.methods.chordres_three_velocity import coefficients

    device = torch.device("cuda", torch.cuda.current_device())
    rng = torch.Generator(device=device).manual_seed(7500)
    # Both layouts, singletons, block boundaries and more shapes than Dynamo's
    # default graph limit, including lengths observed in the failing CORE task.
    for k in (6, 15):
        bias = torch.randn(k-3, device=device, generator=rng)
        scales = torch.randn(2 if k == 6 else 3, device=device, generator=rng)
        for i, length in enumerate((1, 2, 41, 63, 64, 65, 88, 91, 93, 109, 112, 116, 127, 128, 2048)):
            z = torch.randn(1+i%4, length, k, device=device, generator=rng)
            expected = coefficients(z, bias, scales)
            actual = fused_coefficients(z, bias, scales)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
