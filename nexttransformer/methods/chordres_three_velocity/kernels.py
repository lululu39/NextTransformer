"""Fused BF16 three-stream Chord geometry with FP32 channel reductions and VJPs."""
import torch
import triton
import triton.language as tl

from nexttransformer.methods.chordres_honly_free.kernels import _gate_partials
from . import coefficients, FORCE_TAU, GATE_EPS


from .inference import inference_coefficients

_training_coefficients = torch.compile(coefficients, fullgraph=True, dynamic=False)


def fused_coefficients(z, bias, scales):
    if torch.is_grad_enabled():
        return _training_coefficients(z, bias, scales)
    return inference_coefficients(z, bias, scales)


@triton.jit
def _gate(H, W, Z, DZ, DH, PART, D: tl.constexpr, K: tl.constexpr, B: tl.constexpr,
          BACKWARD: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, B)
    ix = row * D + lane
    h = tl.load(H + ix, lane < D, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(h*h, 0)/D + EPS)
    scaled = h * inv
    gh = tl.full((B,), 0, tl.float32)
    for k in tl.static_range(K):
        w = tl.load(W + k*D + lane, lane < D, 0)
        if BACKWARD:
            g = tl.load(DZ + row*K+k)
            gh += g*w
            tl.store(PART + row*(K+1)+k, g)
        else:
            tl.store(Z + row*K+k, tl.sum(h*w, 0)*inv)
    if BACKWARD:
        tl.store(DH + ix, inv*(gh - scaled*tl.sum(scaled*gh, 0)/D), lane < D)
        tl.store(PART + row*(K+1)+K, inv)


class GateProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, weight):
        k, d = weight.shape
        rows = h.numel() // d
        output = weight.new_empty((*h.shape[:-1], k))
        _gate[(rows,)](h, weight, output, None, None, None, d, k, triton.next_power_of_2(d), False, GATE_EPS)
        ctx.save_for_backward(h, weight)
        return output

    @staticmethod
    def backward(ctx, dz):
        h, weight = ctx.saved_tensors
        k, d = weight.shape
        rows = h.numel() // d
        dh = torch.empty_like(h)
        tmp = weight.new_empty((rows, k+1))
        _gate[(rows,)](h, weight, None, dz.contiguous(), dh, tmp, d, k, triton.next_power_of_2(d), True, GATE_EPS)
        splits = triton.cdiv(rows, 256)
        pw = weight.new_empty((splits, k, d))
        pb = weight.new_empty((splits, k))
        _gate_partials[(triton.cdiv(d,64), splits)](h, tmp, pw, pb, rows, d, k, 256, 32, 64)
        return dh, pw.sum(0)


@triton.jit
def _read(H, V, C, Q, GQ, DH, DV, DC, D: tl.constexpr, K: tl.constexpr, B: tl.constexpr, BACKWARD: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, B)
    mask = lane < D
    ix = row*D+lane
    h = tl.load(H+ix, mask, 0).to(tl.float32)
    c = C + row*K
    mu = tl.load(c)
    mix = tl.full((B,), 0, tl.float32)
    for s in tl.static_range(3):
        v = tl.load(V+(row*3+s)*D+lane, mask, 0).to(tl.float32)
        mix += tl.load(c+3+s)*v
    off = mu*mix
    inv = tl.rsqrt(1.0+tl.sum(off*off, 0)/D)
    preview = ((h+off)*inv).to(tl.bfloat16).to(tl.float32)
    scale = 1.0/tl.sqrt(tl.sum(preview*preview, 0)/D+1.1920928955078125e-7)
    q = preview*scale
    if BACKWARD:
        dy = tl.load(GQ+ix, mask, 0).to(tl.float32)
        dp = ((dy-q*tl.sum(dy*q, 0)/D)*scale).to(tl.bfloat16).to(tl.float32)
        direct = dp*inv
        goff = direct-off*(tl.sum(dp*(h+off), 0)/D*inv*inv*inv)
        tl.store(DH+ix, direct, mask)
        tl.store(DC+row*K, tl.sum(goff*mix, 0))
        for s in tl.static_range(3):
            v = tl.load(V+(row*3+s)*D+lane, mask, 0).to(tl.float32)
            tl.store(DV+(row*3+s)*D+lane, goff*mu*tl.load(c+3+s), mask)
            tl.store(DC+row*K+3+s, tl.sum(goff*v, 0)*mu)
    else:
        tl.store(Q+ix, q, mask)


class Read(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, v, c):
        d, k = h.size(-1), c.size(-1)
        q = torch.empty_like(h)
        _read[(h.numel()//d,)](h,v,c,q,None,None,None,None,d,k,triton.next_power_of_2(d),False)
        ctx.save_for_backward(h,v,c)
        return q

    @staticmethod
    def backward(ctx, grad):
        h,v,c = ctx.saved_tensors
        d,k = h.size(-1),c.size(-1)
        dh,dv,dc = torch.empty_like(h),torch.empty_like(v),torch.zeros_like(c)
        _read[(h.numel()//d,)](h,v,c,None,grad.contiguous(),dh,dv,dc,d,k,triton.next_power_of_2(d),True)
        return dh,dv,dc


@triton.jit
def _projection(x, v, D: tl.constexpr):
    power = tl.sum(v*v, 0)/D
    den = tl.maximum(power, 1e-12)
    along = (tl.sum(x*v, 0)/D)/den
    return along, den, power


@triton.jit
def _projection_grad(x, v, g, along, den, power, D: tl.constexpr):
    coeff = (tl.sum(g*v, 0)/D)/den
    return coeff*v, along*g + coeff*(x-tl.where(power >= 1e-12, 2.0*along*v, 0.0))


@triton.jit
def _write(H,V,F,C,N,NV,GN,GV,DH,DV,DF,DC,D:tl.constexpr,K:tl.constexpr,
           B:tl.constexpr,BACKWARD:tl.constexpr,TAU2:tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0,B)
    mask = lane < D
    ix = row*D+lane
    c = C+row*K
    ap, al = tl.load(c+1), tl.load(c+2)
    h = tl.load(H+ix,mask,0).to(tl.float32)
    f = tl.load(F+ix,mask,0).to(tl.float32)
    fi = tl.rsqrt(tl.sum(f*f,0)/D+TAU2)
    delta = f*fi
    projection = tl.full((B,),0,tl.float32)
    for s in tl.static_range(3):
        v = tl.load(V+(row*3+s)*D+lane,mask,0).to(tl.float32)
        along, _, _ = _projection(delta,v,D)
        projection += tl.load(c+3+s)*along*v
    mixed = h+ap*delta+(al-ap)*projection
    power = tl.sum(mixed*mixed,0)/D
    inv = tl.rsqrt(tl.maximum(power,1e-12))
    n = mixed*inv
    chord = n-h
    radial = tl.sum(chord*n,0)/D
    disp = chord-radial*n
    if BACKWARD:
        gn = tl.load(GN+ix,mask,0).to(tl.float32)
        gd = tl.full((B,),0,tl.float32)
        direct_v = ()
    else:
        tl.store(N+ix,n,mask)
    if K == 15:
        for s in tl.static_range(3):
            offset = (row*3+s)*D+lane
            v = tl.load(V+offset,mask,0).to(tl.float32)
            vr = tl.sum(v*n,0)/D
            u = v-vr*n
            along, den, u2 = _projection(disp,u,D)
            beta, gp, gt = tl.load(c+6+s), tl.load(c+9+s), tl.load(c+12+s)
            if BACKWARD:
                gy = tl.load(GV+offset,mask,0).to(tl.float32)
                ddisp, du = _projection_grad(disp,u,(gp-gt)*gy,along,den,u2,D)
                gd += gt*gy + ddisp
                gu = beta*gy + du
                ur = tl.sum(gu*n,0)/D
                direct_v += (gu-ur*n,)
                gn -= vr*gu+ur*v
                dc = DC+row*K
                tl.store(dc+6+s,tl.sum(gy*u,0))
                tl.store(dc+9+s,tl.sum(gy*(along*u),0))
                tl.store(dc+12+s,tl.sum(gy*(disp-along*u),0))
            else:
                tl.store(NV+offset,beta*u+gt*disp+(gp-gt)*along*u,mask)
    if BACKWARD:
        dr = tl.sum(gd*n,0)/D
        gchord = gd-dr*n
        gn += gchord-radial*gd-dr*chord
        gm = inv*(gn-tl.where(power >= 1e-12,n*tl.sum(gn*n,0)/D,0.0))
        gf = ap*gm
        dc = DC+row*K
        tl.store(dc,0.0)
        tl.store(dc+1,tl.sum(gm*(delta-projection),0))
        tl.store(dc+2,tl.sum(gm*projection,0))
        for s in tl.static_range(3):
            offset = (row*3+s)*D+lane
            v = tl.load(V+offset,mask,0).to(tl.float32)
            along,den,v2 = _projection(delta,v,D)
            gproj = (al-ap)*gm
            gdelta, gv = _projection_grad(delta,v,tl.load(c+3+s)*gproj,along,den,v2,D)
            if K == 15:
                gv += direct_v[s]
            gf += gdelta
            tl.store(DV+offset,gv,mask)
            tl.store(dc+3+s,tl.sum(gproj*(along*v),0))
        tl.store(DF+ix,fi*(gf-delta*tl.sum(gf*delta,0)/D),mask)
        tl.store(DH+ix,gm-gchord,mask)


class Write(torch.autograd.Function):
    @staticmethod
    def forward(ctx,h,v,force,c):
        d,k = h.size(-1),c.size(-1)
        n = torch.empty_like(h)
        nv = torch.empty_like(v) if k == 15 else None
        _write[(h.numel()//d,)](h,v,force,c,n,nv,None,None,None,None,None,None,
                               d,k,triton.next_power_of_2(d),False,FORCE_TAU**2)
        ctx.save_for_backward(h,v,force,c)
        return n,nv

    @staticmethod
    def backward(ctx,gn,gv):
        h,v,f,c = ctx.saved_tensors
        d,k = h.size(-1),c.size(-1)
        dh,dv,df,dc = map(torch.empty_like,(h,v,f,c))
        _write[(h.numel()//d,)](h,v,f,c,None,None,gn.contiguous(),gv.contiguous() if gv is not None else None,
                               dh,dv,df,dc,d,k,triton.next_power_of_2(d),True,FORCE_TAU**2)
        return dh,dv,df,dc
