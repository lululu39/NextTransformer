"""One fused Arc write per token. Recompute geometry in backward, saving no FP32 vectors."""
import torch
import triton
import triton.language as tl

from nexttransformer.methods.chordres_update_soft_force import FORCE_TAU
from nexttransformer.methods.chordres_update_soft_force.kernels import WRITE_WARPS


@triton.jit
def _pair(a, b, c, d):
    return a + c, b + d


@triton.jit
def _arc_write(H, V, F, C, NH, NV, GH, GV, DH, DV, DF, DC,
               D: tl.constexpr, BLOCK: tl.constexpr, TAU2: tl.constexpr, BWD: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    idx = row.to(tl.int64) * D + col
    mask = col < D
    h = tl.load(H + idx, mask, 0.).to(tl.float32)
    v = tl.load(V + idx, mask, 0.).to(tl.float32)
    z = tl.load(F + idx, mask, 0.).to(tl.float32)
    c = row * 6
    perp = tl.load(C + c + 1)
    gain = tl.load(C + c + 2) - perp
    beta = tl.load(C + c + 3)
    gp = tl.load(C + c + 4)
    gt = tl.load(C + c + 5)
    diff = gp - gt
    fi = tl.rsqrt(tl.sum(z * z, 0) / D + TAU2)
    f = z * fi
    v2 = tl.sum(v * v, 0) / D
    den = tl.maximum(v2, 1e-12)
    fv = tl.sum(f * v, 0)
    along = (fv / D) / den
    update = perp * f + (gain * along) * v

    # Correct BF16 radius drift once, then rotate in the plane of base and tangent.
    hi = tl.rsqrt(tl.maximum(tl.sum(h * h, 0) / D, 1e-12))
    base = hi * h
    ur, vr = tl.reduce((update * base, v * base), 0, _pair)
    radial = ur / D
    drift = vr / D
    tangent = update - radial * base
    w = v - drift * base
    tt, wt = tl.reduce((tangent * tangent, w * tangent), 0, _pair)
    x = tt / D
    cross = wt / D
    w2 = tl.sum(w * w, 0) / D
    wd = tl.maximum(w2, 1e-12)
    parallel = cross / wd
    retention = beta + diff * parallel

    safe = tl.maximum(x, 1.e-2)
    angle = tl.sqrt(safe)
    small = x < 1.e-2
    cos = tl.where(small, 1. + x * (-.5 + x * (1./24. - x/720.)), tl.cos(angle))
    sinc = tl.where(small, 1. + x * (-1./6. + x * (1./120. - x/5040.)), tl.sin(angle) / angle)
    cosc = tl.where(small, -.5 + x * (1./24. + x * (-1./720. + x/40320.)), (cos - 1.) / safe)

    # m = retention*w + gt*tangent. Contract m with the step using known
    # moments, so parallel transport needs no extra reduction or vector IO.
    mt = retention * cross + gt * x
    bt = gt + cosc * mt
    bn = -sinc * mt
    if not BWD:
        tl.store(NH + idx, cos * base + sinc * tangent, mask)
        tl.store(NV + idx, retention * w + bt * tangent + bn * base, mask)
    else:
        gh = tl.load(GH + idx, mask, 0.).to(tl.float32)
        gv = tl.load(GV + idx, mask, 0.).to(tl.float32)
        hb, ht = tl.reduce((gh * base, gh * tangent), 0, _pair)
        vb, vt = tl.reduce((gv * base, gv * tangent), 0, _pair)
        vw = tl.sum(gv * w, 0)
        # Adjoint of transport, the split and the three scalar moments.
        gmt = cosc * vt - sinc * vb
        gr = vw + cross * gmt
        ggt = vt + x * gmt
        ratio = diff * gr / wd
        gcross = (retention * gmt + ratio) / D
        gw2 = tl.where(w2 >= 1.e-12, -2. * parallel * ratio / D, 0.)
        # Twice the derivatives of sinc and cosc with respect to x.
        ds = tl.where(small, -1./3. + x * (1./30. - x/840.), (cos - sinc) / safe)
        dk = tl.where(small, 1./12. + x * (-1./180. + x/6720.), (-sinc - 2. * cosc) / safe)
        gx = (-sinc * hb + ds * (ht - mt * vb) + dk * mt * vt + 2. * gt * gmt) / D

        # Pull both tangent projections back through the same unit base.
        # w and tangent are orthogonal to base, so reuse hb and vb here.
        ghp = gh - (hb / D) * base
        gvp = gv - (vb / D) * base
        gupdate = sinc * ghp + bt * gvp + gx * tangent + gcross * w
        direct = retention * gvp + gcross * tangent + gw2 * w
        dh = hi * (cos * ghp + bn * gvp - radial * gupdate - drift * direct
                   - ((sinc * hb + bt * vb) / D) * tangent - (retention * vb / D) * w)

        step_v, step_f = tl.reduce((gupdate * v, gupdate * f), 0, _pair)
        dot = gain * (step_v / D) / den
        gf = perp * gupdate + dot * v
        dv = direct + (gain * along) * gupdate + dot * (
            f - tl.where(v2 >= 1e-12, 2. * along * v, 0.))
        # Reuse both contractions for the derivative of the soft denominator.
        dz = fi * (gf - f * ((perp * step_f + dot * fv) / D))
        tl.store(DH + idx, dh, mask)
        tl.store(DV + idx, dv, mask)
        tl.store(DF + idx, dz, mask)
        tl.store(DC + c, 0.)
        tl.store(DC + c + 1, step_f - along * step_v)
        tl.store(DC + c + 2, along * step_v)
        tl.store(DC + c + 3, gr)
        tl.store(DC + c + 4, parallel * gr)
        tl.store(DC + c + 5, ggt - parallel * gr)


class ArcWrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, v, force, controls):
        h, v, force, controls = (x.contiguous() for x in (h, v, force, controls))
        d = h.size(-1)
        nh, nv = torch.empty_like(h), torch.empty_like(v)
        _arc_write[(h.numel() // d,)](
            h, v, force, controls, nh, nv, None, None, None, None, None, None,
            d, triton.next_power_of_2(d), FORCE_TAU**2, False, num_warps=WRITE_WARPS.get(d, 4))
        ctx.save_for_backward(h, v, force, controls)
        return nh, nv

    @staticmethod
    def backward(ctx, gh, gv):
        h, v, force, controls = ctx.saved_tensors
        d = h.size(-1)
        dh, dv, df, dc = (torch.empty_like(x) for x in (h, v, force, controls))
        _arc_write[(h.numel() // d,)](
            h, v, force, controls, None, None, gh.contiguous(), gv.contiguous(), dh, dv, df, dc,
            d, triton.next_power_of_2(d), FORCE_TAU**2, True, num_warps=WRITE_WARPS.get(d, 4))
        return dh, dv, df, dc
