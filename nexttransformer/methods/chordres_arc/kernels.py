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
    radial = tl.sum(update * base, 0) / D
    tangent = update - radial * base
    x = tl.sum(tangent * tangent, 0) / D
    angle = tl.sqrt(tl.maximum(x, 1.e-2))
    cos = tl.where(x < 1.e-2, 1. + x * (-.5 + x * (1./24. - x/720.)), tl.cos(angle))
    sinc = tl.where(x < 1.e-2, 1. + x * (-1./6. + x * (1./120. - x/5040.)), tl.sin(angle) / angle)
    nxt = cos * base + sinc * tangent

    # Projected chord, expanded to vanish exactly when tangent = 0.
    d = (sinc / hi) * (cos * tangent - (x * sinc) * base)
    vr = tl.sum(v * nxt, 0) / D
    u = v - vr * nxt
    u2 = tl.sum(u * u, 0) / D
    ud = tl.maximum(u2, 1e-12)
    parallel = (tl.sum(u * d, 0) / D) / ud
    retention = beta + diff * parallel
    if not BWD:
        tl.store(NH + idx, nxt, mask)
        tl.store(NV + idx, retention * u + gt * d, mask)
    else:
        gh = tl.load(GH + idx, mask, 0.).to(tl.float32)
        gv = tl.load(GV + idx, mask, 0.).to(tl.float32)
        gu, gd = tl.reduce((gv * u, gv * d), 0, _pair)
        gr = tl.sum(gv * nxt, 0) / D
        # u = P_nxt(v), d = -P_nxt(h). Combine their VJPs in the basis
        # (gv, v, h), dropping only the component normal to the Exp output.
        coeff = diff * (gu / D) / ud
        corr = tl.where(u2 >= 1.e-12, -2. * parallel * coeff, 0.)
        hr = cos / hi
        kv = hr * coeff - vr * corr - retention * gr
        kh = vr * coeff + gt * gr
        gn = gh + (hr * gt - vr * retention) * gv + kv * v + kh * h

        # 2 d sinc(sqrt(x))/dx. Use only two scalar reductions for the Exp VJP.
        ds = tl.where(x < 1.e-2, -1./3. + x * (1./30. - x/840.),
                      (cos - sinc) / tl.maximum(x, 1.e-2))
        normal, tangential = tl.reduce((gn * base, gn * tangent), 0, _pair)
        a, b = normal / D, tangential / D
        gtan = gn - a * base
        gupdate = sinc * gtan + (ds * b - sinc * a) * tangent
        # Pull the tangent projection and unit-RMS base back to the stored h.
        dh = hi * (cos * gtan - radial * gupdate - (sinc * a) * tangent)
        dh += kh * nxt - gt * gv - coeff * v
        direct = retention * gv + corr * v - coeff * h + kv * nxt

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
        tl.store(DC + c + 3, gu)
        tl.store(DC + c + 4, parallel * gu)
        tl.store(DC + c + 5, gd - parallel * gu)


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
