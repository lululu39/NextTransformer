"""One BF16 write and VJP for the two step-memory controls and velocity-first Chord."""
import torch
import triton
import triton.language as tl

from nexttransformer.methods.chordres_update_soft_force import FORCE_TAU
from nexttransformer.methods.chordres_update_soft_force.kernels import WRITE_WARPS


@triton.jit
def _write(H, V, F, C, Q, NH, NV, GH, GV, DH, DV, DF, DC, DQ,
           D: tl.constexpr, BLOCK: tl.constexpr, TAU2: tl.constexpr,
           ANCHOR: tl.constexpr, FIRST: tl.constexpr, BWD: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    idx = row.to(tl.int64) * D + col
    mask = col < D
    h = tl.load(H + idx, mask, 0.).to(tl.float32)
    v = tl.load(V + idx, mask, 0.).to(tl.float32)
    z = tl.load(F + idx, mask, 0.).to(tl.float32)
    fi = tl.rsqrt(tl.sum(z * z, 0) / D + TAU2)
    f = z * fi
    alpha = tl.load(C + row * 6 + 1)
    if FIRST:
        beta = tl.load(C + row * 6 + 3)
        gamma = tl.load(C + row * 6 + 4)
        memory = beta * v + gamma * f
        y = h + alpha * memory
    else:
        origin = tl.load(Q + idx, mask, 0.).to(tl.float32) if ANCHOR else h
        gain = tl.load(C + row * 6 + 2) - alpha
        v2 = tl.sum(v * v, 0) / D
        den = tl.maximum(v2, 1e-12)
        along = (tl.sum(f * v, 0) / D) / den
        y = origin + alpha * f + (gain * along) * v
    y2 = tl.sum(y * y, 0) / D
    yi = tl.rsqrt(tl.maximum(y2, 1e-12))
    nxt = y * yi
    if not FIRST:
        memory = nxt - h
    radial = tl.sum(memory * nxt, 0) / D
    if not BWD:
        tl.store(NH + idx, nxt, mask)
        tl.store(NV + idx, memory - radial * nxt, mask)
    else:
        gh = tl.load(GH + idx, mask, 0.).to(tl.float32)
        gv = tl.load(GV + idx, mask, 0.).to(tl.float32)
        # Both the vector and its tangent plane depend on the forward computation.
        coeff = tl.sum(gv * nxt, 0) / D
        dm = gv - coeff * nxt
        dn = gh - radial * gv - coeff * memory
        if not FIRST:
            dn += dm
        dy = yi * (dn - tl.where(y2 >= 1e-12, nxt * (tl.sum(dn * nxt, 0) / D), 0.))
        dc = DC + row * 6
        tl.store(dc, 0.)
        tl.store(dc + 5, 0.)
        if FIRST:
            dh = dy
            dw = dm + alpha * dy
            dv = beta * dw
            df = gamma * dw
            tl.store(dc + 1, tl.sum(dy * memory, 0))
            tl.store(dc + 2, 0.)
            tl.store(dc + 3, tl.sum(dw * v, 0))
            tl.store(dc + 4, tl.sum(dw * f, 0))
        else:
            if ANCHOR:
                tl.store(DQ + idx, dy, mask)
                dh = -dm
            else:
                dh = dy - dm
            dot = gain * (tl.sum(dy * v, 0) / D) / den
            df = alpha * dy + dot * v
            dv = (gain * along) * dy + dot * (
                f - tl.where(v2 >= 1e-12, 2. * along * v, 0.))
            tl.store(dc + 1, tl.sum(dy * (f - along * v), 0))
            tl.store(dc + 2, tl.sum(dy * (along * v), 0))
            tl.store(dc + 3, 0.)
            tl.store(dc + 4, 0.)
        tl.store(DH + idx, dh, mask)
        tl.store(DV + idx, dv, mask)
        tl.store(DF + idx, fi * (df - f * (tl.sum(df * f, 0) / D)), mask)


class Write(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, v, force, controls, anchor, velocity_first):
        h, v, force = h.contiguous(), v.contiguous(), force.contiguous()
        anchor = anchor.contiguous() if anchor is not None else None
        d = h.shape[-1]
        nh, nv = torch.empty_like(h), torch.empty_like(v)
        _write[(h.numel() // d,)](
            h, v, force, controls, anchor, nh, nv, None, None, None, None, None, None, None,
            d, triton.next_power_of_2(d), FORCE_TAU**2, anchor is not None, velocity_first, False,
            num_warps=WRITE_WARPS.get(d, 4),
        )
        ctx.save_for_backward(h, v, force, controls, anchor)
        ctx.velocity_first = velocity_first
        return nh, nv

    @staticmethod
    def backward(ctx, gh, gv):
        h, v, force, controls, anchor = ctx.saved_tensors
        d = h.shape[-1]
        dh, dv, df, dc = (torch.empty_like(x) for x in (h, v, force, controls))
        dq = torch.empty_like(anchor) if anchor is not None else None
        _write[(h.numel() // d,)](
            h, v, force, controls, anchor, None, None, gh.contiguous(), gv.contiguous(), dh, dv, df, dc, dq,
            d, triton.next_power_of_2(d), FORCE_TAU**2, anchor is not None, ctx.velocity_first, True,
            num_warps=WRITE_WARPS.get(d, 4),
        )
        return dh, dv, df, dc, dq, None
