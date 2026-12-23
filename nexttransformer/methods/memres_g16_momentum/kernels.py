"""Fused additive G16 writes. The full-step path has no position projection."""
import torch
import triton
import triton.language as tl

from nexttransformer.methods.memres_d_beta75.kernels import _pair, _triple, _WRITE_WARPS
from . import GROUPS, KEY_REL_TOL_SQ


@triton.jit
def _write(H, M, F, C, HN, MN, GH, GM, DH, DM, DF, DC, D: tl.constexpr,
           K: tl.constexpr, BLOCK: tl.constexpr, TOL2: tl.constexpr,
           COMPLEMENT: tl.constexpr, BWD: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    mask = lane < D
    idx = row.to(tl.int64) * D + lane
    c = row * K
    h = tl.load(H + idx, mask, 0.).to(tl.float32)
    m = tl.load(M + idx, mask, 0.).to(tl.float32)
    f = tl.load(F + idx, mask, 0.).to(tl.float32)
    perp = tl.load(C + c + 1)
    diff = tl.load(C + c + 2) - perp
    mm, fm = tl.reduce((m * m, f * m), 0, _pair)
    m2 = mm / D
    den = tl.maximum(m2, 1.e-12)
    along = (fm / D) / den
    step = perp * f + (diff * along) * m
    x = h + step
    if BWD:
        dh = tl.load(GH + idx, mask, 0.).to(tl.float32)
        ds = dh
        dm = tl.full((BLOCK,), 0., tl.float32)
    else:
        tl.store(HN + idx, x, mask)

    if K != 3:
        # Same control layout as MemRes-D, including the pre-activated first gate.
        group = lane // (D // 16)
        slot = tl.where(group == 0, 3, 4 + group)
        z = tl.load(C + c + slot, mask, 0.)
        beta = tl.where(group == 0, z, tl.sigmoid(z))
        eta = tl.sigmoid(tl.load(C + c + 4))
        if COMPLEMENT:
            xx, sx, ss = tl.reduce((x * x, step * x, step * step), 0, _triple)
            safe_x = tl.where(xx > 0., xx, 1.)
            r = sx / safe_x
            u = step - r * x
            rate = tl.where(tl.sum(u * u, 0) > TOL2 * ss, eta, 0.)
        else:
            u = step
            rate = eta
        if not BWD:
            tl.store(MN + idx, beta * m + rate * u, mask)
        else:
            gm = tl.load(GM + idx, mask, 0.).to(tl.float32)
            dm = beta * gm
            du = rate * gm
            if COMPLEMENT:
                k = tl.sum(du * x, 0) / safe_x
                dh = dh - r * du - k * (u - r * x)
                ds = dh + du - k * x
            else:
                ds = dh + du
            tl.store(DC + c + 4, tl.sum(u * gm, 0) * rate * (1. - eta))
            part = lane % (BLOCK // 16)
            pos = (lane // (BLOCK // 16)) * (D // 16) + part
            vals = tl.gather(gm * m, pos, axis=0)
            bm = tl.sum(tl.reshape(tl.where(part < D // 16, vals, 0.), (16, BLOCK // 16)), 1)
            g = tl.arange(0, 16)
            slots = tl.where(g == 0, 3, 4 + g)
            b = tl.sigmoid(tl.load(C + c + slots))
            tl.store(DC + c + slots, tl.where(g == 0, bm, bm * b * (1. - b)))

    if BWD:
        sm, sf = tl.reduce((ds * m, ds * f), 0, _pair)
        coeff = diff * (sm / D) / den
        df = perp * ds + coeff * m
        dm = dm + (diff * along) * ds + coeff * (
            f - tl.where(m2 >= 1.e-12, 2. * along * m, 0.))
        tl.store(DC + c, 0.)
        tl.store(DC + c + 1, sf - along * sm)
        tl.store(DC + c + 2, along * sm)
        tl.store(DH + idx, dh, mask)
        tl.store(DM + idx, dm, mask)
        tl.store(DF + idx, df, mask)


class Write(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, m, force, controls, complement):
        h, m, force, controls = (x.contiguous() for x in (h, m, force, controls))
        d, k = h.size(-1), controls.size(-1)
        if d % GROUPS or k not in (3, GROUPS + 4):
            raise ValueError("Invalid G16 control count or group width")
        ctx.grid = (h.numel() // d,)
        ctx.sizes = d, k, triton.next_power_of_2(d), KEY_REL_TOL_SQ, complement
        ctx.warps = _WRITE_WARPS.get(d, 4)
        hn, mn = torch.empty_like(h), None if k == 3 else torch.empty_like(m)
        _write[ctx.grid](h, m, force, controls, hn, mn, None, None, None, None, None, None,
                         *ctx.sizes, False, num_warps=ctx.warps)
        ctx.save_for_backward(h, m, force, controls)
        return hn, mn

    @staticmethod
    def backward(ctx, gh, gm):
        h, m, force, controls = ctx.saved_tensors
        dh, dm, df, dc = map(torch.empty_like, ctx.saved_tensors)
        _write[ctx.grid](h, m, force, controls, None, None, gh.contiguous(),
                         gm.contiguous() if gm is not None else None, dh, dm, df, dc,
                         *ctx.sizes, True, num_warps=ctx.warps)
        return dh, dm, df, dc, None
