"""Fused full-step writes with one, four or sixteen independent retention logits."""
import torch
import triton
import triton.language as tl

from nexttransformer.methods.memres_d_beta75.kernels import _pair, _WRITE_WARPS


@triton.jit
def _write(H, M, F, C, HN, MN, GH, GM, DH, DM, DF, DC, D: tl.constexpr,
           K: tl.constexpr, BLOCK: tl.constexpr, BWD: tl.constexpr):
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
        groups: tl.constexpr = K - 4
        eta = tl.load(C + c + 3)
        z = tl.load(C + c + 4 + lane // (D // groups), mask, 0.)
        beta = tl.sigmoid(z)
        if not BWD:
            # Match the four-band kernel's rounding order before the BF16 store.
            tl.store(MN + idx, tl.fma(beta, m, eta * step), mask)
        else:
            gm = tl.load(GM + idx, mask, 0.).to(tl.float32)
            dm = beta * gm
            ds = dh + eta * gm
            tl.store(DC + c + 3, tl.sum(step * gm, 0))
            # Pad each contiguous group separately for non-power-of-two widths.
            part = lane % (BLOCK // groups)
            pos = (lane // (BLOCK // groups)) * (D // groups) + part
            vals = tl.gather(gm * m, pos, axis=0)
            padded = tl.where(part < D // groups, vals, 0.)
            bm = tl.sum(tl.reshape(padded, (groups, BLOCK // groups)), 1)
            slots = tl.arange(0, groups)
            b = tl.sigmoid(tl.load(C + c + 4 + slots))
            tl.store(DC + c + 4 + slots, bm * b * (1. - b))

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
    def forward(ctx, h, m, force, controls):
        h, m, force, controls = (x.contiguous() for x in (h, m, force, controls))
        d, k = h.size(-1), controls.size(-1)
        if k not in (3, 5, 8, 20) or (k != 3 and d % (k - 4)):
            raise ValueError("Invalid Momentum control count or group width")
        ctx.grid = (h.numel() // d,)
        ctx.sizes = d, k, triton.next_power_of_2(d)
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
        return dh, dm, df, dc
