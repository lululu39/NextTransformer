"""One token per CTA. No materialized concatenations or full-width gate activations."""
import torch
import triton
import triton.language as tl

from flash_residuals.ops.common._primitives import _bf
from nexttransformer.methods.memres_g16_momentum import GATE_EPS


@triton.jit
def _gate(x, m, W, B, d, live, D: tl.constexpr):
    left = tl.load(W + d, live, 0.).to(tl.float32)
    right = tl.load(W + D + d, live, 0.).to(tl.float32)
    return tl.sigmoid(tl.sum(x * left + m * right, 0) + tl.load(B))


@triton.jit
def _forward(H, M, F, WL, BL, WB, BB, Y, V, Q, C, Stats, FIRST: tl.constexpr, EPS: tl.constexpr,
             D: tl.constexpr):
    r = tl.program_id(0)
    d = tl.arange(0, 2048)
    live = d < D
    off = r * D + d
    h = tl.load(H + off, live, 0.).to(tl.float32)
    m = tl.load(M + off, live, 0.).to(tl.float32)
    if F is not None:
        h = _bf(h + tl.load(F + off, live, 0.).to(tl.float32))
        tl.store(Y + off, h, live)
    h2 = tl.sum(h * h, 0) / D
    ih = tl.rsqrt(h2 + EPS)
    lam = _gate(h * ih, m, WL, BL, d, live, D)
    if FIRST:
        u, u2 = h, h2
    else:
        inv = 1. / (tl.sum(m * m, 0) + EPS)
        coeff = tl.sum(h * m, 0) * inv
        u = h - (lam * coeff) * m
        u2 = tl.sum(u * u, 0) / D
        tl.store(Stats + r * 4 + 2, inv)
        tl.store(Stats + r * 4 + 3, coeff)
    iq = tl.rsqrt(tl.maximum(u2, 1.e-12))
    # The beta gate, EMA and branch all consume the same rounded q.
    q = _bf(u * iq)
    beta = _gate(q, m, WB, BB, d, live, D)
    v = q if FIRST else tl.fma(beta, m, (1. - beta) * q)
    tl.store(V + off, v, live)
    tl.store(Q + off, q, live)
    tl.store(C + r * 2, lam)
    tl.store(C + r * 2 + 1, beta)
    tl.store(Stats + r * 4, ih)
    tl.store(Stats + r * 4 + 1, tl.where(u2 >= 1.e-12, iq, -iq))


@triton.jit
def _backward(Y, M, WL, WB, C, Stats, DY, DV, DQ, DC, DH, DM, DZ, FIRST: tl.constexpr, D: tl.constexpr):
    r = tl.program_id(0)
    d = tl.arange(0, 2048)
    live = d < D
    off = r * D + d
    h = tl.load(Y + off, live, 0.).to(tl.float32)
    m = tl.load(M + off, live, 0.).to(tl.float32)
    lam = tl.load(C + r * 2)
    beta = tl.load(C + r * 2 + 1)
    ih = tl.load(Stats + r * 4)
    iq = tl.load(Stats + r * 4 + 1)
    if FIRST:
        u = h
    else:
        inv = tl.load(Stats + r * 4 + 2)
        coeff = tl.load(Stats + r * 4 + 3)
        u = h - (lam * coeff) * m
    q = u * tl.abs(iq)
    dv = tl.load(DV + off, live, 0.).to(tl.float32) if DV is not None else tl.full((2048,), 0., tl.float32)
    dq = tl.load(DQ + off, live, 0.).to(tl.float32) if DQ is not None else tl.full((2048,), 0., tl.float32)
    db = tl.load(DC + r * 2 + 1) if DC is not None else 0.
    if not FIRST:
        db += tl.sum(dv * (m - _bf(q)), 0)
    dzb = db * beta * (1. - beta)
    via_read = dzb * tl.load(WB + d, live, 0.)
    dm = dzb * tl.load(WB + D + d, live, 0.)
    if FIRST:
        dq = _bf(dq + dv + _bf(via_read))
    else:
        dm += beta * dv
        dq = _bf(dq + _bf(via_read + (1. - beta) * dv))
    du = tl.abs(iq) * (dq - tl.where(iq > 0., q * (tl.sum(q * dq, 0) / D), 0.))
    dl = tl.load(DC + r * 2) if DC is not None else 0.
    if FIRST:
        dh = du
    else:
        dot = tl.sum(du * m, 0)
        dl -= dot * coeff
        factor = dot * inv
        dh = du - lam * factor * m
        dm -= lam * (coeff * du + factor * (h - 2. * coeff * m))
    dzl = dl * lam * (1. - lam)
    tl.store(DZ + r * 2, dzl)
    tl.store(DZ + r * 2 + 1, dzb)
    dx = dzl * tl.load(WL + d, live, 0.)
    x = h * ih
    dh += ih * (dx - x * (tl.sum(x * dx, 0) / D))
    dm += dzl * tl.load(WL + D + d, live, 0.)
    if DY is not None:
        dh = _bf(dh) + tl.load(DY + off, live, 0.).to(tl.float32)
    tl.store(DH + off, dh, live)
    tl.store(DM + off, dm, live)


@triton.jit
def _weight_grad(Y, M, Q, Stats, DZ, Part, N, D: tl.constexpr, R: tl.constexpr, W: tl.constexpr):
    block = tl.program_id(1)
    d = tl.program_id(0) * W + tl.arange(0, W)
    r = block * R + tl.arange(0, R)
    off = r[:, None] * D + d[None, :]
    mask = r < N
    dl = tl.load(DZ + 2 * r, mask, 0.)
    db = tl.load(DZ + 2 * r + 1, mask, 0.)
    ih = tl.load(Stats + 4 * r, mask, 0.)
    h = tl.load(Y + off, mask[:, None], 0.).to(tl.float32)
    m = tl.load(M + off, mask[:, None], 0.).to(tl.float32)
    q = tl.load(Q + off, mask[:, None], 0.).to(tl.float32)
    p = Part + block * 4 * D + d
    tl.store(p, tl.sum(h * (dl * ih)[:, None], 0))
    tl.store(p + D, tl.sum(m * dl[:, None], 0))
    tl.store(p + 2 * D, tl.sum(q * db[:, None], 0))
    tl.store(p + 3 * D, tl.sum(m * db[:, None], 0))


class FusedReadEMA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, m, residual, wl, bl, wb, bb, first):
        ctx.set_materialize_grads(False)
        h, m = h.contiguous(), m.contiguous()
        if residual is not None:
            residual = residual.contiguous()
        y = h if residual is None else torch.empty_like(h)
        v, q = torch.empty_like(h), torch.empty_like(h)
        n, d = h.numel() // h.size(-1), h.size(-1)
        c = wl.new_empty((*h.shape[:-1], 2))
        stats = wl.new_empty(n, 4)
        _forward[(n,)](h, m, residual, wl, bl, wb, bb, y, v, q, c, stats, first, GATE_EPS, d, num_warps=4)
        ctx.save_for_backward(y, m, q, wl, wb, c, stats)
        ctx.has_residual, ctx.first = residual is not None, first
        return y, v, q, c

    @staticmethod
    def backward(ctx, dy, dv, dq, dc):
        y, m, q, wl, wb, c, stats = ctx.saved_tensors
        n, d = stats.size(0), y.size(-1)
        dh, dm, dz = torch.empty_like(y), torch.empty_like(m), torch.empty_like(c)
        dy, dv, dq, dc = (z.contiguous() if z is not None else None for z in (dy, dv, dq, dc))
        _backward[(n,)](y, m, wl, wb, c, stats, dy, dv, dq, dc, dh, dm, dz, ctx.first, d, num_warps=4)
        rows, width = 128, 32
        splits = triton.cdiv(n, rows)
        part = wl.new_empty(splits, 2, 2 * d)
        _weight_grad[(d // width, splits)](y, m, q, stats, dz, part, n, d, rows, width, num_warps=4)
        dwl, dwb = part.sum(0).split(1)
        dbl, dbb = dz.view(n, 2).sum(0).split(1)
        return dh, dm, dh if ctx.has_residual else None, dwl, dbl, dwb, dbb, None
