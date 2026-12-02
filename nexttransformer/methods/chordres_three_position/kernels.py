"""Fused per-token trajectory read, spherical update, and reverse-mode derivatives."""

import torch
import triton
import triton.language as tl

from nexttransformer.methods.chordres_three_velocity.kernels import (
    _projection,
    _projection_grad,
)
from . import controls, FORCE_TAU


_training_controls = torch.compile(controls, fullgraph=True, dynamic=False)


@torch.compile(fullgraph=True, dynamic=True)
def _inference_controls(z, gate, bias, post_bias, scales):
    torch._dynamo.mark_static(z, 1)
    torch._dynamo.mark_static(gate, 1)
    torch._dynamo.mark_static(bias, 0)
    torch._dynamo.mark_static(post_bias, 0)
    torch._dynamo.mark_static(scales, 0)
    return controls(z, gate, bias, post_bias, scales)


def effective_controls(z, gate, bias, post_bias, scales):
    if torch.is_grad_enabled():
        return _training_controls(z, gate, bias, post_bias, scales)
    packed = _inference_controls(
        z.reshape(-1, z.size(-1)),
        gate.reshape(-1, 3),
        bias.detach(),
        post_bias.detach(),
        scales.detach(),
    )
    return packed.reshape(*z.shape[:-1], packed.size(-1))


@triton.jit
def _unit(x, D: tl.constexpr):
    ms = tl.sum(x * x, 0) / D
    inv = tl.rsqrt(tl.maximum(ms, 1e-12))
    return x * inv, inv, ms


@triton.jit
def _unit_grad(g, y, inv, ms, D: tl.constexpr):
    return inv * (g - tl.where(ms >= 1e-12, y * (tl.sum(g * y, 0) / D), 0.0))


@triton.jit
def _route(
    H,
    V,
    BIAS,
    W,
    Q,
    GATE,
    GQ,
    GG,
    DH,
    DV,
    PART_BIAS,
    PART_GATE,
    D: tl.constexpr,
    B: tl.constexpr,
    BACK: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, B)
    mask = lane < D
    bank = H + row * 3 * D + lane
    v = tl.load(V + row * D + lane, mask, 0).to(tl.float32)
    a = tl.load(bank, mask, 0).to(tl.float32)
    b = tl.load(bank + D, mask, 0).to(tl.float32)
    c = tl.load(bank + 2 * D, mask, 0).to(tl.float32)
    scale: tl.constexpr = D**-0.5
    la = tl.sum(a * v, 0) * scale + tl.load(BIAS)
    lb = tl.sum(b * v, 0) * scale + tl.load(BIAS + 1)
    lc = tl.sum(c * v, 0) * scale + tl.load(BIAS + 2)
    peak = tl.maximum(la, tl.maximum(lb, lc))
    wa, wb, wc = tl.exp(la - peak), tl.exp(lb - peak), tl.exp(lc - peak)
    denom = wa + wb + wc
    weights = (wa / denom, wb / denom, wc / denom)
    states = (a, b, c)
    mixed = a + (weights[1] * (b - a) + weights[2] * (c - a))
    q, inv, ms = _unit(mixed, D)
    if BACK:
        dq = tl.load(GQ + row * D + lane, mask, 0).to(tl.float32)
        dm = _unit_grad(dq, q, inv, ms, D)
        dv = tl.full((B,), 0, tl.float32)
    else:
        tl.store(Q + row * D + lane, q, mask)
    for i in tl.static_range(3):
        h = states[i]
        weight = tl.load(W + i * D + lane, mask, 0)
        gate_inv = tl.rsqrt(tl.sum(h * h, 0) / D + 1e-6)
        raw = tl.sum(h * weight, 0) * gate_inv
        if BACK:
            gg = tl.load(GG + row * 3 + i)
            ds = weights[i] * tl.sum(dm * (h - mixed), 0)
            dh = weights[i] * dm + ds * scale * v
            dh += (gg * gate_inv) * (weight - h * (gate_inv * raw / D))
            dv += ds * scale * h
            tl.store(DH + (row * 3 + i) * D + lane, dh, mask)
            tl.store(PART_BIAS + row * 3 + i, ds)
            tl.store(PART_GATE + row * 3 + i, gg * gate_inv)
        else:
            tl.store(GATE + row * 3 + i, raw)
    if BACK:
        tl.store(DV + row * D + lane, dv, mask)


@triton.jit
def _write_weight_grad(
    H,
    SCALE,
    PART,
    ROWS,
    D: tl.constexpr,
    ROW_TILE: tl.constexpr,
    COL_TILE: tl.constexpr,
):
    col = tl.program_id(0) * COL_TILE + tl.arange(0, COL_TILE)
    split = tl.program_id(1)
    stream = tl.program_id(2)
    row = split * ROW_TILE + tl.arange(0, ROW_TILE)
    ix = (row[:, None] * 3 + stream) * D + col[None, :]
    values = tl.load(H + ix, (row[:, None] < ROWS) & (col[None, :] < D), 0).to(
        tl.float32
    )
    scale = tl.load(SCALE + row * 3 + stream, row < ROWS, 0)
    tl.store(
        PART + (split * 3 + stream) * D + col,
        tl.sum(values * scale[:, None], 0),
        col < D,
    )


class Route(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, v, bias, weight):
        d, rows = v.size(-1), v.numel() // v.size(-1)
        q = torch.empty_like(v)
        gate = weight.new_empty((*v.shape[:-1], 3))
        _route[(rows,)](
            h,
            v,
            bias,
            weight,
            q,
            gate,
            None,
            None,
            None,
            None,
            None,
            None,
            d,
            triton.next_power_of_2(d),
            False,
        )
        ctx.save_for_backward(h, v, bias, weight)
        return q, gate

    @staticmethod
    def backward(ctx, dq, dg):
        h, v, bias, weight = ctx.saved_tensors
        d, rows = v.size(-1), v.numel() // v.size(-1)
        dh, dv = torch.empty_like(h), torch.empty_like(v)
        db = bias.new_empty((rows, 3))
        factors = torch.empty_like(db)
        _route[(rows,)](
            h,
            v,
            bias,
            weight,
            None,
            None,
            dq.contiguous(),
            dg.contiguous(),
            dh,
            dv,
            db,
            factors,
            d,
            triton.next_power_of_2(d),
            True,
        )
        splits = triton.cdiv(rows, 64)
        dw = weight.new_empty((splits, 3, d))
        _write_weight_grad[(triton.cdiv(d, 64), splits, 3)](
            h, factors, dw, rows, d, 64, 64
        )
        return dh, dv, db.sum(0), dw.sum(0)


@triton.jit
def _write(
    H,
    V,
    F,
    C,
    N,
    NV,
    GN,
    GV,
    DH,
    DV,
    DF,
    DC,
    D: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    BACK: tl.constexpr,
    TAU2: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, B)
    mask = lane < D
    ix = row * D + lane
    c = C + row * K
    ap, al = tl.load(c), tl.load(c + 1)
    v = tl.load(V + ix, mask, 0).to(tl.float32)
    f = tl.load(F + ix, mask, 0).to(tl.float32)
    fi = tl.rsqrt(tl.sum(f * f, 0) / D + TAU2)
    delta = f * fi
    along, den, v2 = _projection(delta, v, D)
    step = ap * delta + ((al - ap) * along) * v
    old_sum = tl.full((B,), 0, tl.float32)
    new_sum = tl.full((B,), 0, tl.float32)
    positions, inverses, powers = (), (), ()
    for s in tl.static_range(3):
        ixs = (3 * row + s) * D + lane
        h = tl.load(H + ixs, mask, 0).to(tl.float32)
        n, ni, ms = _unit(h + tl.load(c + 2 + s) * step, D)
        if K == 8:
            old_sum += h
            new_sum += n
        if BACK:
            positions += (n,)
            inverses += (ni,)
            powers += (ms,)
        else:
            tl.store(N + ixs, n, mask)
    if BACK:
        grad_old = tl.full((B,), 0, tl.float32)
        grad_new = tl.full((B,), 0, tl.float32)
        direct_v = tl.full((B,), 0, tl.float32)
    if K == 8:
        m, mi, m2 = _unit(old_sum * (1.0 / 3), D)
        center, ci, c2 = _unit(new_sum * (1.0 / 3), D)
        chord = center - m
        vr = tl.sum(v * center, 0) / D
        dr = tl.sum(chord * center, 0) / D
        u, disp = v - vr * center, chord - dr * center
        par, uden, u2 = _projection(disp, u, D)
        beta, gp, gt = tl.load(c + 5), tl.load(c + 6), tl.load(c + 7)
        if BACK:
            gy = tl.load(GV + ix, mask, 0).to(tl.float32)
            gd, gu = _projection_grad(disp, u, (gp - gt) * gy, par, uden, u2, D)
            gd += gt * gy
            gu += beta * gy
            gur, gdr = tl.sum(gu * center, 0) / D, tl.sum(gd * center, 0) / D
            direct_v = gu - gur * center
            gchord = gd - gdr * center
            gcenter = gchord - vr * gu - gur * v - dr * gd - gdr * chord
            grad_old = _unit_grad(-gchord, m, mi, m2, D) * (1.0 / 3)
            grad_new = _unit_grad(gcenter, center, ci, c2, D) * (1.0 / 3)
            tl.store(DC + row * K + 5, tl.sum(gy * u, 0))
            tl.store(DC + row * K + 6, tl.sum(gy * (par * u), 0))
            tl.store(DC + row * K + 7, tl.sum(gy * (disp - par * u), 0))
        else:
            tl.store(NV + ix, beta * u + gt * disp + (gp - gt) * par * u, mask)
    if BACK:
        gs = tl.full((B,), 0, tl.float32)
        for s in tl.static_range(3):
            ixs = (3 * row + s) * D + lane
            gn = tl.load(GN + ixs, mask, 0).to(tl.float32) + grad_new
            gx = _unit_grad(gn, positions[s], inverses[s], powers[s], D)
            gs += tl.load(c + 2 + s) * gx
            tl.store(DH + ixs, gx + grad_old, mask)
            tl.store(DC + row * K + 2 + s, tl.sum(gx * step, 0))
        gd, gv = _projection_grad(delta, v, (al - ap) * gs, along, den, v2, D)
        gd += ap * gs
        tl.store(DF + ix, fi * (gd - delta * (tl.sum(gd * delta, 0) / D)), mask)
        tl.store(DV + ix, direct_v + gv, mask)
        tl.store(DC + row * K, tl.sum(gs * (delta - along * v), 0))
        tl.store(DC + row * K + 1, tl.sum(gs * (along * v), 0))


class Write(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, v, force, c):
        d, k = v.size(-1), c.size(-1)
        n = torch.empty_like(h)
        nv = torch.empty_like(v) if k == 8 else None
        _write[(v.numel() // d,)](
            h,
            v,
            force,
            c,
            n,
            nv,
            None,
            None,
            None,
            None,
            None,
            None,
            d,
            k,
            triton.next_power_of_2(d),
            False,
            FORCE_TAU**2,
        )
        ctx.save_for_backward(h, v, force, c)
        return n, nv

    @staticmethod
    def backward(ctx, gn, gv):
        h, v, f, c = ctx.saved_tensors
        d, k = v.size(-1), c.size(-1)
        dh, dv, df, dc = map(torch.empty_like, (h, v, f, c))
        _write[(v.numel() // d,)](
            h,
            v,
            f,
            c,
            None,
            None,
            gn.contiguous(),
            gv.contiguous() if gv is not None else None,
            dh,
            dv,
            df,
            dc,
            d,
            k,
            triton.next_power_of_2(d),
            True,
            FORCE_TAU**2,
        )
        return dh, dv, df, dc
