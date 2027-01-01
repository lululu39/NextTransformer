"""Fused Delta Read boundary. Each token owns 16 groups and a single global RMS."""

import torch
import triton
import triton.language as tl

from flash_residuals.ops.common._primitives import _bf
from nexttransformer.methods.memres_g16_momentum import GATE_EPS
from nexttransformer.methods.velres_simple_g16 import TAU
from nexttransformer.methods.velres_simple_g16.kernels import _adjoint, _finish, _read, _split
from nexttransformer.methods.velres_simple_g16_alpha_sum.kernels import _grad_input, _grad_w, _project


@triton.jit
def _orthogonal(h, m):
    den = tl.sum(m * m, 1)
    safe = tl.where(den > 0., den, 1.)
    ratio = tl.sum(h * m, 1) / safe
    return h - ratio[:, None] * m, ratio, safe


@triton.jit
def _prepare(H, M, F, Q0, Prev, Y, V, Q, Stats, EPS: tl.constexpr, T2: tl.constexpr, K: tl.constexpr, P: tl.constexpr):
    r = tl.program_id(0)
    g = tl.arange(0, 16)
    j = tl.arange(0, 128)
    off = (r * 16 + g[:, None]) * 96 + j[None, :]
    live = j[None, :] < 96
    h = tl.load(H + off, live, 0.).to(tl.float32)
    m = tl.load(M + off, live, 0.).to(tl.float32)
    if F is not None:
        beta = tl.load(Prev + r * P + g)
        eta = tl.load(Prev + r * P + 16 + g)
        alpha = tl.load(Prev + r * P + P - 1)
        f = tl.load(F + off, live, 0.).to(tl.float32)
        q0 = tl.load(Q0 + off, live, 0.).to(tl.float32)
        h = _bf(h + alpha * f)
        m = _bf(tl.fma(beta[:, None], m, eta[:, None] * q0))
        tl.store(Y + off, h, live)
        tl.store(V + off, m, live)
    h2 = tl.sum(h * h) / 1536
    tl.store(Stats + 4 * r, tl.rsqrt(h2 + EPS))
    tl.store(Stats + 4 * r + 2, tl.rsqrt(tl.sum(m * m) / 1536 + T2))
    if K == 16:
        ih = tl.rsqrt(tl.maximum(h2, 1.e-12))
        tl.store(Stats + 4 * r + 1, tl.where(h2 >= 1.e-12, ih, -ih))
    elif K == 33:
        u, _, _ = _orthogonal(h, m)
        sq = tl.sum(u * u) / 1536
        iq = tl.rsqrt(tl.maximum(sq, 1.e-12))
        tl.store(Q + off, u * iq, live)
        tl.store(Stats + 4 * r + 3, tl.where(sq >= 1.e-12, iq, -iq))


@triton.jit
def _controls(Z, Bias, S, C, DC, DZ, G, N, BWD: tl.constexpr):
    # One flat pass over beta, eta and the final scalar alpha.
    i = tl.program_id(0) * 512 + tl.arange(0, 512)
    live = i < N * 33
    k = i % 33
    scale = tl.load(S + k // 16)
    if BWD:
        val = tl.load(C + i, live, 0.)
        dz = tl.load(DC + i, live, 0.) * val * (1. - tl.where(k == 32, .5, 1.) * val)
        tl.store(DZ + i, dz, live)
        tl.store(G + i, dz * scale, live)
    else:
        z = tl.load(Z + i, live, 0.) * scale + tl.load(Bias + k)
        tl.store(C + i, tl.where(k == 32, 2., 1.) * tl.sigmoid(z), live)


@triton.jit
def _soft_read(Y, V, Stats, Z, Bias, S, C, Q, DQ, DC, DZ, G, BWD: tl.constexpr, COUPLED: tl.constexpr):
    r = tl.program_id(0)
    g = tl.arange(0, 16)
    j = tl.arange(0, 128)
    off = (r * 16 + g[:, None]) * 96 + j[None, :]
    live = j[None, :] < 96
    h = tl.load(Y + off, live, 0.).to(tl.float32)
    m = tl.load(V + off, live, 0.).to(tl.float32)
    _, ratio, _ = _orthogonal(h, m)
    i = r * 49 + g
    a = r * 49 + 48
    sb, se, sl, sa = tl.load(S), tl.load(S + 1), tl.load(S + 2), tl.load(S + 3)
    if not BWD:
        beta = tl.sigmoid(tl.load(Z + i) * sb + tl.load(Bias + g))
        eta = tl.sigmoid(tl.load(Z + i + 16) * se + tl.load(Bias + 16 + g))
        fraction = tl.sigmoid(tl.load(Z + i + 32) * sl + tl.load(Bias + 32 + g))
        if COUPLED:
            beta = tl.maximum(beta, 2.3509887e-38)
            lam = beta * tl.minimum(fraction, 0.9999999403953552)
        else:
            lam = fraction
        alpha = 2. * tl.sigmoid(tl.load(Z + a) * sa + tl.load(Bias + 48))
        tl.store(C + i, beta)
        tl.store(C + i + 16, eta)
        tl.store(C + i + 32, lam)
        tl.store(C + a, alpha)
        u = h - (lam * ratio)[:, None] * m
        sq = tl.sum(u * u) / 1536
        iq = tl.rsqrt(tl.maximum(sq, 1.e-12))
        tl.store(Stats + r * 4 + 3, tl.where(sq >= 1.e-12, iq, -iq))
        tl.store(Q + off, u * iq, live)
    else:
        beta = tl.load(C + i)
        eta = tl.load(C + i + 16)
        lam = tl.load(C + i + 32)
        alpha = tl.load(C + a)
        inv = tl.load(Stats + r * 4 + 3)
        q = (h - (lam * ratio)[:, None] * m) * tl.abs(inv)
        dq = tl.load(DQ + off, live, 0.).to(tl.float32)
        du = tl.abs(inv) * (dq - tl.where(inv > 0., q * (tl.sum(q * dq) / 1536), 0.))
        dl = tl.load(DC + i + 32) - ratio * tl.sum(du * m, 1)
        db = tl.load(DC + i) * beta
        de = tl.load(DC + i + 16) * eta * (1. - eta)
        if COUPLED:
            db = db + dl * lam
            dl = dl * lam * (1. - lam / beta)
        else:
            dl = dl * lam * (1. - lam)
        db *= 1. - beta
        da = tl.load(DC + a) * alpha * (1. - .5 * alpha)
        tl.store(DZ + i, db)
        tl.store(DZ + i + 16, de)
        tl.store(DZ + i + 32, dl)
        tl.store(DZ + a, da)
        tl.store(G + i, sb * db)
        tl.store(G + i + 16, se * de)
        tl.store(G + i + 32, sl * dl)
        tl.store(G + a, sa * da)


@triton.jit
def _backward(Y, V, Stats, DX, DQ, C, AH, AM, M, F, Q0, Prev, DH, DM, DF, DQ0, DP, K: tl.constexpr, P: tl.constexpr):
    r = tl.program_id(0)
    g = tl.arange(0, 16)
    j = tl.arange(0, 128)
    off = (r * 16 + g[:, None]) * 96 + j[None, :]
    live = j[None, :] < 96
    h = tl.load(Y + off, live, 0.).to(tl.float32)
    m = tl.load(V + off, live, 0.).to(tl.float32)
    ih = tl.load(Stats + 4 * r)
    im = tl.load(Stats + 4 * r + 2)
    dx = tl.load(DX + off, live, 0.)
    a, b = h * ih, m * im
    dh = ih * (dx - a * (tl.sum(a * dx) / 1536))
    if K == 16:
        # DQ is already the adjoint before the terminal RMSNorm.
        dr = tl.load(DQ + off, live, 0.)
        mu = tl.load(C + r * 16 + g)
        inv = tl.load(Stats + 4 * r + 1)
        x = h * tl.abs(inv)
        dh += tl.abs(inv) * (dr - tl.where(inv > 0., x * (tl.sum(x * dr) / 1536), 0.))
        db = dx + mu[:, None] * dr
        dm = im * (db - b * (tl.sum(b * db) / 1536))
    else:
        dm = im * (dx - b * (tl.sum(b * dx) / 1536))
        perp_h, ratio, den = _orthogonal(h, m)
        strength = tl.load(C + r * K + 32 + g)[:, None] if K == 49 else 1.
        u = h - strength * ratio[:, None] * m if K == 49 else perp_h
        inv = tl.load(Stats + 4 * r + 3)
        q = u * tl.abs(inv)
        dq = tl.load(DQ + off, live, 0.).to(tl.float32)
        du = tl.abs(inv) * (dq - tl.where(inv > 0., q * (tl.sum(q * dq) / 1536), 0.))
        # d(h - proj_m h) pulls back through both the vector and its direction.
        dot = tl.sum(du * m, 1) / den
        perp = du - dot[:, None] * m
        dh += du - strength * dot[:, None] * m
        dm -= strength * (ratio[:, None] * perp + dot[:, None] * perp_h)
    if AH is not None:
        dh = _bf(dh) + tl.load(AH + off, live, 0.).to(tl.float32)
    if AM is not None:
        dm = _bf(dm) + tl.load(AM + off, live, 0.).to(tl.float32)
    dh, dm = _bf(dh), _bf(dm)
    tl.store(DH + off, dh, live)
    if F is None:
        tl.store(DM + off, dm, live)
    else:
        old = tl.load(M + off, live, 0.).to(tl.float32)
        q0 = tl.load(Q0 + off, live, 0.).to(tl.float32)
        f = tl.load(F + off, live, 0.).to(tl.float32)
        beta = tl.load(Prev + r * P + g)
        eta = tl.load(Prev + r * P + 16 + g)
        alpha = tl.load(Prev + r * P + P - 1)
        tl.store(DM + off, beta[:, None] * dm, live)
        tl.store(DF + off, alpha * dh, live)
        tl.store(DQ0 + off, eta[:, None] * dm, live)
        tl.store(DP + r * P + g, tl.sum(old * dm, 1))
        tl.store(DP + r * P + 16 + g, tl.sum(q0 * dm, 1))
        if P == 49:
            # The read, not the write, consumes lambda. Its adjoint enters in _soft_read.
            tl.store(DP + r * P + 32 + g, 0.)
        tl.store(DP + r * P + P - 1, tl.sum(f * dh))


class DeltaBoundary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, m, force, q0, prev, w, bias, scales, coupled=True):
        ctx.coupled = coupled
        ctx.set_materialize_grads(False)
        h, m = h.contiguous(), m.contiguous()
        k, d = w.shape
        n = h.numel() // d
        p = prev.size(-1) if prev is not None else 0
        y, v = (h, m) if force is None else (torch.empty_like(h), torch.empty_like(m))
        q = torch.empty_like(h)
        c = w.new_empty((*h.shape[:-1], k))
        stats = w.new_empty(n, 4)
        z = w.new_empty(n, k)
        pair = h.new_empty(2 * k, d)
        _split[(k * 3,)](w, pair, k * d)
        _prepare[(n,)](h, m, force, q0, prev, y, v, q, stats, GATE_EPS, TAU**2, k, p, num_warps=4)
        _project[(triton.cdiv(n, 64),)](y, v, stats, None, pair, z, n, k, 64, 64, num_warps=4, num_stages=3)
        if k == 16:
            _read[(n,)](y, v, None, None, z, bias, scales, None, q, c, stats, 0, k, GATE_EPS, TAU**2,
                        SUMMED=True, num_warps=4)
        elif k == 49:
            _soft_read[(n,)](y, v, stats, z, bias, scales, c, q, None, None, None, None, False,
                             coupled, num_warps=4)
        else:
            _controls[(triton.cdiv(n * 33, 512),)](z, bias, scales, c, None, None, None, n, False)
        ctx.save_for_backward(y, v, m if force is not None else None, force, q0, prev, w, pair, scales, c, stats)
        return y, v, q, c

    @staticmethod
    def backward(ctx, ah, am, dq, dc):
        y, v, m, force, q0, prev, w, pair, scales, c, stats = ctx.saved_tensors
        k, d = w.shape
        n = y.numel() // d
        p = prev.size(-1) if prev is not None else 0
        dh, dm = torch.empty_like(y), torch.empty_like(v)
        df, dq0, dp = (torch.empty_like(x) if x is not None else None for x in (force, q0, prev))
        dq = torch.zeros_like(y) if dq is None else dq.contiguous()
        dc = dc.contiguous() if dc is not None else None
        dz, g = torch.empty_like(c), torch.empty_like(c)
        if k == 16:
            dr = y.new_empty(y.shape, dtype=torch.float32)
            _adjoint[(n,)](y, v, c, scales, None, stats, dq, dc, None, None, None, None, None, None,
                           dr, None, dz, g, 0, k, SUMMED=True, num_warps=2)
        else:
            dr = dq
            if dc is None:
                dc = torch.zeros_like(c)
            if k == 49:
                _soft_read[(n,)](y, v, stats, None, None, scales, c, None, dq, dc, dz, g, True,
                                 ctx.coupled, num_warps=4)
            else:
                _controls[(triton.cdiv(n * 33, 512),)](None, None, scales, c, dc, dz, g, n, True)
        dx = y.new_empty(y.shape, dtype=torch.float32)
        _grad_input[(12, triton.cdiv(n, 64))](g, pair, dx, v, stats, None, n, k, num_warps=4)
        _backward[(n,)](y, v, stats, dx, dr, c, ah, am, m, force, q0, prev, dh, dm, df, dq0, dp,
                        k, p, num_warps=4)
        splits = triton.cdiv(n, 512)
        parts = w.new_empty(splits, k, d)
        _grad_w[(12, splits)](y, v, stats, None, dz, parts, n, k, 32, num_warps=4, num_stages=3)
        dw, ds = torch.empty_like(w), w.new_empty(k, 12)
        _finish[(k, 12)](parts, w, scales, dw, ds, splits, k, triton.next_power_of_2(splits), num_warps=4)
        grad_scales = torch.stack([part.sum() for part in ds.split(16)])
        return dh, dm, df, dq0, dp, dw, dz.sum(0), grad_scales, None
