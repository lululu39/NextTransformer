"""Fused velocity write, signed lookahead and full-width normalization.

Each boundary consumes the previous branch output and prepares the next site.
The head is the same operation with only the signed gate rows.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from flash_residuals.ops.common._primitives import _bf
from nexttransformer.methods.velres_dual_g16.kernels import _split
from nexttransformer.methods.memres_g16_momentum import GATE_EPS
from . import TAU


@triton.jit
def _add_project(H, U, Prev, W, Y, Z, N, P: tl.constexpr, K: tl.constexpr, R: tl.constexpr, D: tl.constexpr):
    # A single CTA owns all gate columns, so each rounded position is stored once.
    r = tl.program_id(0) * R + tl.arange(0, R)
    B: tl.constexpr = 64 if K >= 48 else 16
    k = tl.arange(0, B)
    acc = tl.full((R, B), 0., tl.float32)
    if P == 49:
        alpha = tl.load(Prev + r * P + 48, r < N, 0.)
    for s in range(0, 1536, D):
        col = s + tl.arange(0, D)
        off = r[:, None] * 1536 + col[None, :]
        valid = r[:, None] < N
        h = tl.load(H + off, valid, 0.)
        if U is not None:
            u = tl.load(U + off, valid, 0.).to(tl.float32)
            if P == 49:
                u = alpha[:, None] * u
            h = (h.to(tl.float32) + u).to(tl.bfloat16)
            tl.store(Y + off, h, valid)
        p = W + k[:, None] * 1536 + col[None, :]
        hi = tl.load(p, k[:, None] < K, 0.)
        lo = tl.load(p + K * 1536, k[:, None] < K, 0.)
        acc = tl.dot(h, tl.trans(hi), acc)
        acc = tl.dot(h, tl.trans(lo), acc)
    tl.store(Z + r[:, None] * K + k[None, :], acc, (r[:, None] < N) & (k[None, :] < K))


@triton.jit
def _read(Y, V, U, Prev, Z, Bias, S, M, Q, C, Stats, P: tl.constexpr, K: tl.constexpr, EPS: tl.constexpr, T2: tl.constexpr):
    r = tl.program_id(0)
    g = tl.arange(0, 16)
    j = tl.arange(0, 128)
    off = (r * 16 + g[:, None]) * 96 + j[None, :]
    live = j[None, :] < 96
    h = tl.load(Y + off, live, 0.).to(tl.float32)
    v = tl.load(V + off, live, 0.).to(tl.float32)
    if U is not None:
        beta = tl.load(Prev + r * P + 16 + g)
        eta = tl.load(Prev + r * P + 32 + g)
        u = tl.load(U + off, live, 0.).to(tl.float32)
        if P == 49:
            u *= tl.load(Prev + r * P + 48)
        v = _bf(tl.fma(beta[:, None], v, eta[:, None] * u))
        tl.store(M + off, v, live)
    h2 = tl.sum(h * h) / 1536
    inv = tl.rsqrt(h2 + EPS)
    ih = tl.rsqrt(tl.maximum(h2, 1.e-12))
    iv = tl.rsqrt(tl.sum(v * v) / 1536 + T2)
    for a in tl.static_range(K // 16):
        i = a * 16 + g
        z = tl.load(Z + r * K + i)
        raw = (z * inv) * tl.load(S + a) + tl.load(Bias + i)
        if a == 0:
            mu = 2. * libdevice.tanh(.5 * raw)
            tl.store(C + r * K + i, mu)
        else:
            tl.store(C + r * K + i, tl.sigmoid(raw))
    if K == 49:
        z_step = tl.load(Z + r * K + 48) * inv
        logit = z_step * tl.load(S + 3) + tl.load(Bias + 48)
        tl.store(C + r * K + 48, 2. * tl.sigmoid(logit))
    raw_q = h * ih + mu[:, None] * (v * iv)
    sq = tl.sum(raw_q * raw_q) / 1536
    iq = tl.rsqrt(tl.maximum(sq, 1.e-12))
    tl.store(Q + off, raw_q * iq, live)
    # Store the two clamp masks in the signs of their inverse norms.
    tl.store(Stats + r * 4, inv)
    tl.store(Stats + r * 4 + 1, tl.where(h2 >= 1.e-12, ih, -ih))
    tl.store(Stats + r * 4 + 2, iv)
    tl.store(Stats + r * 4 + 3, tl.where(sq >= 1.e-12, iq, -iq))


@triton.jit
def _adjoint(Y, M, C, S, Z, Stats, DQ, DC, AM, PrevV, U, Prev, DV, DP, DH0, DM, DZ, G,
             P: tl.constexpr, K: tl.constexpr):
    r = tl.program_id(0)
    g = tl.arange(0, 16)
    j = tl.arange(0, 128)
    off = (r * 16 + g[:, None]) * 96 + j[None, :]
    live = j[None, :] < 96
    ih_raw = tl.load(Stats + r * 4 + 1)
    iv = tl.load(Stats + r * 4 + 2)
    iq_raw = tl.load(Stats + r * 4 + 3)
    inv = tl.load(Stats + r * 4)
    h = tl.load(Y + off, live, 0.).to(tl.float32)
    v = tl.load(M + off, live, 0.).to(tl.float32)
    x, y = h * tl.abs(ih_raw), v * iv
    mu = tl.load(C + r * K + g)
    q = (x + mu[:, None] * y) * tl.abs(iq_raw)
    dq = tl.load(DQ + off, live, 0.).to(tl.float32)
    dr = tl.abs(iq_raw) * (dq - tl.where(iq_raw > 0., q * (tl.sum(q * dq) / 1536), 0.))
    dh = tl.abs(ih_raw) * (dr - tl.where(ih_raw > 0., x * (tl.sum(x * dr) / 1536), 0.))
    # mu varies inside the RMS reduction, so scale the gradient before reducing.
    dy = mu[:, None] * dr
    dm = iv * (dy - y * (tl.sum(y * dy) / 1536))
    if AM is not None:
        dm = _bf(dm) + tl.load(AM + off, live, 0.).to(tl.float32)
    dm = _bf(dm)
    if U is None:
        tl.store(DV + off, dm, live)
    else:
        u = tl.load(U + off, live, 0.).to(tl.float32)
        if P == 49:
            u *= tl.load(Prev + r * P + 48)
        if PrevV is not None:
            beta = tl.load(Prev + r * P + 16 + g)
            old_v = tl.load(PrevV + off, live, 0.).to(tl.float32)
            tl.store(DV + off, beta[:, None] * dm, live)
            tl.store(DP + r * P + 16 + g, tl.sum(dm * old_v, 1))
        tl.store(DM + off, dm, live)
        tl.store(DP + r * P + g, 0.)
        tl.store(DP + r * P + 32 + g, tl.sum(dm * u, 1))

    # x_gate dot (dlogit @ W) = dlogit dot (W @ x_gate). This lets the
    # matmul epilogue finish both residual derivatives without a D-wide dlogit @ W buffer.
    radial = 0.
    for a in tl.static_range(K // 16):
        i = a * 16 + g
        dc = tl.load(DC + r * K + i) if DC is not None else tl.full((16,), 0., tl.float32)
        if a == 0:
            dz = (tl.sum(dr * y, 1) + dc) * (1. - .25 * mu * mu)
        else:
            gate = tl.load(C + r * K + i)
            dz = dc * gate * (1. - gate)
        dl = dz * tl.load(S + a)
        z = tl.load(Z + r * K + i)
        radial += tl.sum(z * dl, 0)
        tl.store(DZ + r * K + i, dz)
        tl.store(G + r * K + i, dl * inv)
    if K == 49:
        i_step = r * K + 48
        a_step = tl.load(C + i_step)
        dz_step = tl.load(DC + i_step) * a_step * (1. - .5 * a_step) if DC is not None else 0.
        dl_step = dz_step * tl.load(S + 3)
        radial += tl.load(Z + i_step) * dl_step
        tl.store(DZ + i_step, dz_step)
        tl.store(G + i_step, dl_step * inv)
    tl.store(DH0 + off, dh - h * ((radial / 1536) * inv * inv * inv), live)


@triton.jit
def _history(Delta, PrevV, U, Prev, M):
    r = tl.program_id(0)
    g = tl.arange(0, 16)
    j = tl.arange(0, 128)
    off = (r * 16 + g[:, None]) * 96 + j[None, :]
    live = j[None, :] < 96
    v = tl.load(PrevV + off, live, 0.).to(tl.float32)
    f = tl.load(U + off, live, 0.).to(tl.float32)
    beta = tl.load(Prev + r * 49 + 16 + g)
    eta = tl.load(Prev + r * 49 + 32 + g)
    alpha = tl.load(Prev + r * 49 + 48)
    rot = tl.load(Delta + g[:, None] * 16 + g[None, :]).to(tl.bfloat16)
    history = (beta[:, None] * v).to(tl.bfloat16)
    # Preserve the original FMA and apply the BF16 correction to history alone.
    base = tl.fma(beta[:, None], v, eta[:, None] * (alpha * f))
    tl.store(M + off, base + tl.dot(rot, history, out_dtype=tl.float32), live)


@triton.jit
def _history_vjp(Delta, PrevV, DM, Prev, DV, DP, DDelta):
    r = tl.program_id(0)
    g = tl.arange(0, 16)
    j = tl.arange(0, 128)
    off = (r * 16 + g[:, None]) * 96 + j[None, :]
    live = j[None, :] < 96
    beta = tl.load(Prev + r * 49 + 16 + g)
    v = tl.load(PrevV + off, live, 0.).to(tl.float32)
    dm = tl.load(DM + off, live, 0.)
    ij = g[:, None] * 16 + g[None, :]
    rot = tl.load(Delta + ij).to(tl.bfloat16)
    history = (beta[:, None] * v).to(tl.bfloat16)
    dkept = dm.to(tl.float32) + tl.dot(tl.trans(rot), dm, out_dtype=tl.float32)
    drot = tl.dot(dm, tl.trans(history), out_dtype=tl.float32)
    tl.store(DDelta + r * 256 + ij, drot)
    tl.store(DV + off, beta[:, None] * dkept, live)
    tl.store(DP + r * 49 + 16 + g, tl.sum(dkept * v, 1))


@triton.jit
def _propagate(G, W, DH0, AH, DM, Prev, DH, DU, U, DA, N, P: tl.constexpr, K: tl.constexpr, R: tl.constexpr, D: tl.constexpr):
    r = tl.program_id(1) * R + tl.arange(0, R)
    col = tl.program_id(0) * D + tl.arange(0, D)
    k = tl.arange(0, 64 if K >= 48 else 16)
    z = tl.load(G + r[:, None] * K + k[None, :], (r[:, None] < N) & (k[None, :] < K), 0.)
    hi = z.to(tl.bfloat16)
    lo = (z - hi.to(tl.float32)).to(tl.bfloat16)
    p = W + k[:, None] * 1536 + col[None, :]
    a = tl.load(p, k[:, None] < K, 0.)
    b = tl.load(p + K * 1536, k[:, None] < K, 0.)
    grad = tl.dot(hi, a, tl.dot(lo, a, tl.dot(hi, b)))
    off = r[:, None] * 1536 + col[None, :]
    mask = r[:, None] < N
    grad += tl.load(DH0 + off, mask, 0.)
    if AH is not None:
        grad = _bf(grad) + tl.load(AH + off, mask, 0.).to(tl.float32)
    grad = _bf(grad)
    tl.store(DH + off, grad, mask)
    if DU is not None:
        dm = tl.load(DM + off, mask, 0.).to(tl.float32)
        # A 64-column tile spans at most two of the 96-channel groups.
        base = tl.program_id(0) * D // 96
        eta0 = tl.load(Prev + r * P + 32 + base, r < N, 0.)
        eta1 = tl.load(Prev + r * P + 33 + base, (r < N) & (base < 15), 0.)
        eta = tl.where(col[None, :] >= 96 * (base + 1), eta1[:, None], eta0[:, None])
        displacement_grad = grad + eta * dm
        if P == 49:
            # The scalar step receives both the position and velocity contributions.
            f = tl.load(U + off, mask, 0.).to(tl.float32)
            da = tl.sum(displacement_grad * f, 1)
            tl.store(DA + r * 24 + tl.program_id(0), da, r < N)
            alpha = tl.load(Prev + r * P + 48, r < N, 0.)
            displacement_grad *= alpha[:, None]
        tl.store(DU + off, displacement_grad, mask)


@triton.jit
def _step_grad(DA, DP, N):
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    col = tl.arange(0, 32)
    tile = tl.load(DA + row[:, None] * 24 + col[None, :], (row[:, None] < N) & (col[None, :] < 24), 0.)
    tl.store(DP + row * 49 + 48, tl.sum(tile, 1), row < N)


@triton.jit
def _partials(H, DZ, Stats, DW, N, K: tl.constexpr, R: tl.constexpr, D: tl.constexpr):
    d = tl.program_id(0) * D + tl.arange(0, D)
    B: tl.constexpr = 64 if K >= 48 else 16
    k = tl.arange(0, B)
    acc = tl.full((B, D), 0., tl.float32)
    for n in range(0, 512, R):
        r = tl.program_id(1) * 512 + n + tl.arange(0, R)
        h = tl.load(H + r[:, None] * 1536 + d[None, :], r[:, None] < N, 0.)
        inv = tl.load(Stats + 4 * r, r < N, 0.)
        z = tl.load(DZ + r[:, None] * K + k[None, :], (r[:, None] < N) & (k[None, :] < K), 0.)
        z *= inv[:, None]
        hi = z.to(tl.bfloat16)
        lo = (z - hi.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(tl.trans(hi), h, acc)
        acc = tl.dot(tl.trans(lo), h, acc)
    tl.store(DW + (tl.program_id(1) * K + k[:, None]) * 1536 + d[None, :], acc, k[:, None] < K)


@triton.jit
def _finish(Partial, W, S, DW, DS, NS, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * 128 + tl.arange(0, 128)
    tile = tl.arange(0, BLOCK)
    i = row * 1536 + col
    g = tl.sum(tl.load(Partial + tile[:, None] * (K * 1536) + i[None, :], tile[:, None] < NS, 0.), 0)
    tl.store(DW + i, g * tl.load(S + row // 16))
    tl.store(DS + row * 12 + tl.program_id(1), tl.sum(g * tl.load(W + i), 0))


class Boundary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, v, u, prev, w, bias, scales, delta=None):
        ctx.set_materialize_grads(False)
        k, d = w.shape
        n = h.numel() // d
        p = prev.size(-1) if prev is not None else 0
        v = v.contiguous()
        u = u.contiguous() if u is not None else None
        h = h.contiguous()
        y = h if u is None else torch.empty_like(h)
        m = v if u is None else torch.empty_like(v)
        pair = h.new_empty((2 * k, d))
        _split[(k * 3,)](w, pair, k * d)
        z = h.new_empty((n, k), dtype=torch.float32)
        _add_project[(triton.cdiv(n, 64),)](h, u, prev, pair, y, z, n, p, k, 64, 64, num_warps=4, num_stages=3)
        q = torch.empty_like(y)
        c = z.new_empty((*h.shape[:-1], k))
        stats = z.new_empty((n, 4))
        # Keep the same RMS reduction layout at identity. Fusing its reductions
        # into the tensor-core tile changes the rounding of the signed read.
        read_v, update = v, u
        if delta is not None:
            _history[(n,)](delta, v, u, prev, m, num_warps=4)
            read_v, update = m, None
        _read[(n,)](y, read_v, update, prev, z, bias, scales, m, q, c, stats, p, k,
                    GATE_EPS, TAU**2, num_warps=4)
        ctx.save_for_backward(y, m, u, prev, v if u is not None else None, w, pair, scales, c, stats, z, delta)
        return y, m, q, c

    @staticmethod
    def backward(ctx, ah, av, dq, dc):
        y, m, u, prev, old_v, w, pair, scales, c, stats, z, delta = ctx.saved_tensors
        n, k = stats.size(0), w.size(0)
        p = prev.size(-1) if prev is not None else 0
        dh = torch.empty_like(y)
        dv = torch.empty_like(m)
        du, dp, dm = (torch.empty_like(t) if t is not None else None for t in (u, prev, old_v))
        dh0 = torch.empty_like(y, dtype=torch.float32)
        dz, g = (z.new_empty((n, k)) for _ in range(2))
        dq = dq.contiguous() if dq is not None else torch.zeros_like(y)
        dc = dc.contiguous() if dc is not None else None
        ah = ah.contiguous() if ah is not None else None
        av = av.contiguous() if av is not None else None
        direct_v = old_v if delta is None else None
        _adjoint[(n,)](y, m, c, scales, z, stats, dq, dc, av, direct_v, u, prev, dv, dp, dh0, dm, dz, g, p, k,
                       num_warps=2)
        parts = None
        if delta is not None:
            # One warp per token. Keep this product separate from the register-heavy
            # norm backward. Only d_beta and d_old_v use the rotated gradient.
            parts = delta.new_empty(n, 16, 16)
            _history_vjp[(n,)](delta, old_v, dm, prev, dv, dp, parts, num_warps=1)
        da = z.new_empty((n, 24)) if p == 49 else None
        _propagate[(24, triton.cdiv(n, 64))](g, pair, dh0, ah, dm, prev, dh, du, u, da,
                                            n, p, k, 64, 64, num_warps=4)
        if p == 49:
            _step_grad[(triton.cdiv(n, 32),)](da, dp, n)
        splits = triton.cdiv(n, 512)
        partial = z.new_empty((splits, k, 1536))
        _partials[(12, splits)](y, dz, stats, partial, n, k, 32, 128, num_warps=4, num_stages=3)
        dw = torch.empty_like(w)
        temp = z.new_empty((k, 12))
        _finish[(k, 12)](partial, w, scales, dw, temp, splits, k, triton.next_power_of_2(splits), num_warps=4)
        ds = temp[:k // 16 * 16].view(k // 16, -1).sum(1)
        if k == 49:
            ds = torch.cat((ds, temp[48:].sum(1)))
        return dh, dv, du, dp, dw, dz.sum(0), ds, parts.sum(0) if parts is not None else None
