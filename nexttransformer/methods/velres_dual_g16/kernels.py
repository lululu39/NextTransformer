"""BF16 state boundaries, FP32 reductions and paired BF16 projection limbs."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from flash_residuals.ops.common._primitives import _bf


@triton.jit
def _split(X, Y, N: tl.constexpr):
    i = tl.program_id(0) * 512 + tl.arange(0, 512)
    x = tl.load(X + i).to(tl.float32)
    hi = x.to(tl.bfloat16)
    tl.store(Y + i, hi)
    tl.store(Y + i + N, x - hi.to(tl.float32))


@triton.jit
def _displacement(v, f, c):
    perp = tl.load(c + 1)
    diff = tl.load(c + 2) - perp
    v2 = tl.sum(v * v) / 1536
    den = tl.maximum(v2, 1.e-12)
    along = (tl.sum(f * v) / 1536) / den
    return perp * f + (diff * along) * v, perp, diff, along, den, v2


@triton.jit
def _forward(H, V, F, C, Y, U, W, S, Mu, Steps, Q, CN, Stats):
    # Each program owns one token. Keep the new position and velocity on chip
    # for the next signed read, with the same BF16 rounding as separate calls.
    r = tl.program_id(0)
    g = tl.arange(0, 16)
    j = tl.arange(0, 128)
    i = g[:, None] * 96 + j[None, :]
    off = r * 1536 + i
    mask = j[None, :] < 96
    h = tl.load(H + off, mask, 0.).to(tl.float32)
    v = tl.load(V + off, mask, 0.).to(tl.float32)
    if F is not None:
        f = tl.load(F + off, mask, 0.).to(tl.float32)
        c = C + r * 35
        beta = tl.load(c + 3 + g)
        alpha = tl.load(c + 19 + g)
        step, _, _, _, _, _ = _displacement(v, f, c)
        h = _bf(h + step)
        v = _bf(tl.fma(beta[:, None], v, alpha[:, None] * step))
        tl.store(Y + off, h, mask)
        tl.store(U + off, v, mask)
    if W is not None:
        h2, v2 = tl.sum(h * h), tl.sum(v * v)
        inv = tl.rsqrt(h2 / 1536 + 1.e-6)
        ih = tl.rsqrt(tl.maximum(h2 / 1536, 1.e-12))
        iv = tl.rsqrt(v2 / 1536 + .0025)
        for k in tl.static_range(3):
            w = tl.load(W + k * 1536 + i, mask, 0.).to(tl.float32)
            z = tl.sum(h * w) * inv
            if k == 0:
                mu = 2. * libdevice.tanh(.5 * (z * tl.load(S) + tl.load(Mu)))
                tl.store(CN + r * 35, mu)
            else:
                step = 2. * tl.sigmoid(z * tl.load(S + 1) + tl.load(Steps + k - 1))
                tl.store(CN + r * 35 + k, step)
        raw = h * ih + mu * (v * iv)
        r2 = tl.sum(raw * raw) / 1536
        ri = tl.rsqrt(tl.maximum(r2, 1.e-12))
        tl.store(Q + off, raw * ri, mask)
        tl.store(Stats + 4 * r, inv)
        tl.store(Stats + 4 * r + 1, tl.where(h2 / 1536 >= 1.e-12, ih, -ih))
        tl.store(Stats + 4 * r + 2, iv)
        tl.store(Stats + 4 * r + 3, tl.where(r2 >= 1.e-12, ri, -ri))


@triton.jit
def _gates(Z, S, Bias, Stats, C, N):
    r = tl.program_id(0) * 16 + tl.arange(0, 16)
    j = tl.arange(0, 32)
    i = r[:, None] * 64 + j[None, :]
    z = tl.load(Z + i, r[:, None] < N, 0.) + tl.load(Z + i + 32, r[:, None] < N, 0.)
    inv = tl.load(Stats + r * 4, r < N, 0.)
    scale = tl.load(S + 2 + j // 16)
    gate = tl.sigmoid((z * inv[:, None]) * scale[None, :] + tl.load(Bias + j)[None, :])
    tl.store(C + r[:, None] * 35 + 3 + j[None, :], gate, r[:, None] < N)


@triton.jit
def _backward(H, V, W, S, C, Stats, DQ, DC, AH, AV, DG, DH, DVM, DZ, PrevV, F, CC, DF, DCC):
    r = tl.program_id(0)
    group = tl.arange(0, 16)
    j = tl.arange(0, 128)
    i = group[:, None] * 96 + j[None, :]
    off = r * 1536 + i
    live = j[None, :] < 96
    if W is not None:
        h = tl.load(H + off, live, 0.).to(tl.float32)
        v = tl.load(V + off, live, 0.).to(tl.float32)
        dq = tl.load(DQ + off, live, 0.).to(tl.float32)
        inv = tl.load(Stats + 4 * r)
        ih_raw = tl.load(Stats + 4 * r + 1)
        ih = tl.abs(ih_raw)
        iv = tl.load(Stats + 4 * r + 2)
        ri_raw = tl.load(Stats + 4 * r + 3)
        ri = tl.abs(ri_raw)
        mu = tl.load(C + r * 35)
        x, y = h * ih, v * iv
        q = (x + mu * y) * ri
        grad = ri * (dq - tl.where(ri_raw > 0., q * (tl.sum(dq * q) / 1536), 0.))
        dmu = tl.sum(grad * y)
        dh = ih * (grad - x * tl.where(ih_raw > 0., tl.sum(grad * x) / 1536, 0.))
        dv = (mu * iv) * (grad - y * (dmu / 1536))
        dv = _bf(dv) + tl.load(AV + off, live, 0.).to(tl.float32)

        dg = tl.load(DG + off, live, 0.).to(tl.float32)
        for k in tl.static_range(3):
            g = tl.load(DC + r * 35 + k)
            if k == 0:
                g = (g + dmu) * (1. - .25 * mu * mu)
                scale = tl.load(S)
            else:
                s = tl.load(C + r * 35 + k)
                g *= s * (1. - .5 * s)
                scale = tl.load(S + 1)
            tl.store(DZ + r * 35 + k, g)
            dg += (g * scale) * tl.load(W + k * 1536 + i, live, 0.).to(tl.float32)
        xg = h * inv
        dh += inv * (dg - xg * (tl.sum(dg * xg) / 1536))
        dh = _bf(dh) + tl.load(AH + off, live, 0.).to(tl.float32)
        dy = _bf(dh)
        du = _bf(dv)
    else:
        dy = tl.load(AH + off, live, 0.).to(tl.float32)
        du = tl.load(AV + off, live, 0.).to(tl.float32)
    tl.store(DH + off, dy, live)
    if F is None:
        tl.store(DVM + off, du, live)
    else:
        v = tl.load(PrevV + off, live, 0.).to(tl.float32)
        f = tl.load(F + off, live, 0.).to(tl.float32)
        c = CC + r * 35
        beta = tl.load(c + 3 + group)
        alpha = tl.load(c + 19 + group)
        step, a, diff, along, den, v2 = _displacement(v, f, c)
        ds = dy + alpha[:, None] * du
        sv = tl.sum(ds * v)
        sf = tl.sum(ds * f)
        coeff = diff * (sv / 1536) / den
        df = a * ds + coeff * v
        dv = beta[:, None] * du + (diff * along) * ds + coeff * (
            f - tl.where(v2 >= 1.e-12, 2. * along * v, 0.))
        tl.store(DF + off, df, live)
        tl.store(DVM + off, dv, live)
        dc = DCC + r * 35
        tl.store(dc, 0.)
        tl.store(dc + 1, sf - along * sv)
        tl.store(dc + 2, along * sv)
        tl.store(dc + 3 + group, tl.sum(du * v, 1))
        tl.store(dc + 19 + group, tl.sum(du * step, 1))


@triton.jit
def _gate_grad(C, DC, S, DZ, G, N):
    r = tl.program_id(0) * 16 + tl.arange(0, 16)
    j = tl.arange(0, 32)
    p = r[:, None] * 35 + 3 + j[None, :]
    a = tl.load(C + p, r[:, None] < N, 0.)
    g = tl.load(DC + p, r[:, None] < N, 0.) * a * (1. - a)
    tl.store(DZ + p, g, r[:, None] < N)
    g *= tl.load(S + 2 + j // 16)[None, :]
    tl.store(G + r[:, None] * 32 + j[None, :], g, r[:, None] < N)


@triton.jit
def _propagate(G, W, DG, N, R: tl.constexpr, D: tl.constexpr):
    r = tl.program_id(0) * R + tl.arange(0, R)
    d = tl.program_id(1) * D + tl.arange(0, D)
    k = tl.arange(0, 32)
    z = tl.load(G + r[:, None] * 32 + k[None, :], r[:, None] < N, 0.)
    hi = z.to(tl.bfloat16)
    lo = (z - hi.to(tl.float32)).to(tl.bfloat16)
    p = W + k[:, None] * 1536 + d[None, :]
    a, b = tl.load(p), tl.load(p + 32 * 1536)
    out = tl.dot(hi, a, tl.dot(lo, a, tl.dot(hi, b)))
    tl.store(DG + r[:, None] * 1536 + d[None, :], out, r[:, None] < N)


@triton.jit
def _weight_grad(H, DZ, Stats, DW, N, R: tl.constexpr, D: tl.constexpr):
    d = tl.program_id(0) * D + tl.arange(0, D)
    k = tl.arange(0, 64)
    acc = tl.full((64, D), 0., tl.float32)
    for n in range(0, 512, R):
        r = tl.program_id(1) * 512 + n + tl.arange(0, R)
        h = tl.load(H + r[:, None] * 1536 + d[None, :], r[:, None] < N, 0.)
        inv = tl.load(Stats + 4 * r, r < N, 0.)
        z = tl.load(DZ + r[:, None] * 35 + k[None, :], (r[:, None] < N) & (k[None, :] < 35), 0.)
        z *= inv[:, None]
        hi = z.to(tl.bfloat16)
        lo = (z - hi.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(tl.trans(hi), h, acc)
        acc = tl.dot(tl.trans(lo), h, acc)
    tl.store(DW + (tl.program_id(1) * 35 + k[:, None]) * 1536 + d[None, :], acc, k[:, None] < 35)


@triton.jit
def _finish(Partial, W, Scale, DW, DS, NS, BLOCK: tl.constexpr):
    # Reduce the weight tiles, apply the learned scales and form their derivatives.
    row = tl.program_id(0)
    col = tl.program_id(1) * 128 + tl.arange(0, 128)
    tile = tl.arange(0, BLOCK)
    i = row * 1536 + col
    g = tl.sum(tl.load(Partial + tile[:, None] * (35 * 1536) + i[None, :], tile[:, None] < NS, 0.), 0)
    slot = tl.where(row == 0, 0, tl.where(row < 3, 1, 2 + (row - 3) // 16))
    tl.store(DW + i, g * tl.load(Scale + slot))
    tl.store(DS + row * 12 + tl.program_id(1), tl.sum(g * tl.load(W + i), 0))


@triton.jit
def _reduce_scale(DS, Scale):
    r = tl.program_id(0)
    k = tl.arange(0, 256)
    start = tl.where(r == 0, 0, tl.where(r == 1, 12, 36 + (r - 2) * 192))
    size = tl.where(r == 0, 12, tl.where(r == 1, 24, 192))
    tl.store(Scale + r, tl.sum(tl.load(DS + start + k, k < size, 0.), 0))


class Boundary(torch.autograd.Function):
    """Write one displacement and prepare the next branch's normalized input.

    F=None at the embedding. W=None before the unmodified terminal site.
    Only 35 FP32 controls and four inverse norms per token need to be saved
    in addition to the existing states, weights and branch output.
    """

    @staticmethod
    def forward(ctx, h, v, f, prev, w, s, mu, steps, bias):
        h, v = h.contiguous(), v.contiguous()
        n = h.numel() // 1536
        y, u = (torch.empty_like(h), torch.empty_like(v)) if f is not None else (h, v)
        f = f.contiguous() if f is not None else None
        q = c = stats = pair = None
        if w is not None:
            q = torch.empty_like(h)
            c = h.new_empty((*h.shape[:-1], 35), dtype=torch.float32)
            stats = c.new_empty((n, 4))
        _forward[(n,)](h, v, f, prev, y, u, w, s, mu, steps, q, c, stats, num_warps=2)
        if w is not None:
            pair = h.new_empty((64, 1536))
            _split[(96,)](w[3:], pair, 32 * 1536)
            z = torch.mm(y.view(n, 1536), pair.T, out_dtype=torch.float32)
            _gates[(triton.cdiv(n, 16),)](z, s, bias, stats, c, n)
        ctx.save_for_backward(y, u, w, s, c, stats, pair, v if f is not None else None, f, prev)
        return y, u, q, c

    @staticmethod
    def backward(ctx, ah, av, dq, dc):
        h, v, w, s, c, stats, pair, old_v, f, prev = ctx.saved_tensors
        n = h.numel() // 1536
        dh, dv = torch.empty_like(h), torch.empty_like(v)
        df = torch.empty_like(f) if f is not None else None
        dp = torch.empty_like(prev) if prev is not None else None
        dg = dz = None
        if w is not None:
            dq, dc = dq.contiguous(), dc.contiguous()
            dz = c.new_empty((n, 35))
            g = c.new_empty((n, 32))
            dg = c.new_empty((n, 1536))
            _gate_grad[(triton.cdiv(n, 16),)](c, dc, s, dz, g, n)
            _propagate[(triton.cdiv(n, 64), 24)](g, pair, dg, n, 64, 64, num_warps=4)
        _backward[(n,)](h, v, w, s, c, stats, dq, dc, ah.contiguous(), av.contiguous(), dg,
                        dh, dv, dz, old_v, f, prev, df, dp, num_warps=8)
        if w is None:
            return dh, dv, df, dp, None, None, None, None, None
        splits = triton.cdiv(n, 512)
        partial = dz.new_empty((splits, 35, 1536))
        _weight_grad[(12, splits)](h, dz, stats, partial, n, 32, 128, num_warps=4, num_stages=3)
        dw, ds = torch.empty_like(w), torch.empty_like(s)
        temp = dz.new_empty((35, 12))
        _finish[(35, 12)](partial, w, s, dw, temp, splits, triton.next_power_of_2(splits), num_warps=4)
        _reduce_scale[(4,)](temp, ds, num_warps=1)
        db = dz.sum(0)
        return dh, dv, df, dp, dw, ds, db[:1], db[1:3], db[3:]
