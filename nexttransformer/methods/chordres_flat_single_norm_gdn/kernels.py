"""Fused BF16 G16 for width 1536. The 16 retention slots contain log retention."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from nexttransformer.methods.chordres_flat_complement_delta import KEY_REL_TOL_SQ
from nexttransformer.methods.chordres_flat_complement_delta.kernels import _pair, _triple
from nexttransformer.methods.chordres_update_soft_force import GATE_EPS
from nexttransformer.methods.chordres_update_soft_force.read_kernels import _positive


@triton.jit
def _project(H, W, Z, N, D: tl.constexpr, R: tl.constexpr, EVEN: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    k = tl.arange(0, 32)
    acc = tl.full((R, 32), 0., tl.float32)
    for i in range(0, D // 128):
        col = i * 128 + tl.arange(0, 128)
        ptr = H + rows[:, None] * D + col[None, :]
        if EVEN:
            x = tl.load(ptr)
        else:
            x = tl.load(ptr, rows[:, None] < N, 0.)
        w = tl.load(W + k[:, None] * D + col[None, :], k[:, None] < 20, 0.)
        # h is already BF16. Preserve the low bits of every FP32 weight.
        high = w.to(tl.bfloat16)
        rem = w - high.to(tl.float32)
        mid = rem.to(tl.bfloat16)
        low = (rem - mid.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(low), acc)
        acc = tl.dot(x, tl.trans(mid), acc)
        acc = tl.dot(x, tl.trans(high), acc)
    tl.store(Z + rows[:, None] * 20 + k[None, :], acc, (rows[:, None] < N) & (k[None, :] < 20))


@triton.jit
def _lookahead(H, M, B, C, Q, LOGA, D: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 2048)
    h = tl.load(H + row * D + lane, lane < D, 0.).to(tl.float32)
    m = tl.load(M + row * D + lane, lane < D, 0.).to(tl.float32)
    inv = tl.rsqrt(tl.sum(h * h, 0) / D + EPS)
    k = tl.arange(0, 32)
    z = tl.load(C + row * 20 + k, k < 20, 0.) * inv + tl.load(B + k, k < 20, 0.)
    mu = tl.sum(tl.where(k == 0, z, 0.), 0)
    retention = (k == 3) | ((k >= 5) & (k < 20))
    g = tl.where(k == 3, 0, k - 4)
    rate = tl.exp(tl.load(LOGA + g, retention, 0.))
    dt = tl.maximum(z, 0.) + libdevice.log1p(tl.exp(-tl.abs(z)))
    gates = tl.where((k == 1) | (k == 2), _positive(z), tl.where(retention, -rate * dt, z))
    tl.store(C + row * 20 + k, gates, k < 20)
    raw = h + mu * m
    q = raw * tl.rsqrt(tl.maximum(tl.sum(raw * raw, 0) / D, 1.e-12))
    tl.store(Q + row * D + lane, q, lane < D)


@triton.jit
def _back(H, M, W, C, DQ, DC, AH, AM, DH, DM, DZ, D: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 2048)
    idx = row.to(tl.int64) * D + lane
    h = tl.load(H + idx, lane < D, 0.).to(tl.float32)
    inv = tl.rsqrt(tl.sum(h * h, 0) / D + EPS)
    c = row * 20
    mu = tl.load(C + c)
    m = tl.load(M + idx, lane < D, 0.).to(tl.float32)
    raw = h + mu * m
    r2 = tl.sum(raw * raw, 0) / D
    ri = tl.rsqrt(tl.maximum(r2, 1.e-12))
    unit = raw * ri
    dq = tl.load(DQ + idx, lane < D, 0.).to(tl.float32)
    dh = ri * (dq - tl.where(r2 >= 1.e-12, unit * (tl.sum(dq * unit, 0) / D), 0.))
    # Match separate BF16 read and write gradients before adding.
    dm = (mu * dh).to(tl.bfloat16).to(tl.float32) + tl.load(AM + idx, lane < D, 0.).to(tl.float32)
    tl.store(DM + idx, dm, lane < D)
    dmu = tl.sum(m * dh, 0)
    dz = DZ + row * 21
    tl.store(dz + 20, inv)
    # Copy the last 16 control gradients in one coalesced store.
    block = tl.arange(0, 32)
    tl.store(dz + block, tl.load(DC + c + block, block < 20, 0.), (block >= 4) & (block < 20))
    dg = tl.full((2048,), 0., tl.float32)
    for k in tl.static_range(20):
        g = tl.load(DC + c + k)
        if k == 1 or k == 2:
            g *= -libdevice.expm1(-tl.load(C + c + k))
        elif k == 0:
            g += dmu
        if k < 4:
            tl.store(dz + k, g)
        dg += g * tl.load(W + k * D + lane, lane < D, 0.)
    x = h * inv
    dh += inv * (dg - x * (tl.sum(dg * x, 0) / D))
    dh = dh.to(tl.bfloat16).to(tl.float32) + tl.load(AH + idx, lane < D, 0.).to(tl.float32)
    tl.store(DH + idx, dh, lane < D)


@triton.jit
def _partials(H, DZ, PW, N, D: tl.constexpr, EVEN: tl.constexpr):
    tile, split = tl.program_id(0), tl.program_id(1)
    cols = tile * 128 + tl.arange(0, 128)
    k = tl.arange(0, 32)
    acc = tl.full((32, 128), 0., tl.float32)
    for i in range(8):
        r = split * 256 + i * 32 + tl.arange(0, 32)
        h = H + r[:, None] * D + cols[None, :]
        grad = DZ + r[:, None] * 21 + k[None, :]
        if EVEN:
            x = tl.load(h)
            z = tl.load(grad, k[None, :] < 20, 0.)
            inv = tl.load(DZ + r * 21 + 20)
        else:
            x = tl.load(h, r[:, None] < N, 0.)
            z = tl.load(grad, (r[:, None] < N) & (k[None, :] < 20), 0.)
            inv = tl.load(DZ + r * 21 + 20, r < N, 0.)
        z *= inv[:, None]
        hi = z.to(tl.bfloat16)
        lo = (z - hi.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(tl.trans(hi), x, acc)
        acc = tl.dot(tl.trans(lo), x, acc)
    tl.store(PW + (split * 20 + k[:, None]) * D + cols[None, :], acc, k[:, None] < 20)


@triton.jit
def _gates_grad(C, DC, LOGA, DA, OUT, N, R: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.arange(0, 32)
    pos = row[:, None] * 20 + col[None, :]
    valid = (row[:, None] < N) & (col[None, :] < 20)
    r = (col == 3) | ((col >= 5) & (col < 20))
    g = tl.where(col == 3, 0, col - 4)
    a = tl.exp(tl.load(LOGA + g, r, 0.))
    log_beta = tl.load(C + pos, valid & r[None, :], 0.)
    dy = tl.load(DC + pos, valid, 0.)
    # d log(beta)/dz = -A * sigmoid(z), sigmoid(z) = -expm1(-dt)
    dz = dy * a[None, :] * libdevice.expm1(log_beta / tl.where(a > 0., a, 1.)[None, :])
    tl.store(OUT + pos, tl.where(r[None, :], dz, dy), valid)
    tl.store(DA + tl.program_id(0) * 16 + g, tl.sum(dy * log_beta, 0), r)


class Read(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, m, w, b, loga):
        h, m = h.contiguous(), m.contiguous()
        d = h.size(-1)
        n = h.numel() // d
        r = 128 if n >= 16384 else 64
        c = w.new_empty((*h.shape[:-1], 20))
        q = torch.empty_like(h)
        _project[(triton.cdiv(n, r),)](h, w, c, n, d, r, n % r == 0, num_warps=r // 16,
                                        num_stages=4 if r == 128 else 3)
        _lookahead[(n,)](h, m, b, c, q, loga, d, GATE_EPS, num_warps=1)
        ctx.save_for_backward(h, m, w, c, loga)
        # Route the write's two input gradients through the read without copying either state.
        return q, c, h, m

    @staticmethod
    def backward(ctx, dq, dc, ah, am):
        h, m, w, c, loga = ctx.saved_tensors
        d = h.size(-1)
        n = h.numel() // d
        dh, dm = torch.empty_like(h), torch.empty_like(m)
        dz = w.new_empty((n, 21))
        partial = w.new_empty((triton.cdiv(n, 64), 16))
        dc0 = torch.empty_like(c)
        _gates_grad[(partial.size(0),)](c, dc.contiguous(), loga, partial, dc0, n, 64, num_warps=2)
        _back[(n,)](h, m, w, c, dq.contiguous(), dc0, ah.contiguous(), am.contiguous(),
                    dh, dm, dz, d, GATE_EPS, num_warps=1)
        splits = triton.cdiv(n, 256)
        pw = w.new_empty((splits, 20, d))
        _partials[(d // 128, splits)](h, dz, pw, n, d, n % 256 == 0, num_warps=4, num_stages=3)
        return dh, dm, pw.sum(0), dz[:, :20].sum(0), partial.sum(0)


@triton.jit
def _delta(H, M, Z, C, CACHE, HN, MN, GH, GM, DH, DM, DZ, DC, D: tl.constexpr, TOL: tl.constexpr,
           BWD: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 2048)
    mask = lane < D
    idx = row.to(tl.int64) * D + lane
    c = row * 20
    aux = CACHE + row * 8
    h = tl.load(H + idx, mask, 0.).to(tl.float32)
    m = tl.load(M + idx, mask, 0.).to(tl.float32)
    f = tl.load(Z + idx, mask, 0.).to(tl.float32)
    perp = tl.load(C + c + 1)
    diff = tl.load(C + c + 2) - perp
    if BWD:
        m2 = tl.load(aux)
        along = tl.load(aux + 1)
        den = tl.maximum(m2, 1.e-12)
    else:
        mm, fm = tl.reduce((m * m, f * m), 0, _pair)
        m2 = mm / D
        den = tl.maximum(m2, 1.e-12)
        along = (fm / D) / den
    step = perp * f + (diff * along) * m
    x = h + step
    group = lane // 96
    slot = tl.where(group == 0, 3, 4 + group)
    z_beta = tl.load(C + c + slot, mask, 0.)
    beta = tl.exp(z_beta)
    eta = tl.sigmoid(tl.load(C + c + 4))
    if BWD:
        r = tl.load(aux + 2)
        safe_x = tl.load(aux + 3)
    else:
        xx, sx, ss = tl.reduce((x * x, step * x, step * step), 0, _triple)
        safe_x = tl.where(xx > 0., xx, 1.)
        r = sx / safe_x
    u = step - r * x
    prior = beta * m
    if not BWD:
        uu, ub = tl.reduce((u * u, u * prior), 0, _pair)
        valid = uu > TOL * ss
        safe_u = tl.where(valid, uu, 1.)
        pred = ub / safe_u
        rate = tl.where(valid, eta, 0.)
        gain = rate * (1. - pred)
        tl.store(aux, m2)
        tl.store(aux + 1, along)
        tl.store(aux + 2, r)
        tl.store(aux + 3, safe_x)
        tl.store(aux + 4, safe_u)
        tl.store(aux + 5, pred)
        tl.store(aux + 6, rate)
        tl.store(aux + 7, gain)
        tl.store(HN + idx, x, mask)
        tl.store(MN + idx, prior + gain * u, mask)
    else:
        gh = tl.load(GH + idx, mask, 0.).to(tl.float32)
        gm = tl.load(GM + idx, mask, 0.).to(tl.float32)
        ug = tl.sum(u * gm, 0)
        safe_u = tl.load(aux + 4)
        pred = tl.load(aux + 5)
        rate = tl.load(aux + 6)
        gain = tl.load(aux + 7)
        a = rate * (ug / safe_u)
        db = gm - a * u
        du = gain * gm - a * (prior - 2. * pred * u)
        ux = tl.sum(du * x, 0)
        # Each 96-channel group spans three adjacent 32-channel reductions.
        partial = tl.sum(tl.reshape(db * m, (64, 32)), 1)
        g = tl.arange(0, 16)
        bm = (tl.gather(partial, g * 3, axis=0) + tl.gather(partial, g * 3 + 2, axis=0)
              + tl.gather(partial, g * 3 + 1, axis=0))
        k = ux / safe_x
        dh = gh - r * du - k * (u - r * x)
        ds = dh + du - k * x
        slots = tl.where(g == 0, 3, 4 + g)
        b = tl.exp(tl.load(C + c + slots))
        tl.store(DC + c + slots, bm * b)
        tl.store(DC + c + 4, ug * gain * (1. - eta))
        sm, sf = tl.reduce((ds * m, ds * f), 0, _pair)
        coeff = diff * (sm / D) / den
        df = perp * ds + coeff * m
        dm = beta * db + (diff * along) * ds + coeff * (f - tl.where(m2 >= 1.e-12, 2. * along * m, 0.))
        tl.store(DC + c, 0.)
        tl.store(DC + c + 1, sf - along * sm)
        tl.store(DC + c + 2, along * sm)
        tl.store(DH + idx, dh, mask)
        tl.store(DM + idx, dm, mask)
        tl.store(DZ + idx, df, mask)


class Write(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, m, z, c):
        z = z.contiguous()
        n = h.numel() // 1536
        hn, mn = torch.empty_like(h), torch.empty_like(m)
        cache = c.new_empty((n, 8))
        _delta[(n,)](h, m, z, c, cache, hn, mn, None, None, None, None, None, None, 1536,
                     KEY_REL_TOL_SQ, False, num_warps=2)
        ctx.save_for_backward(h, m, z, c, cache)
        return hn, mn

    @staticmethod
    def backward(ctx, gh, gm):
        h, m, z, c, cache = ctx.saved_tensors
        dh, dm, dz, dc = (torch.empty_like(t) for t in (h, m, z, c))
        _delta[(cache.size(0),)](h, m, z, c, cache, None, None, gh.contiguous(), gm.contiguous(),
                                dh, dm, dz, dc, 1536, KEY_REL_TOL_SQ, True, num_warps=2)
        return dh, dm, dz, dc
