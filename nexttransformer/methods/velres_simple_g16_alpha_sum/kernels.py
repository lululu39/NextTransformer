"""A single gate projection at each Simple VelRes write/read boundary."""
import torch
import triton
import triton.language as tl

from flash_residuals.ops.common._primitives import _bf
from nexttransformer.methods.memres_g16_momentum import GATE_EPS
from nexttransformer.methods.velres_simple_g16 import TAU
from nexttransformer.methods.velres_simple_g16.kernels import (
    _adjoint, _finish, _gate_dx, _read, _split,
)


@triton.jit
def _prepare(H, V, U, Prev, Y, M, Stats, EPS: tl.constexpr, T2: tl.constexpr, P: tl.constexpr,
             GROUP_DELTA: tl.constexpr):
    r = tl.program_id(0)
    i = tl.arange(0, 16)
    j = tl.arange(0, 128)
    off = (r * 16 + i[:, None]) * 96 + j[None, :]
    live = j[None, :] < 96
    h = tl.load(H + off, live, 0.).to(tl.float32)
    v = tl.load(V + off, live, 0.).to(tl.float32)
    if U is not None:
        beta = tl.load(Prev + r * P + 16 + i)
        u = tl.load(U + off, live, 0.).to(tl.float32) * tl.load(Prev + r * P + P - 1)
        h = _bf(h + u)
        if P == 34:
            prior = beta[:, None] * v
            ratio = tl.sum(prior * u) / (tl.sum(u * u) + EPS)
            eta = tl.load(Prev + r * P + 32)
            v = _bf(tl.fma(eta * (1. - ratio), u, prior))
        else:
            eta_g = tl.load(Prev + r * P + 32 + i)
            if GROUP_DELTA:
                prior = beta[:, None] * v
                ratio = tl.sum(prior * u, 1) / (tl.sum(u * u, 1) + EPS)
                v = _bf(tl.fma((eta_g * (1. - ratio))[:, None], u, prior))
            else:
                v = _bf(tl.fma(beta[:, None], v, eta_g[:, None] * u))
        tl.store(Y + off, h, live)
        tl.store(M + off, v, live)
    h2 = tl.sum(h * h) / 1536
    ih = tl.rsqrt(tl.maximum(h2, 1.e-12))
    tl.store(Stats + 4 * r, tl.rsqrt(h2 + EPS))
    tl.store(Stats + 4 * r + 1, tl.where(h2 >= 1.e-12, ih, -ih))
    tl.store(Stats + 4 * r + 2, tl.rsqrt(tl.sum(v * v) / 1536 + T2))


@triton.jit
def _sum_tile(H, V, Stats, Lambda, r, d, N):
    off = r[:, None] * 1536 + d[None, :]
    live = r < N
    h = tl.load(H + off, live[:, None], 0.).to(tl.float32)
    v = tl.load(V + off, live[:, None], 0.).to(tl.float32)
    inv = tl.load(Stats + 4 * r, live, 0.)
    iv = tl.load(Stats + 4 * r + 2, live, 0.)
    if Lambda is not None:
        v *= tl.load(Lambda + d)[None, :]
    return h * inv[:, None] + v * iv[:, None]


@triton.jit
def _dot(a, hi, lo):
    # Match the parent's paired BF16 precision for the FP32 sum and weight.
    ah = a.to(tl.bfloat16)
    al = (a - ah.to(tl.float32)).to(tl.bfloat16)
    return tl.dot(ah, hi, tl.dot(al, hi, tl.dot(ah, lo)))


@triton.jit
def _project(H, V, Stats, Lambda, Pair, Z, N, K: tl.constexpr, R: tl.constexpr, D: tl.constexpr):
    r = tl.program_id(0) * R + tl.arange(0, R)
    B: tl.constexpr = 64 if K > 16 else 16
    k = tl.arange(0, B)
    acc = tl.full((R, B), 0., tl.float32)
    for i in range(0, 1536, D):
        d = i + tl.arange(0, D)
        x = _sum_tile(H, V, Stats, Lambda, r, d, N)
        p = Pair + k[:, None] * 1536 + d[None, :]
        wh = tl.load(p, k[:, None] < K, 0.)
        wl = tl.load(p + K * 1536, k[:, None] < K, 0.)
        acc += _dot(x, tl.trans(wh), tl.trans(wl))
    tl.store(Z + r[:, None] * K + k[None, :], acc, (r[:, None] < N) & (k[None, :] < K))


@triton.jit
def _grad_w(H, V, Stats, Lambda, DZ, Parts, N, K: tl.constexpr, R: tl.constexpr):
    d = tl.program_id(0) * 128 + tl.arange(0, 128)
    block = tl.program_id(1)
    B: tl.constexpr = 64 if K > 16 else 16
    k = tl.arange(0, B)
    acc = tl.full((B, 128), 0., tl.float32)
    for i in range(0, 512, R):
        r = block * 512 + i + tl.arange(0, R)
        x = _sum_tile(H, V, Stats, Lambda, r, d, N)
        xh = x.to(tl.bfloat16)
        xl = (x - xh.to(tl.float32)).to(tl.bfloat16)
        dz = tl.load(DZ + r[:, None] * K + k[None, :], (r[:, None] < N) & (k[None, :] < K), 0.)
        acc += _dot(tl.trans(dz), xh, xl)
    tl.store(Parts + (block * K + k[:, None]) * 1536 + d[None, :], acc, k[:, None] < K)


@triton.jit
def _grad_input(G, Pair, DX, M, Stats, DL, N, K: tl.constexpr):
    r = tl.program_id(1) * 64 + tl.arange(0, 64)
    col = tl.program_id(0) * 128 + tl.arange(0, 128)
    gx = _gate_dx(G, Pair, r, col, N, K)
    off = r[:, None] * 1536 + col[None, :]
    tl.store(DX + off, gx, r[:, None] < N)
    if DL is not None:
        # Reduce the channel gradient while the gate input adjoint is in registers.
        v = tl.load(M + off, r[:, None] < N, 0.).to(tl.float32)
        iv = tl.load(Stats + 4 * r + 2, r < N, 0.)
        tl.store(DL + tl.program_id(1) * 1536 + col, tl.sum(gx * (v * iv[:, None]), 0))


@triton.jit
def _backward(Y, M, Stats, Lambda, Gates, DR, DX, AH, AV, V, U, Prev, DH, DV, DU, DP, K: tl.constexpr,
              P: tl.constexpr, EPS: tl.constexpr, GROUP_DELTA: tl.constexpr):
    r = tl.program_id(0)
    i = tl.arange(0, 16)
    j = tl.arange(0, 128)
    off = (r * 16 + i[:, None]) * 96 + j[None, :]
    live = j[None, :] < 96
    inv = tl.load(Stats + 4 * r)
    ih_raw = tl.load(Stats + 4 * r + 1)
    iv = tl.load(Stats + 4 * r + 2)
    h = tl.load(Y + off, live, 0.).to(tl.float32)
    v = tl.load(M + off, live, 0.).to(tl.float32) * iv
    dr = tl.load(DR + off, live, 0.)
    dx = tl.load(DX + off, live, 0.)
    mu = tl.load(Gates + r * K + i)
    # Only the gate projection uses lambda. The signed branch read still uses mu.
    x = h * tl.abs(ih_raw)
    dh = tl.abs(ih_raw) * (dr - tl.where(ih_raw > 0., x * (tl.sum(x * dr) / 1536), 0.))
    gate_h = h * inv
    dh += inv * (dx - gate_h * (tl.sum(gate_h * dx) / 1536))
    if Lambda is not None:
        dx *= tl.load(Lambda + i[:, None] * 96 + j[None, :], live, 0.)
    dm = dx + mu[:, None] * dr
    dm = iv * (dm - v * (tl.sum(v * dm) / 1536))
    if AH is not None:
        dh = _bf(dh) + tl.load(AH + off, live, 0.).to(tl.float32)
    if AV is not None:
        dm = _bf(dm) + tl.load(AV + off, live, 0.).to(tl.float32)
    dh, dm = _bf(dh), _bf(dm)
    tl.store(DH + off, dh, live)
    if U is None:
        tl.store(DV + off, dm, live)
    else:
        beta = tl.load(Prev + r * P + 16 + i)
        alpha = tl.load(Prev + r * P + P - 1)
        old = tl.load(V + off, live, 0.).to(tl.float32)
        f = tl.load(U + off, live, 0.).to(tl.float32)
        u = alpha * f
        if P == 34:
            # Differentiate both the retained velocity and the displacement
            # in the projection. All reductions stay in this token's CTA.
            prior = beta[:, None] * old
            eta = tl.load(Prev + r * P + 32)
            inv_den = 1. / (tl.sum(u * u) + EPS)
            ratio = tl.sum(prior * u) * inv_den
            dot = tl.sum(dm * u)
            coeff = eta * dot * inv_den
            dprior = dm - coeff * u
            step_grad = dh + eta * (1. - ratio) * dm - coeff * (prior - 2. * ratio * u)
            tl.store(DP + r * P + 32, dot * (1. - ratio))
        else:
            eta_g = tl.load(Prev + r * P + 32 + i)
            dot_g = tl.sum(dm * u, 1)
            if GROUP_DELTA:
                # Recompute local projection statistics without another activation buffer.
                prior = beta[:, None] * old
                inv_g = 1. / (tl.sum(u * u, 1) + EPS)
                ratio_g = tl.sum(prior * u, 1) * inv_g
                coeff_g = (eta_g * dot_g * inv_g)[:, None]
                dprior = dm - coeff_g * u
                step_grad = (dh + (eta_g * (1. - ratio_g))[:, None] * dm
                             - coeff_g * (prior - (2. * ratio_g)[:, None] * u))
                dot_g *= 1. - ratio_g
            else:
                dprior = dm
                step_grad = dh + eta_g[:, None] * dm
            tl.store(DP + r * P + 32 + i, dot_g)
        tl.store(DV + off, beta[:, None] * dprior, live)
        tl.store(DU + off, alpha * step_grad, live)
        tl.store(DP + r * P + i, 0.)
        tl.store(DP + r * P + 16 + i, tl.sum(dprior * old, 1))
        tl.store(DP + r * P + P - 1, tl.sum(step_grad * f))


class SumBoundary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, v, u, prev, w, bias, scales, gate_lambda=None, group_delta=False):
        ctx.set_materialize_grads(False)
        ctx.group_delta = group_delta
        h, v = h.contiguous(), v.contiguous()
        u = u.contiguous() if u is not None else None
        k, d = w.shape
        p = prev.size(-1) if prev is not None else 0
        n = h.numel() // d
        y = h if u is None else torch.empty_like(h)
        m = v if u is None else torch.empty_like(v)
        q = torch.empty_like(h)
        z = w.new_empty(n, k)
        c = z.new_empty((*h.shape[:-1], k))
        stats = z.new_empty(n, 4)
        pair = h.new_empty(2 * k, d)
        _split[(k * 3,)](w, pair, k * d)
        _prepare[(n,)](h, v, u, prev, y, m, stats, GATE_EPS, TAU**2, p, group_delta, num_warps=4)
        _project[(triton.cdiv(n, 64),)](y, m, stats, gate_lambda, pair, z, n, k, 64, 64, num_warps=4, num_stages=3)
        _read[(n,)](y, m, None, None, z, bias, scales, None, q, c, stats, 0, k, GATE_EPS, TAU**2,
                    SUMMED=True, num_warps=4)
        ctx.save_for_backward(y, m, u, prev, v if u is not None else None, w, pair, scales, c, stats, gate_lambda)
        return y, m, q, c

    @staticmethod
    def backward(ctx, ah, av, dq, dc):
        y, m, u, prev, old, w, pair, scales, c, stats, gate_lambda = ctx.saved_tensors
        n, k = stats.size(0), w.size(0)
        p = prev.size(-1) if prev is not None else 0
        dh, dv = torch.empty_like(y), torch.empty_like(m)
        du, dp = (torch.empty_like(x) if x is not None else None for x in (u, prev))
        ah, av, dq, dc = (x.contiguous() if x is not None else None for x in (ah, av, dq, dc))
        if dq is None:
            dq = torch.zeros_like(y)
        dr, dx = (stats.new_empty(y.shape) for _ in range(2))
        dz, g = (stats.new_empty(n, k) for _ in range(2))
        _adjoint[(n,)](y, m, c, scales, None, stats, dq, dc, None, None, None, None, None, None,
                       dr, None, dz, g, 0, k, SUMMED=True, num_warps=2)
        tiles = triton.cdiv(n, 64)
        dl = w.new_empty(tiles, 1536) if gate_lambda is not None else None
        _grad_input[(12, tiles)](g, pair, dx, m, stats, dl, n, k, num_warps=4)
        _backward[(n,)](y, m, stats, gate_lambda, c, dr, dx, ah, av, old, u, prev, dh, dv, du, dp,
                       k, p, GATE_EPS, ctx.group_delta, num_warps=4)
        splits = triton.cdiv(n, 512)
        partial = w.new_empty(splits, k, 1536)
        _grad_w[(12, splits)](y, m, stats, gate_lambda, dz, partial, n, k, 32, num_warps=4, num_stages=3)
        dw, temp = torch.empty_like(w), w.new_empty(k, 12)
        _finish[(k, 12)](partial, w, scales, dw, temp, splits, k, triton.next_power_of_2(splits), num_warps=4)
        ds = temp[:k // 16 * 16].view(k // 16, -1).sum(1)
        if k % 16:
            ds = torch.cat((ds, temp[k // 16 * 16:].sum(1)))
        return dh, dv, du, dp, dw, dz.sum(0), ds, None if dl is None else dl.sum(0), None
