"""Fused backward for all VelRes training sites.

The existing forward and write stay unchanged. Pass the returned state views
to the write so its gradients reach the same backward as the lookahead.
"""
import torch
import triton
import triton.language as tl

from . import GATE_EPS
from .kernels import _read_states, _signed_grad, _step_grad, _blend, _blend_grad, _gate_partials, _read, _relative_scale, _relative_grad


@triton.jit
def _back(H, M, W, C, DQ, DC, AH, AM, DH, DM, DZ, D: tl.constexpr, K: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr, READOUT: tl.constexpr, RELATIVE: tl.constexpr,
          SOFTMAX: tl.constexpr, TAU_SQ: tl.constexpr, BOUNDED: tl.constexpr, QUERY_INV=None, SIGNED: tl.constexpr = False, DEFER_NORM: tl.constexpr = False, WRITE: tl.constexpr = 3):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    idx = row.to(tl.int64) * D + lane
    h = tl.load(H + idx, lane < D, 0.).to(tl.float32)
    h2 = tl.sum(h * h, 0) / D
    inv = tl.rsqrt(h2 + EPS)
    c = row * K
    mu = tl.load(C + c)
    m = tl.load(M + idx, lane < D, 0.).to(tl.float32)
    if SIGNED:
        hx, vx, ih, iv, m2 = _read_states(h, m, h2, D, TAU_SQ)
        raw = hx + mu * vx
    elif SOFTMAX:
        raw, hx, vx, ih, iv, m2 = _blend(h, m, h2, mu, D, TAU_SQ)
    elif RELATIVE:
        ratio, m2 = _relative_scale(h2, m, D)
        raw = h + (mu * ratio) * m
    else:
        raw = h + mu * m
    if DEFER_NORM:
        unit = raw
    else:
        r2 = tl.sum(raw * raw, 0) / D
        ri = tl.rsqrt(tl.maximum(r2, 1.e-12))
        unit = raw * ri
    dq = tl.load(DQ + idx, lane < D, 0.).to(tl.float32)
    dh = dq if DEFER_NORM else ri * (dq - tl.where(r2 >= 1.e-12, unit * (tl.sum(dq * unit, 0) / D), 0.))
    if QUERY_INV is not None:
        # The query affects both the mixture weights and the two normalized values.
        da = tl.sum(dh * (vx - hx), 0) + tl.load(DC + c)
        dz0 = da * mu * (1. - mu)
        # An empty velocity makes the read independent of its weight.
        dz0 = tl.where(m2 > 0., dz0, tl.load(DC + c) * mu * (1. - mu))
        score_grad = dz0 * tl.load(W + lane, lane < D, 0.)
        dx = (1. - mu) * dh - score_grad
        dy = mu * dh + score_grad
        dh = ih * (dx - hx * tl.where(h2 >= 1.e-12, tl.sum(dx * hx, 0) / D, 0.))
        dm = iv * (dy - vx * (tl.sum(dy * vx, 0) / D))
        tl.store(QUERY_INV + 2 * row, ih)
        tl.store(QUERY_INV + 2 * row + 1, iv)
    elif SIGNED:
        dh, dm, dmu = _signed_grad(hx, vx, ih, iv, h2, mu, dh, D)
    elif SOFTMAX:
        dh, dm, dmu = _blend_grad(hx, vx, ih, iv, h2, m2, mu, dh, D, TAU_SQ)
    elif RELATIVE:
        dh, dm, dmu = _relative_grad(h, m, h2, m2, mu, ratio, dh, D)
    else:
        dm = mu * dh
        dmu = tl.sum(m * dh, 0)
    # Match separate BF16 read and write gradients before adding.
    if AM is not None:
        dm = dm.to(tl.bfloat16).to(tl.float32) + tl.load(AM + idx, lane < D, 0.).to(tl.float32)
    tl.store(DM + idx, dm, lane < D)
    dz = DZ + row * (K + 1)
    tl.store(dz + K, inv)
    # Copy the linear controls together. Only the first four need extra work.
    if K > 4:
        block = tl.arange(0, 32)
        tl.store(dz + block, tl.load(DC + c + block, block < K, 0.), (block >= 4) & (block < K))
    dg = tl.full((BLOCK,), 0., tl.float32)
    if QUERY_INV is not None:
        tl.store(dz, dz0)
    for k in tl.static_range(1 if QUERY_INV is not None else 0, K):
        g = tl.load(DC + c + k)
        if k == 1 or (k == 2 and WRITE == 3):
            g *= _step_grad(tl.load(C + c + k), BOUNDED)
        elif k == 0:
            g += dmu
            if SIGNED:
                g *= 1. - .25 * mu * mu
            elif SOFTMAX:
                g *= mu * (1. - mu)
        elif k == WRITE and not READOUT:
            gate = tl.load(C + c + k)
            g *= gate * (1. - gate)
        if k < 4:
            tl.store(dz + k, g)
        dg += g * tl.load(W + k * D + lane, lane < D, 0.)
    if BOUNDED and (K == 20 or K == 19) and D == 1536:
        # Reload this immutable row late to shorten its live range across the gate reduction.
        # Use the same lane layout and FP32 arithmetic as the original load.
        h = tl.load(H + idx, lane < D, 0., volatile=True).to(tl.float32)
    x = h * inv
    dh += inv * (dg - x * (tl.sum(dg * x, 0) / D))
    if AH is not None:
        dh = dh.to(tl.bfloat16).to(tl.float32) + tl.load(AH + idx, lane < D, 0.).to(tl.float32)
    tl.store(DH + idx, dh, lane < D)


@triton.jit
def _partials(H, DZ, PW, N, D: tl.constexpr, K: tl.constexpr, EVEN: tl.constexpr):
    tile, split = tl.program_id(0), tl.program_id(1)
    cols = tile * 128 + tl.arange(0, 128)
    k = tl.arange(0, 32)
    acc = tl.full((32, 128), 0., tl.float32)
    for i in range(8):
        r = split * 256 + i * 32 + tl.arange(0, 32)
        h = H + r[:, None] * D + cols[None, :]
        grad = DZ + r[:, None] * (K + 1) + k[None, :]
        if EVEN:
            x = tl.load(h, cols[None, :] < D, 0.)
            z = tl.load(grad, k[None, :] < K, 0.)
            inv = tl.load(DZ + r * (K + 1) + K)
        else:
            x = tl.load(h, (r[:, None] < N) & (cols[None, :] < D), 0.)
            z = tl.load(grad, (r[:, None] < N) & (k[None, :] < K), 0.)
            inv = tl.load(DZ + r * (K + 1) + K, r < N, 0.)
        z *= inv[:, None]
        hi = z.to(tl.bfloat16)
        lo = (z - hi.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(tl.trans(hi), x, acc)
        acc = tl.dot(tl.trans(lo), x, acc)
    tl.store(PW + (split * K + k[:, None]) * D + cols[None, :], acc, (k[:, None] < K) & (cols[None, :] < D))


@triton.jit
def _bias(DZ, PB, N, K: tl.constexpr):
    # Reduce the same [32,16] tiles as the stock projection, preserving summation order.
    split = tl.program_id(0)
    k = tl.arange(0, 16) + 16 * tl.program_id(1)
    biases = tl.full((16,), 0., tl.float32)
    for i in tl.static_range(8):
        row = split * 256 + i * 32 + tl.arange(0, 32)
        z = tl.load(DZ + row[:, None] * (K + 1) + k[None, :],
                    (row[:, None] < N) & (k[None, :] < K), 0.)
        biases += tl.sum(z, 0)
    tl.store(PB + split * K + k, biases, k < K)


@triton.jit
def _query_partials(H, V, INV, DZ, PW, N, D: tl.constexpr, K: tl.constexpr):
    # Only row zero uses V_norm - H_norm. Reconstruct one tile at a time.
    col = tl.program_id(0) * 64 + tl.arange(0, 64)
    split = tl.program_id(1)
    acc = tl.full((64,), 0., tl.float32)
    for i in range(8):
        row = split * 256 + i * 32 + tl.arange(0, 32)
        idx = row[:, None] * D + col[None, :]
        mask = (row[:, None] < N) & (col[None, :] < D)
        h = tl.load(H + idx, mask, 0.).to(tl.float32)
        v = tl.load(V + idx, mask, 0.).to(tl.float32)
        ih = tl.load(INV + 2 * row, row < N, 0.)
        iv = tl.load(INV + 2 * row + 1, row < N, 0.)
        g = tl.load(DZ + row * (K + 1), row < N, 0.)
        acc += tl.sum((v * iv[:, None] - h * ih[:, None]) * g[:, None], 0)
    tl.store(PW + split * K * D + col, acc, col < D)


class ReadForWrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, m, w, b, readout=False, relative_mu=False, softmax_read=False, velocity_tau=0., bounded_steps=False, query_read=False, signed_read=False, defer_norm=False, write_start=3):
        ctx.readout = readout
        ctx.relative_mu = relative_mu
        ctx.softmax_read = softmax_read
        ctx.tau_sq = velocity_tau**2
        ctx.bounded_steps = bounded_steps
        ctx.query_read = query_read
        ctx.signed_read = signed_read
        ctx.defer_norm = defer_norm
        ctx.write_start = write_start
        if query_read:
            ctx.set_materialize_grads(False)
        k, d = w.shape
        sizes = (2, 3, 19) if write_start == 2 else (3, 4, 5, 8, 20, 21)
        if ((k not in sizes and not (query_read and k == 1)) or m.shape != h.shape or d != h.size(-1) or b.shape != (k,)
                or m.device != h.device or w.device != h.device or b.device != h.device):
            raise ValueError("Momentum states and projection must share a device and matching dimensions")
        h, m = h.contiguous(), m.contiguous()
        n = h.numel() // d
        c = w.new_empty((*h.shape[:-1], k))
        q = torch.empty_like(h)
        _read[(n,)](h, m, w, b, q, c, None, None, None, None, None,
                    d, k, triton.next_power_of_2(d), GATE_EPS, False, readout, relative_mu, softmax_read, ctx.tau_sq, ctx.bounded_steps, query_read, signed_read, defer_norm, write_start, num_warps=1)
        ctx.save_for_backward(h, m, w, c)
        return q, c, h, m

    @staticmethod
    def backward(ctx, dq, dc, ah, am):
        h, m, w, c = ctx.saved_tensors
        k, d = w.shape
        n = h.numel() // d
        dh, dm = torch.empty_like(h), torch.empty_like(m)
        dz = w.new_empty((n, k + 1))
        inv = w.new_empty((n, 2)) if ctx.query_read else None
        if dq is None:
            dq = torch.zeros_like(h)
        if dc is None:
            dc = torch.zeros_like(c)
        _back[(n,)](h, m, w, c, dq.contiguous(), dc.contiguous(),
                    ah.contiguous() if ah is not None else None, am.contiguous() if am is not None else None,
                    dh, dm, dz, d, k, GATE_EPS, triton.next_power_of_2(d), ctx.readout, ctx.relative_mu,
                    ctx.softmax_read, ctx.tau_sq, ctx.bounded_steps, inv, ctx.signed_read, ctx.defer_norm, ctx.write_start, num_warps=1)
        splits = triton.cdiv(n, 256)
        pw = w.new_empty((splits, k, d))
        pb = w.new_empty((splits, k))
        if k == 1:
            db = dz[:, :1].sum(0)
        elif k <= 16:
            _gate_partials[(triton.cdiv(d, 64), splits)](h, dz, pw, pb, n, d, k, 256, 32, 64)
            db = pb.sum(0)
        else:
            _partials[(triton.cdiv(d, 128), splits)](h, dz, pw, n, d, k, n % 256 == 0, num_warps=4, num_stages=3)
            _bias[(splits, 2)](dz, pb, n, k, num_warps=4)
            # Preserve the original split after the first 16 bias rows.
            db = torch.cat((pb[:, :16].contiguous().sum(0), pb[:, 16:].contiguous().sum(0)))
        if ctx.query_read:
            _query_partials[(triton.cdiv(d, 64), splits)](h, m, inv, dz, pw, n, d, k, num_warps=4)
        return dh, dm, pw.sum(0), db, None, None, None, None, None, None, None, None, None


def read_for_write(site, h, m):
    """Read the branch input, controls and state views for a paired write."""
    return site(h, m, for_write=True)
