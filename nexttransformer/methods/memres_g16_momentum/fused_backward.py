"""Opt-in backward for the full-width dynamic G16 read, for benchmark use.

The existing forward and write stay unchanged. Pass the returned state views
to the write so its gradients reach the same backward as the lookahead.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from . import GATE_EPS
from .kernels import _read


@triton.jit
def _back(H, M, W, C, DQ, DC, AH, AM, DH, DM, DZ, D: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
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
    # Copy the linear controls together. Only the first four need extra work.
    block = tl.arange(0, 32)
    tl.store(dz + block, tl.load(DC + c + block, block < 20, 0.), (block >= 4) & (block < 20))
    dg = tl.full((BLOCK,), 0., tl.float32)
    for k in tl.static_range(20):
        g = tl.load(DC + c + k)
        if k == 1 or k == 2:
            g *= -libdevice.expm1(-tl.load(C + c + k))
        elif k == 0:
            g += dmu
        elif k == 3:
            beta = tl.load(C + c + 3)
            g *= beta * (1. - beta)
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
def _bias(DZ, PB, N):
    # Reduce the same [32,16] tiles as the stock projection, preserving summation order.
    split = tl.program_id(0)
    k = tl.arange(0, 16) + 16 * tl.program_id(1)
    biases = tl.full((16,), 0., tl.float32)
    for i in tl.static_range(8):
        row = split * 256 + i * 32 + tl.arange(0, 32)
        z = tl.load(DZ + row[:, None] * 21 + k[None, :],
                    (row[:, None] < N) & (k[None, :] < 20), 0.)
        biases += tl.sum(z, 0)
    tl.store(PB + split * 20 + k, biases, k < 20)


class _ReadForWrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, m, w, b):
        h, m = h.contiguous(), m.contiguous()
        d = h.size(-1)
        n = h.numel() // d
        c = w.new_empty((*h.shape[:-1], 20))
        q = torch.empty_like(h)
        _read[(n,)](h, m, w, b, q, c, None, None, None, None, None,
                    d, 20, triton.next_power_of_2(d), GATE_EPS, False, num_warps=1)
        ctx.save_for_backward(h, m, w, c)
        return q, c, h, m

    @staticmethod
    def backward(ctx, dq, dc, ah, am):
        h, m, w, c = ctx.saved_tensors
        d = h.size(-1)
        n = h.numel() // d
        dh, dm = torch.empty_like(h), torch.empty_like(m)
        dz = w.new_empty((n, 21))
        _back[(n,)](h, m, w, c, dq.contiguous(), dc.contiguous(), ah.contiguous(), am.contiguous(),
                    dh, dm, dz, d, GATE_EPS, triton.next_power_of_2(d), num_warps=1)
        splits = triton.cdiv(n, 256)
        pw = w.new_empty((splits, 20, d))
        pb = w.new_empty((splits, 20))
        _partials[(d // 128, splits)](h, dz, pw, n, d, n % 256 == 0, num_warps=4, num_stages=3)
        _bias[(splits, 2)](dz, pb, n, num_warps=4)
        # Preserve the original 16 + 4 bias reductions, including strides.
        db = torch.cat((pb[:, :16].contiguous().sum(0), pb[:, 16:].contiguous().sum(0)))
        return dh, dm, pw.sum(0), db


def read_for_write(site, h, m):
    """Return q, controls, h_write, m_write. The two state outputs feed Write.apply.

    For BF16-sharded sites, form the control projection in FP32, as in the
    MoE connection path. Other sites and the terminal FFN use the regular read.
    """
    d = h.size(-1)
    if (not h.is_cuda or h.dtype != torch.bfloat16 or m.dtype != h.dtype
            or d not in (1024, 1536) or site.token_weight.shape != (20, d)
            or h is m or not h.numel()):
        return (*site(h, m), h, m)
    if m.shape != h.shape or m.device != h.device or site.token_weight.device != h.device:
        raise ValueError("G16 states and projection must share a device and matching dimensions")
    scales = site.mix_scales.float()
    w = site.token_weight.float() * torch.cat((scales[:1], scales[1:2].expand(2), scales[2:].expand(17)))[:, None]
    bias = torch.cat((site.mu, site.steps, site.write_bias)).float()
    return _ReadForWrite.apply(h, m, w.contiguous(), bias)
