"""Full-channel control projection and group-local BF16 lookahead with FP32 reductions."""

import torch
import triton
import triton.language as tl

from nexttransformer.methods.chordres_token_controls_joint_rms import GATE_EPS
from . import coefficients


_train_controls = torch.compile(coefficients, dynamic=False, fullgraph=True)


@torch.compile(dynamic=True, fullgraph=True)
def _eval_controls(z, bias, scales):
    # CORE varies both batch and sequence length; specialize only on the
    # number of groups and the ordinary/terminal controller width.
    torch._dynamo.mark_static(z, 1)
    torch._dynamo.mark_static(z, 2)
    torch._dynamo.mark_static(bias)
    torch._dynamo.mark_static(scales)
    return coefficients(z, bias, scales)


def effective_controls(z, bias, scales):
    if torch.is_grad_enabled():
        return _train_controls(z, bias, scales)
    flat = z.reshape(-1, *z.shape[-2:])
    return _eval_controls(flat, bias.detach(), scales.detach()).reshape(
        *z.shape[:-1], 6
    )


@triton.jit
def _project(
    H,
    W,
    Z,
    INV,
    R,
    G: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
    EPS: tl.constexpr,
):
    rows = tl.program_id(0) * M + tl.arange(0, M)
    output = tl.arange(0, N)
    col = tl.arange(0, B)
    total = tl.full((M, N), 0, tl.float32)
    for source in tl.static_range(G):
        dot = tl.full((M, N), 0, tl.float32)
        square = tl.full((M,), 0, tl.float32)
        for tile in range(tl.cdiv(D, B)):
            chan = tile * B + col
            x = tl.load(
                H + (rows[:, None] * G + source) * D + chan[None, :],
                (rows[:, None] < R) & (chan[None, :] < D),
                0,
            )
            w = tl.load(
                W + (output[None, :] * G + source) * D + chan[:, None],
                (output[None, :] < G * K) & (chan[:, None] < D),
                0,
            )
            square += tl.sum(x.to(tl.float32) * x.to(tl.float32), 1)
            # Two BF16 limbs retain the precision of the FP32 controller weights.
            hi = w.to(tl.bfloat16)
            lo = (w - hi.to(tl.float32)).to(tl.bfloat16)
            dot = tl.dot(x, hi, dot)
            dot = tl.dot(x, lo, dot)
        inv = tl.rsqrt(square / D + EPS)
        tl.store(INV + rows * G + source, inv, rows < R)
        total += dot * inv[:, None]
    tl.store(
        Z + rows[:, None] * (G * K) + output[None, :],
        total,
        (rows[:, None] < R) & (output[None, :] < G * K),
    )


@triton.jit
def _input_vjp(
    H,
    W,
    INV,
    DZ,
    DH,
    R,
    G: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
):
    rows = tl.program_id(0) * M + tl.arange(0, M)
    source = tl.program_id(1)
    chan = tl.arange(0, B)
    mask = (rows[:, None] < R) & (chan[None, :] < D)
    addr = (rows[:, None] * G + source) * D + chan[None, :]
    h = tl.load(H + addr, mask, 0).to(tl.float32)
    inv = tl.load(INV + rows * G + source, rows < R, 0)
    gx = tl.full((M, B), 0, tl.float32)
    for k in tl.static_range(G * K):
        w = tl.load(W + (k * G + source) * D + chan, chan < D, 0)
        gz = tl.load(DZ + rows * G * K + k, rows < R, 0)
        gx += gz[:, None] * w[None, :]
    x = h * inv[:, None]
    gh = inv[:, None] * (gx - x * (tl.sum(gx * x, 1) / D)[:, None])
    tl.store(DH + addr, gh, mask)


@triton.jit
def _weight_vjp(
    H,
    DZ,
    INV,
    PART,
    R,
    G: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    CHUNK: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
    N: tl.constexpr,
):
    chan = tl.program_id(0) * B + tl.arange(0, B)
    split = tl.program_id(1)
    source = tl.program_id(2)
    k = tl.arange(0, N)
    out = tl.full((N, B), 0, tl.float32)
    for tile in tl.static_range(0, CHUNK, M):
        rows = split * CHUNK + tile + tl.arange(0, M)
        x = tl.load(
            H + (rows[:, None] * G + source) * D + chan[None, :],
            (rows[:, None] < R) & (chan[None, :] < D),
            0,
        )
        inv = tl.load(INV + rows * G + source, rows < R, 0)
        gz = (
            tl.load(
                DZ + rows[:, None] * (G * K) + k[None, :],
                (rows[:, None] < R) & (k[None, :] < G * K),
                0,
            )
            * inv[:, None]
        )
        hi = gz.to(tl.bfloat16)
        lo = (gz - hi.to(tl.float32)).to(tl.bfloat16)
        out = tl.dot(tl.trans(hi), x, out)
        out = tl.dot(tl.trans(lo), x, out)
    tl.store(
        PART + ((split * (G * K) + k[:, None]) * G + source) * D + chan[None, :],
        out,
        (k[:, None] < G * K) & (chan[None, :] < D),
    )


class FullProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, w):
        h = h.contiguous()
        groups, d = h.shape[-2:]
        k = w.size(1)
        rows = h.numel() // (groups * d)
        z = w.new_empty((*h.shape[:-2], groups, k))
        inv = w.new_empty((rows, groups))
        _project[(triton.cdiv(rows, 32),)](
            h,
            w,
            z,
            inv,
            rows,
            groups,
            d,
            k,
            32,
            max(16, triton.next_power_of_2(groups * k)),
            64,
            GATE_EPS,
        )
        ctx.save_for_backward(h, w, inv)
        return z

    @staticmethod
    def backward(ctx, gz):
        h, w, inv = ctx.saved_tensors
        groups, d = h.shape[-2:]
        k = w.size(1)
        rows = inv.size(0)
        gz = gz.contiguous()
        dh = torch.empty_like(h)
        _input_vjp[(triton.cdiv(rows, 4), groups)](
            h, w, inv, gz, dh, rows, groups, d, k, 4, triton.next_power_of_2(d)
        )
        splits = triton.cdiv(rows, 256)
        parts = w.new_empty((splits, *w.shape))
        _weight_vjp[(triton.cdiv(d, 64), splits, groups)](
            h,
            gz,
            inv,
            parts,
            rows,
            groups,
            d,
            k,
            256,
            32,
            64,
            max(16, triton.next_power_of_2(groups * k)),
        )
        return dh, parts.sum(0)


@triton.jit
def _preview(
    H,
    V,
    MU,
    Q,
    DQ,
    DH,
    DV,
    DMU,
    ROWS,
    D: tl.constexpr,
    T: tl.constexpr,
    B: tl.constexpr,
    BACK: tl.constexpr,
):
    row = tl.program_id(0) * T + tl.arange(0, T)
    col = tl.arange(0, B)
    ix = row[:, None] * D + col[None, :]
    mask = (row[:, None] < ROWS) & (col[None, :] < D)
    h = tl.load(H + ix, mask, 0).to(tl.float32)
    v = tl.load(V + ix, mask, 0).to(tl.float32)
    mu = tl.load(MU + row, row < ROWS, 0)
    off = mu[:, None] * v
    inv = tl.rsqrt(1.0 + tl.sum(off * off, 1) / D)
    raw = h + off
    rounded = (raw * inv[:, None]).to(tl.bfloat16).to(tl.float32)
    scale = 1.0 / tl.sqrt(tl.sum(rounded * rounded, 1) / D + 1.1920928955078125e-7)
    normed = rounded * scale[:, None]
    if BACK:
        grad = tl.load(DQ + ix, mask, 0).to(tl.float32)
        dp = (
            ((grad - normed * (tl.sum(grad * normed, 1) / D)[:, None]) * scale[:, None])
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        direct = dp * inv[:, None]
        coeff = (tl.sum(dp * raw, 1) / D) * inv * inv * inv
        goff = direct - off * coeff[:, None]
        tl.store(DH + ix, direct, mask)
        tl.store(DV + ix, mu[:, None] * goff, mask)
        tl.store(DMU + row, tl.sum(v * goff, 1), row < ROWS)
    else:
        tl.store(Q + ix, normed, mask)


class Preview(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, v, mu):
        h, v = h.contiguous(), v.contiguous()
        d = h.size(-1)
        rows = mu.numel()
        q = torch.empty_like(h)
        _preview[(triton.cdiv(rows, 4),)](
            h,
            v,
            mu,
            q,
            None,
            None,
            None,
            None,
            rows,
            d,
            4,
            triton.next_power_of_2(d),
            False,
        )
        ctx.save_for_backward(h, v, mu)
        return q

    @staticmethod
    def backward(ctx, grad):
        h, v, mu = ctx.saved_tensors
        d = h.size(-1)
        rows = mu.numel()
        dh, dv, dm = map(torch.empty_like, (h, v, mu))
        _preview[(triton.cdiv(rows, 4),)](
            h,
            v,
            mu,
            None,
            grad.contiguous(),
            dh,
            dv,
            dm,
            rows,
            d,
            4,
            triton.next_power_of_2(d),
            True,
        )
        return dh, dv, dm
