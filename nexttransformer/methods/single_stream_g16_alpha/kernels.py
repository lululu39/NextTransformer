"""G16 retention and one scalar write gate, with FP32 projections and reductions."""
import torch
import triton
import triton.language as tl

from nexttransformer.methods.single_stream_g16.kernels import _project


@triton.jit
def _write(H, Q, U, W, B, Beta, Alpha, Y, DY, DH, DU, DZ, DA,
           WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    g = tl.arange(0, 16)
    j = tl.arange(0, BLOCK)
    col = g[:, None] * WIDTH + j[None, :]
    idx = row * (16 * WIDTH) + col
    mask = j[None, :] < WIDTH
    h = tl.load(H + idx, mask, 0.).to(tl.float32)
    u = tl.load(U + idx, mask, 0.).to(tl.float32)
    beta = tl.load(Beta + row * 16 + g)
    if DY is None:
        # Project the last row here to keep the original 16-column beta GEMM.
        q = tl.load(Q + idx, mask, 0.).to(tl.float32)
        w = tl.load(W + 16 * (16 * WIDTH) + col, mask, 0.).to(tl.float32)
        alpha = 2. * tl.sigmoid(tl.sum(q * w) + tl.load(B + 16).to(tl.float32))
        tl.store(Alpha + row, alpha)
        tl.store(Y + idx, tl.fma(beta[:, None], h, alpha * u), mask)
    else:
        dy = tl.load(DY + idx, mask, 0.).to(tl.float32)
        alpha = tl.load(Alpha + row)
        tl.store(DH + idx, beta[:, None] * dy, mask)
        tl.store(DU + idx, alpha * dy, mask)
        tl.store(DZ + row * 16 + g, tl.sum(h * dy, 1) * beta * (1. - beta))
        tl.store(DA + row, tl.sum(u * dy) * alpha * (1. - .5 * alpha))


@triton.jit
def _project_backward(Q, W, DZ, DA, DQ, Parts, N, D: tl.constexpr, R: tl.constexpr, C: tl.constexpr):
    tile, split = tl.program_id(0), tl.program_id(1)
    row = split * R + tl.arange(0, R)
    col = tile * C + tl.arange(0, C)
    g = tl.arange(0, 16)
    idx = row[:, None] * D + col[None, :]
    mask = (row[:, None] < N) & (col[None, :] < D)
    q = tl.load(Q + idx, mask, 0.).to(tl.float32)
    w = tl.load(W + g[:, None] * D + col[None, :], col[None, :] < D, 0.).to(tl.float32)
    wa = tl.load(W + 16 * D + col, col < D, 0.).to(tl.float32)
    dz = tl.load(DZ + row[:, None] * 16 + g[None, :], row[:, None] < N, 0.)
    da = tl.load(DA + row, row < N, 0.)
    # Accumulate both contributions before rounding the shared input gradient.
    dq = tl.dot(dz, w, input_precision="ieee") + da[:, None] * wa[None, :]
    tl.store(DQ + idx, dq, mask)
    offset = (split * 17 + g) * (D + 1)
    last = (split * 17 + 16) * (D + 1)
    dw = tl.dot(tl.trans(dz), q, input_precision="ieee")
    tl.store(Parts + offset[:, None] + col[None, :], dw, col[None, :] < D)
    tl.store(Parts + last + col, tl.sum(da[:, None] * q, 0), col < D)
    if tile == 0:
        tl.store(Parts + offset + D, tl.sum(dz, 0))
        tl.store(Parts + last + D, tl.sum(da, 0))


class GatedWrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, q, branch, weight, bias):
        h, q, branch = h.contiguous(), q.contiguous(), branch.contiguous()
        d = h.size(-1)
        n = h.numel() // d
        y = torch.empty_like(h)
        beta = h.new_empty((*h.shape[:-1], 16), dtype=torch.float32)
        alpha = h.new_empty((*h.shape[:-1], 1), dtype=torch.float32)
        _project[(triton.cdiv(n, 32),)](q, weight, bias, beta, n, d, 32, 64)
        ctx.shape = d // 16, triton.next_power_of_2(d // 16)
        _write[(n,)](h, q, branch, weight, bias, beta, alpha, y, None, None, None, None, None, *ctx.shape)
        ctx.save_for_backward(h, q, branch, weight, beta, alpha)
        ctx.mark_non_differentiable(beta, alpha)
        ctx.set_materialize_grads(False)
        return y, beta, alpha

    @staticmethod
    def backward(ctx, dy, _dbeta, _dalpha):
        h, q, branch, weight, beta, alpha = ctx.saved_tensors
        n, d = alpha.numel(), h.size(-1)
        dh, dq, du = torch.empty_like(h), torch.empty_like(q), torch.empty_like(branch)
        dz, da = torch.empty_like(beta), torch.empty_like(alpha)
        _write[(n,)](h, None, branch, None, None, beta, alpha, None, dy.contiguous(), dh, du, dz, da, *ctx.shape)
        parts = beta.new_empty((triton.cdiv(n, 64), 17, d + 1))
        _project_backward[(triton.cdiv(d, 64), parts.size(0))](q, weight, dz, da, dq, parts, n, d, 64, 64)
        grad = parts.sum(0)
        return dh, dq, du, grad[:, :d].contiguous(), grad[:, d].contiguous()
