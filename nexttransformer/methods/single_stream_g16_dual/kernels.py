"""One D-to-32 projection and a grouped BF16 update, with FP32 gate math."""
import torch
import triton
import triton.language as tl


@triton.jit
def _project(Q, W, B, Gates, N, D: tl.constexpr, R: tl.constexpr, C: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    k = tl.arange(0, 32)
    acc = tl.full((R, 32), 0., tl.float32)
    for tile in range(tl.cdiv(D, C)):
        col = tile * C + tl.arange(0, C)
        q = tl.load(Q + row[:, None] * D + col[None, :],
                    (row[:, None] < N) & (col[None, :] < D), 0.).to(tl.float32)
        w = tl.load(W + k[:, None] * D + col[None, :], col[None, :] < D, 0.).to(tl.float32)
        acc = tl.dot(q, tl.trans(w), acc, input_precision="ieee")
    b = tl.load(B + k).to(tl.float32)
    gates = tl.sigmoid(acc + b[None, :]) * tl.where(k < 16, 1., 2.)[None, :]
    tl.store(Gates + row[:, None] * 32 + k[None, :], gates, row[:, None] < N)


@triton.jit
def _write(H, U, Gates, Y, DY, DH, DU, DZ, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    g = tl.arange(0, 16)
    j = tl.arange(0, BLOCK)
    idx = (row * 16 + g[:, None]) * WIDTH + j[None, :]
    mask = j[None, :] < WIDTH
    h = tl.load(H + idx, mask, 0.).to(tl.float32)
    u = tl.load(U + idx, mask, 0.).to(tl.float32)
    k = row * 32 + g
    beta = tl.load(Gates + k)
    alpha = tl.load(Gates + k + 16)
    if DY is None:
        tl.store(Y + idx, tl.fma(beta[:, None], h, alpha[:, None] * u), mask)
    else:
        dy = tl.load(DY + idx, mask, 0.).to(tl.float32)
        tl.store(DH + idx, beta[:, None] * dy, mask)
        tl.store(DU + idx, alpha[:, None] * dy, mask)
        tl.store(DZ + k, tl.sum(h * dy, 1) * beta * (1. - beta))
        tl.store(DZ + k + 16, tl.sum(u * dy, 1) * alpha * (1. - .5 * alpha))


@triton.jit
def _project_backward(Q, W, DZ, DQ, Parts, N, D: tl.constexpr, R: tl.constexpr, C: tl.constexpr):
    tile, split = tl.program_id(0), tl.program_id(1)
    row = split * R + tl.arange(0, R)
    col = tile * C + tl.arange(0, C)
    k = tl.arange(0, 32)
    idx = row[:, None] * D + col[None, :]
    mask = (row[:, None] < N) & (col[None, :] < D)
    q = tl.load(Q + idx, mask, 0.).to(tl.float32)
    w = tl.load(W + k[:, None] * D + col[None, :], col[None, :] < D, 0.).to(tl.float32)
    dz = tl.load(DZ + row[:, None] * 32 + k[None, :], row[:, None] < N, 0.)
    tl.store(DQ + idx, tl.dot(dz, w, input_precision="ieee"), mask)
    offset = (split * 32 + k) * (D + 1)
    dw = tl.dot(tl.trans(dz), q, input_precision="ieee")
    tl.store(Parts + offset[:, None] + col[None, :], dw, col[None, :] < D)
    if tile == 0:
        tl.store(Parts + offset + D, tl.sum(dz, 0))


class DualWrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, q, branch, weight, bias):
        h, q, branch = h.contiguous(), q.contiguous(), branch.contiguous()
        d = h.size(-1)
        n = h.numel() // d
        y = torch.empty_like(h)
        gates = h.new_empty((*h.shape[:-1], 32), dtype=torch.float32)
        _project[(triton.cdiv(n, 32),)](q, weight, bias, gates, n, d, 32, 64)
        ctx.shape = d // 16, triton.next_power_of_2(d // 16)
        _write[(n,)](h, branch, gates, y, None, None, None, None, *ctx.shape)
        ctx.save_for_backward(h, q, branch, weight, gates)
        ctx.mark_non_differentiable(gates)
        ctx.set_materialize_grads(False)
        return y, gates

    @staticmethod
    def backward(ctx, dy, _):
        h, q, branch, weight, gates = ctx.saved_tensors
        n, d = gates.numel() // 32, h.size(-1)
        dh, dq, du = torch.empty_like(h), torch.empty_like(q), torch.empty_like(branch)
        dz = torch.empty_like(gates)
        _write[(n,)](h, branch, gates, None, dy.contiguous(), dh, du, dz, *ctx.shape)
        parts = gates.new_empty((triton.cdiv(n, 64), 32, d + 1))
        # Narrow the channel tile to avoid spilling both FP32 products on H100.
        # Keep 64 rows and four warps to preserve the bias reduction order.
        cols = 16
        grid = (triton.cdiv(d, cols), parts.size(0))
        _project_backward[grid](q, weight, dz, dq, parts, n, d, 64, cols, num_warps=4)
        grad = parts.sum(0)
        return dh, dq, du, grad[:, :d].contiguous(), grad[:, d].contiguous()
