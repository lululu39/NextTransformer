"""Full-channel FP32 gate projection and fused BF16 grouped skip update."""
import torch
import triton
import triton.language as tl


@triton.jit
def _project(Q, W, B, Beta, N, D: tl.constexpr, R: tl.constexpr, C: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    g = tl.arange(0, 16)
    acc = tl.full((R, 16), 0., tl.float32)
    for tile in range(tl.cdiv(D, C)):
        col = tile * C + tl.arange(0, C)
        q = tl.load(Q + row[:, None] * D + col[None, :],
                    (row[:, None] < N) & (col[None, :] < D), 0.).to(tl.float32)
        w = tl.load(W + g[:, None] * D + col[None, :], col[None, :] < D, 0.).to(tl.float32)
        acc = tl.dot(q, tl.trans(w), acc, input_precision="ieee")
    b = tl.load(B + g).to(tl.float32)
    tl.store(Beta + row[:, None] * 16 + g[None, :], tl.sigmoid(acc + b[None, :]), row[:, None] < N)


@triton.jit
def _skip(H, U, Beta, Y, DZ, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    # Each program processes all 16 groups of one token. In backward U is dy.
    g = tl.program_id(0) * 16 + tl.arange(0, 16)
    j = tl.arange(0, BLOCK)
    idx = g[:, None] * WIDTH + j[None, :]
    mask = j[None, :] < WIDTH
    h = tl.load(H + idx, mask, 0.).to(tl.float32)
    u = tl.load(U + idx, mask, 0.).to(tl.float32)
    beta = tl.load(Beta + g)
    if DZ is None:
        tl.store(Y + idx, tl.fma(beta[:, None], h, u), mask)
    else:
        tl.store(Y + idx, beta[:, None] * u, mask)
        tl.store(DZ + g, tl.sum(h * u, 1) * beta * (1. - beta))


@triton.jit
def _project_backward(Q, W, DZ, DQ, Parts, N, D: tl.constexpr, R: tl.constexpr, C: tl.constexpr):
    tile, split = tl.program_id(0), tl.program_id(1)
    row = split * R + tl.arange(0, R)
    col = tile * C + tl.arange(0, C)
    g = tl.arange(0, 16)
    idx = row[:, None] * D + col[None, :]
    mask = (row[:, None] < N) & (col[None, :] < D)
    q = tl.load(Q + idx, mask, 0.).to(tl.float32)
    w = tl.load(W + g[:, None] * D + col[None, :], col[None, :] < D, 0.).to(tl.float32)
    dz = tl.load(DZ + row[:, None] * 16 + g[None, :], row[:, None] < N, 0.)
    tl.store(DQ + idx, tl.dot(dz, w, input_precision="ieee"), mask)
    offset = (split * 16 + g) * (D + 1)
    dw = tl.dot(tl.trans(dz), q, input_precision="ieee")
    tl.store(Parts + offset[:, None] + col[None, :], dw, col[None, :] < D)
    if tile == 0:
        tl.store(Parts + offset + D, tl.sum(dz, 0))


class GroupAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, q, branch, weight, bias):
        h, q, branch = h.contiguous(), q.contiguous(), branch.contiguous()
        d = h.size(-1)
        n = h.numel() // d
        y = torch.empty_like(h)
        beta = h.new_empty((*h.shape[:-1], 16), dtype=torch.float32)
        _project[(triton.cdiv(n, 32),)](q, weight, bias, beta, n, d, 32, 64)
        ctx.shape = d // 16, triton.next_power_of_2(d // 16)
        _skip[(n,)](h, branch, beta, y, None, *ctx.shape)
        ctx.save_for_backward(h, q, weight, beta)
        ctx.mark_non_differentiable(beta)
        ctx.set_materialize_grads(False)
        return y, beta

    @staticmethod
    def backward(ctx, dy, _):
        h, q, weight, beta = ctx.saved_tensors
        n, d = beta.numel() // 16, h.size(-1)
        dh, dq, dz = torch.empty_like(h), torch.empty_like(q), torch.empty_like(beta)
        _skip[(n,)](h, dy.contiguous(), beta, dh, dz, *ctx.shape)
        parts = beta.new_empty((triton.cdiv(n, 64), 16, d + 1))
        _project_backward[(triton.cdiv(d, 64), parts.size(0))](q, weight, dz, dq, parts, n, d, 64, 64)
        grad = parts.sum(0)
        return dh, dq, dy, grad[:, :d].contiguous(), grad[:, d].contiguous()
