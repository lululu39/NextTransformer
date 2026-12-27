"""Fused scalar gate and residual addition. The branch already consumes q = RMSNorm(h)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _update(H, Q, F, W, B, Y, Beta, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    idx = row * D + j
    mask = j < D
    q = tl.load(Q + idx, mask, 0.).to(tl.float32)
    w = tl.load(W + j, mask, 0.).to(tl.float32)
    h = tl.load(H + idx, mask, 0.).to(tl.float32)
    f = tl.load(F + idx, mask, 0.).to(tl.float32)
    beta = tl.sigmoid(tl.sum(q * w, 0) + tl.load(B).to(tl.float32))
    tl.store(Beta + row, beta)
    tl.store(Y + idx, tl.fma(beta, h, f), mask)


@triton.jit
def _back(H, W, Beta, DY, DH, DQ, DZ, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    idx = row * D + j
    mask = j < D
    h = tl.load(H + idx, mask, 0.).to(tl.float32)
    w = tl.load(W + j, mask, 0.).to(tl.float32)
    dy = tl.load(DY + idx, mask, 0.).to(tl.float32)
    beta = tl.load(Beta + row)
    dz = tl.sum(dy * h, 0) * beta * (1. - beta)
    tl.store(DH + idx, dy * beta, mask)
    tl.store(DQ + idx, dz * w, mask)
    tl.store(DZ + row, dz)


@triton.jit
def _partials(Q, DZ, P, N, D: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr):
    # Reduce contiguous rows without a full FP32 copy of q or atomic updates.
    tile = tl.program_id(0)
    split = tl.program_id(1)
    r = split * ROWS + tl.arange(0, ROWS)
    c = tile * COLS + tl.arange(0, COLS)
    q = tl.load(Q + r[:, None] * D + c[None, :], (r[:, None] < N) & (c[None, :] < D), 0.)
    dz = tl.load(DZ + r, r < N, 0.)
    dw = tl.sum(q.to(tl.float32) * dz[:, None], 0)
    tl.store(P + split * (D + 1) + c, dw, c < D)
    if tile == 0:
        tl.store(P + split * (D + 1) + D, tl.sum(dz, 0))


class GatedAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, q, branch, weight, bias):
        h, q, branch = h.contiguous(), q.contiguous(), branch.contiguous()
        d = h.size(-1)
        ctx.grid = (h.numel() // d,)
        ctx.shape = d, triton.next_power_of_2(d)
        y = torch.empty_like(h)
        beta = h.new_empty((*h.shape[:-1], 1), dtype=torch.float32)
        _update[ctx.grid](h, q, branch, weight, bias, y, beta, *ctx.shape, num_warps=2)
        ctx.save_for_backward(h, q, weight, beta)
        ctx.mark_non_differentiable(beta)
        ctx.set_materialize_grads(False)
        return y, beta

    @staticmethod
    def backward(ctx, dy, _):
        h, q, w, beta = ctx.saved_tensors
        n, d = beta.numel(), h.size(-1)
        dh, dq, dz = torch.empty_like(h), torch.empty_like(q), torch.empty_like(beta)
        _back[ctx.grid](h, w, beta, dy.contiguous(), dh, dq, dz, *ctx.shape, num_warps=2)
        parts = beta.new_empty((triton.cdiv(n, 64), d + 1))
        _partials[(triton.cdiv(d, 128), parts.size(0))](q, dz, parts, n, d, 64, 128)
        grad = parts.sum(0)
        return dh, dq, dy, grad[:d].view_as(w), grad[d:]
