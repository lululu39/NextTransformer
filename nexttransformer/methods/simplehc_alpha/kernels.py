"""Fused step and output scaling with FP32 dot products and BF16 state boundaries."""
import torch
import triton
import triton.language as tl


@triton.jit
def _scale(Q, U, W, B, S, Y, A, DY, DA, DQ, DU, Grad):
    row = tl.program_id(0)
    j = tl.arange(0, 2048)
    mask = j < 1536
    index = row * 1536 + j
    q = tl.load(Q + index, mask, 0.).to(tl.float32)
    u = tl.load(U + index, mask, 0.).to(tl.float32)
    w = tl.load(W + j, mask, 0.).to(tl.float32)
    s = tl.load(S)
    dot = tl.sum(q * w, 0)
    if DY is None:
        alpha = 2. * tl.sigmoid(s * dot + tl.load(B))
        tl.store(A + row, alpha)
        tl.store(Y + index, alpha * u, mask)
    else:
        alpha = tl.load(A + row)
        dy = tl.load(DY + index, mask, 0.).to(tl.float32)
        da = tl.sum(dy * u, 0)
        if DA is not None:
            da += tl.load(DA + row)
        dz = da * alpha * (1. - .5 * alpha)
        tl.store(DU + index, alpha * dy, mask)
        tl.store(DQ + index, (dz * s) * w, mask)
        tl.store(Grad + row * 2, dz)
        tl.store(Grad + row * 2 + 1, dz * dot)


@triton.jit
def _weight_partial(Q, Grad, S, Out, N, R: tl.constexpr, D: tl.constexpr):
    row = tl.program_id(1) * R + tl.arange(0, R)
    col = tl.program_id(0) * D + tl.arange(0, D)
    q = tl.load(Q + row[:, None] * 1536 + col[None, :], row[:, None] < N, 0.).to(tl.float32)
    g = tl.load(Grad + row * 2, row < N, 0.) * tl.load(S)
    tl.store(Out + tl.program_id(1) * 1536 + col, tl.sum(q * g[:, None], 0))


class Scale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, u, weight, bias, scale):
        ctx.set_materialize_grads(False)
        q, u = q.contiguous(), u.contiguous()
        y = torch.empty_like(u)
        alpha = q.new_empty((*q.shape[:-1], 1), dtype=torch.float32)
        _scale[(alpha.numel(),)](q, u, weight, bias, scale, y, alpha, None, None, None, None, None, num_warps=2)
        ctx.save_for_backward(q, u, weight, scale, alpha)
        return y, alpha

    @staticmethod
    def backward(ctx, dy, da):
        q, u, weight, scale, alpha = ctx.saved_tensors
        n = alpha.numel()
        dq, du = torch.empty_like(q), torch.empty_like(u)
        grad = alpha.new_empty((n, 2))
        dy = dy.contiguous() if dy is not None else torch.zeros_like(u)
        da = da.contiguous() if da is not None else None
        _scale[(n,)](q, u, weight, None, scale, None, alpha, dy, da, dq, du, grad, num_warps=2)
        splits = triton.cdiv(n, 128)
        partial = alpha.new_empty((splits, 1536))
        _weight_partial[(24, splits)](q, grad, scale, partial, n, 128, 64, num_warps=4)
        db, ds = grad.sum(0).split(1)
        return dq, du, partial.sum(0, keepdim=True), db, ds
