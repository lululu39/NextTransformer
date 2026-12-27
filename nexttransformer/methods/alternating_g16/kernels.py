"""Full-width G16 gates fused into the skip update, with FP32 reductions."""
import torch
import triton
import triton.language as tl


@triton.jit
def _update(H, Q, F, W, B, Y, Beta, D: tl.constexpr, BLOCK: tl.constexpr, PARITY: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    idx = row * D + j
    mask = j < D
    q = tl.load(Q + idx, mask, 0.).to(tl.float32)
    h = tl.load(H + idx, mask, 0.).to(tl.float32)
    f = tl.load(F + idx, mask, 0.).to(tl.float32)
    group = j // (D // 16)
    scale = tl.full((BLOCK,), 1., tl.float32)
    for k in tl.static_range(8):
        w = tl.load(W + k * D + j, mask, 0.).to(tl.float32)
        beta = tl.sigmoid(tl.sum(q * w, 0) + tl.load(B + k).to(tl.float32))
        tl.store(Beta + row * 8 + k, beta)
        scale = tl.where(group == 2 * k + PARITY, beta, scale)
    tl.store(Y + idx, tl.fma(scale, h, f), mask)


@triton.jit
def _back(H, Beta, DY, DH, DZ, D: tl.constexpr, WIDTH: tl.constexpr, PARITY: tl.constexpr):
    # Reduce only gated channels. Identity groups pass the upstream gradient unchanged.
    row = tl.program_id(0)
    k = tl.arange(0, 8)
    col = tl.arange(0, WIDTH)
    g = 2 * k + PARITY
    idx = row * D + g[:, None] * (D // 16) + col[None, :]
    other = row * D + (g ^ 1)[:, None] * (D // 16) + col[None, :]
    mask = col[None, :] < D // 16
    beta = tl.load(Beta + row * 8 + k)
    h = tl.load(H + idx, mask, 0.).to(tl.float32)
    dy = tl.load(DY + idx, mask, 0.).to(tl.float32)
    dz = tl.sum(dy * h, 1) * beta * (1. - beta)
    tl.store(DZ + row * 8 + k, dz)
    tl.store(DH + idx, dy * beta[:, None], mask)
    tl.store(DH + other, tl.load(DY + other, mask, 0.), mask)


@triton.jit
def _projection(Q, W, DZ, DQ, P, N, D: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr):
    # Reuse each logit gradient for dq, partial dW and partial db.
    tile, split = tl.program_id(0), tl.program_id(1)
    r = split * ROWS + tl.arange(0, ROWS)
    c = tile * COLS + tl.arange(0, COLS)
    idx = r[:, None] * D + c[None, :]
    mask = (r[:, None] < N) & (c[None, :] < D)
    q = tl.load(Q + idx, mask, 0.).to(tl.float32)
    dq = tl.full((ROWS, COLS), 0., tl.float32)
    for k in tl.static_range(8):
        dz = tl.load(DZ + r * 8 + k, r < N, 0.)
        w = tl.load(W + k * D + c, c < D, 0.).to(tl.float32)
        dq += dz[:, None] * w[None, :]
        offset = (split * 8 + k) * (D + 1)
        tl.store(P + offset + c, tl.sum(q * dz[:, None], 0), c < D)
        if tile == 0:
            tl.store(P + offset + D, tl.sum(dz, 0))
    tl.store(DQ + idx, dq, mask)


class AlternatingAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, q, branch, weight, bias, parity):
        h, q, branch = h.contiguous(), q.contiguous(), branch.contiguous()
        d = h.size(-1)
        ctx.grid = (h.numel() // d,)
        ctx.parity = parity
        y = torch.empty_like(h)
        beta = h.new_empty((*h.shape[:-1], 8), dtype=torch.float32)
        _update[ctx.grid](h, q, branch, weight, bias, y, beta, d, triton.next_power_of_2(d), parity, num_warps=2)
        ctx.save_for_backward(h, q, weight, beta)
        ctx.mark_non_differentiable(beta)
        ctx.set_materialize_grads(False)
        return y, beta

    @staticmethod
    def backward(ctx, dy, _):
        h, q, w, beta = ctx.saved_tensors
        n, d = ctx.grid[0], h.size(-1)
        dh, dq, dz = torch.empty_like(h), torch.empty_like(q), torch.empty_like(beta)
        _back[ctx.grid](h, beta, dy.contiguous(), dh, dz, d, triton.next_power_of_2(d // 16),
                        ctx.parity, num_warps=2)
        parts = beta.new_empty((triton.cdiv(n, 64), 8, d + 1))
        _projection[(triton.cdiv(d, 64), parts.size(0))](q, w, dz, dq, parts, n, d, 64, 64)
        grad = parts.sum(0)
        return dh, dq, dy, grad[:, :d].contiguous(), grad[:, d].contiguous(), None
