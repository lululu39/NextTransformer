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
def _write(H, U, Gates, Y, DY, DH, DU, DZ, WIDTH: tl.constexpr, BLOCK: tl.constexpr,
           Q=None, StepW=None, StepB=None, Scale=None, Step=None, DStep=None):
    row = tl.program_id(0)
    g = tl.arange(0, 16)
    j = tl.arange(0, BLOCK)
    idx = (row * 16 + g[:, None]) * WIDTH + j[None, :]
    mask = j[None, :] < WIDTH
    h = tl.load(H + idx, mask, 0.).to(tl.float32)
    u = tl.load(U + idx, mask, 0.).to(tl.float32)
    k = row * 32 + g
    beta = tl.load(Gates + k)
    eta = tl.load(Gates + k + 16)
    if Step is not None:
        q = tl.load(Q + idx, mask, 0.).to(tl.float32)
        w = tl.load(StepW + g[:, None] * WIDTH + j[None, :], mask, 0.).to(tl.float32)
        dot = tl.sum(q * w)
        if DY is None:
            alpha = 2. * tl.sigmoid(dot * tl.load(Scale) + tl.load(StepB))
            tl.store(Step + row, alpha)
        else:
            alpha = tl.load(Step + row)
        raw = u
        u *= alpha
    if DY is None:
        tl.store(Y + idx, tl.fma(beta[:, None], h, eta[:, None] * u), mask)
    else:
        dy = tl.load(DY + idx, mask, 0.).to(tl.float32)
        tl.store(DH + idx, beta[:, None] * dy, mask)
        du = eta[:, None] * dy
        if Step is not None:
            dz = tl.sum(du * raw) * alpha * (1. - .5 * alpha)
            tl.store(DStep + row * 2, dz)
            tl.store(DStep + row * 2 + 1, dz * dot)
            du *= alpha
        tl.store(DU + idx, du, mask)
        tl.store(DZ + k, tl.sum(h * dy, 1) * beta * (1. - beta))
        tl.store(DZ + k + 16, tl.sum(u * dy, 1) * eta * (1. - .5 * eta))


@triton.jit
def _project_backward(Q, W, DZ, DQ, Parts, N, D: tl.constexpr, R: tl.constexpr, C: tl.constexpr,
                      StepW=None, Scale=None, DStep=None, StepParts=None):
    tile, split = tl.program_id(0), tl.program_id(1)
    row = split * R + tl.arange(0, R)
    col = tile * C + tl.arange(0, C)
    k = tl.arange(0, 32)
    idx = row[:, None] * D + col[None, :]
    mask = (row[:, None] < N) & (col[None, :] < D)
    q = tl.load(Q + idx, mask, 0.).to(tl.float32)
    w = tl.load(W + k[:, None] * D + col[None, :], col[None, :] < D, 0.).to(tl.float32)
    dz = tl.load(DZ + row[:, None] * 32 + k[None, :], row[:, None] < N, 0.)
    dq = tl.dot(dz, w, input_precision="ieee")
    if StepW is not None:
        # Fold the rank-one contribution into dq before its BF16 rounding.
        dlogit = tl.load(DStep + row * 2, row < N, 0.) * tl.load(Scale)
        step_w = tl.load(StepW + col, col < D, 0.)
        dq += dlogit[:, None] * step_w[None, :]
        tl.store(StepParts + split * D + col, tl.sum(dlogit[:, None] * q, 0), col < D)
    tl.store(DQ + idx, dq, mask)
    offset = (split * 32 + k) * (D + 1)
    dw = tl.dot(tl.trans(dz), q, input_precision="ieee")
    tl.store(Parts + offset[:, None] + col[None, :], dw, col[None, :] < D)
    if tile == 0:
        tl.store(Parts + offset + D, tl.sum(dz, 0))


class DualWrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, q, branch, weight, bias, step_weight=None, step_bias=None, scale=None):
        h, q, branch = h.contiguous(), q.contiguous(), branch.contiguous()
        d = h.size(-1)
        n = h.numel() // d
        y = torch.empty_like(h)
        gates = h.new_empty((*h.shape[:-1], 32), dtype=torch.float32)
        _project[(triton.cdiv(n, 32),)](q, weight, bias, gates, n, d, 32, 64)
        ctx.shape = d // 16, triton.next_power_of_2(d // 16)
        alpha = gates.new_empty((*h.shape[:-1], 1)) if step_weight is not None else None
        _write[(n,)](h, branch, gates, y, None, None, None, None, *ctx.shape,
                     q if alpha is not None else None, step_weight, step_bias, scale, alpha)
        ctx.save_for_backward(h, q, branch, weight, gates, step_weight, scale, alpha)
        ctx.set_materialize_grads(False)
        if alpha is not None:
            ctx.mark_non_differentiable(gates, alpha)
            return y, gates, alpha
        ctx.mark_non_differentiable(gates)
        return y, gates

    @staticmethod
    def backward(ctx, dy, *_):
        h, q, branch, weight, gates, step_weight, scale, alpha = ctx.saved_tensors
        n, d = gates.numel() // 32, h.size(-1)
        dh, dq, du = torch.empty_like(h), torch.empty_like(q), torch.empty_like(branch)
        dz = torch.empty_like(gates)
        ds = gates.new_empty((n, 2)) if alpha is not None else None
        _write[(n,)](h, branch, gates, None, dy.contiguous(), dh, du, dz, *ctx.shape,
                     q if alpha is not None else None, step_weight, None, scale, alpha, ds)
        parts = gates.new_empty((triton.cdiv(n, 64), 32, d + 1))
        # Narrow the channel tile to avoid spilling both FP32 products on H100.
        # Keep 64 rows and four warps to preserve the bias reduction order.
        cols = 16
        grid = (triton.cdiv(d, cols), parts.size(0))
        step_parts = gates.new_empty((parts.size(0), d)) if alpha is not None else None
        _project_backward[grid](q, weight, dz, dq, parts, n, d, 64, cols,
                                step_weight, scale, ds, step_parts, num_warps=4)
        grad = parts.sum(0)
        grads = (dh, dq, du, grad[:, :d].contiguous(), grad[:, d].contiguous())
        if alpha is None:
            return grads
        db, dscale = ds.sum(0).split(1)
        return (*grads, step_parts.sum(0, keepdim=True), db, dscale)
