"""Single D-to-49 projection, grouped read and raw-branch write. FP32 gate math."""
import torch
import triton
import triton.language as tl


@triton.jit
def _project(X, W, B, S, Gates, N, R: tl.constexpr, D: tl.constexpr):
    r = tl.program_id(0) * R + tl.arange(0, R)
    k = tl.arange(0, 64)
    acc = tl.full((R, 64), 0., tl.float32)
    for tile in range(1536 // D):
        col = tile * D + tl.arange(0, D)
        x = tl.load(X + r[:, None] * 1536 + col[None, :], r[:, None] < N, 0.).to(tl.float32)
        w = tl.load(W + k[:, None] * 1536 + col[None, :], k[:, None] < 49, 0.).to(tl.float32)
        acc = tl.dot(x, tl.trans(w), acc, input_precision="ieee")
    z = acc * tl.where(k == 48, tl.load(S), 1.)[None, :] + tl.load(B + k, k < 49, 0.)[None, :]
    gates = tl.sigmoid(z) * tl.where(k < 16, 1., 2.)[None, :]
    tl.store(Gates + r[:, None] * 49 + k[None, :], gates, (r[:, None] < N) & (k[None, :] < 49))


@triton.jit
def _read(X, Gates, Q, DQ, DC, DZ):
    row = tl.program_id(0)
    g = tl.arange(0, 16)
    col = tl.arange(0, 128)
    off = (row * 16 + g[:, None]) * 96 + col[None, :]
    mask = col[None, :] < 96
    x = tl.load(X + off, mask, 0.).to(tl.float32)
    mu = tl.load(Gates + row * 49 + 32 + g)
    if DQ is None:
        tl.store(Q + off, x * mu[:, None], mask)
    else:
        dq = tl.load(DQ + off, mask, 0.).to(tl.float32)
        dmu = tl.sum(dq * x, 1)
        for family in tl.static_range(3):
            i = row * 49 + family * 16 + g
            gate = tl.load(Gates + i)
            dc = tl.load(DC + i)
            if family == 2:
                dc += dmu
            tl.store(DZ + i, dc * gate * (1. - gate * (1. if family == 0 else .5)))
        a = tl.load(Gates + row * 49 + 48)
        tl.store(DZ + row * 49 + 48, tl.load(DC + row * 49 + 48) * a * (1. - .5 * a))


@triton.jit
def _write(H, F, C, Y, DY, DH, DF, DC):
    r = tl.program_id(0)
    g = tl.arange(0, 16)
    j = tl.arange(0, 128)
    off = (r * 16 + g[:, None]) * 96 + j[None, :]
    mask = j[None, :] < 96
    h = tl.load(H + off, mask, 0.).to(tl.float32)
    f = tl.load(F + off, mask, 0.).to(tl.float32)
    beta = tl.load(C + r * 49 + g)
    eta = tl.load(C + r * 49 + 16 + g)
    alpha = tl.load(C + r * 49 + 48)
    u = alpha * f
    if DY is None:
        tl.store(Y + off, tl.fma(beta[:, None], h, eta[:, None] * u), mask)
    else:
        dy = tl.load(DY + off, mask, 0.).to(tl.float32)
        du = eta[:, None] * dy
        tl.store(DH + off, beta[:, None] * dy, mask)
        tl.store(DF + off, alpha * du, mask)
        tl.store(DC + r * 49 + g, tl.sum(h * dy, 1))
        tl.store(DC + r * 49 + 16 + g, tl.sum(u * dy, 1))
        tl.store(DC + r * 49 + 32 + g, 0.)
        tl.store(DC + r * 49 + 48, tl.sum(du * f))


@triton.jit
def _back(X, W, S, C, DQ, DZ, DX, Parts, N, R: tl.constexpr, D: tl.constexpr):
    tile, split = tl.program_id(0), tl.program_id(1)
    r = split * R + tl.arange(0, R)
    col = tile * D + tl.arange(0, D)
    k = tl.arange(0, 64)
    idx = r[:, None] * 1536 + col[None, :]
    valid = r[:, None] < N
    x = tl.load(X + idx, valid, 0.).to(tl.float32)
    dq = tl.load(DQ + idx, valid, 0.).to(tl.float32)
    # Each 16- or 32-channel tile belongs to a single 96-channel read group.
    mu = tl.load(C + r * 49 + 32 + tile * D // 96, r < N, 0.)
    dz = tl.load(DZ + r[:, None] * 49 + k[None, :], valid & (k[None, :] < 49), 0.)
    w = tl.load(W + k[:, None] * 1536 + col[None, :], k[:, None] < 49, 0.)
    w *= tl.where(k == 48, tl.load(S), 1.)[:, None]
    dx = tl.dot(dz, w, input_precision="ieee")
    tl.store(DX + idx, dx + mu[:, None] * dq, valid)
    dw = tl.dot(tl.trans(dz), x, input_precision="ieee")
    base = (split * 49 + k) * 1537
    tl.store(Parts + base[:, None] + col[None, :], dw, k[:, None] < 49)
    if tile == 0:
        tl.store(Parts + base + 1536, tl.sum(dz, 0), k < 49)


class ProjectRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, scale):
        x = x.contiguous()
        n = x.numel() // 1536
        gates = x.new_empty((*x.shape[:-1], 49), dtype=torch.float32)
        q = torch.empty_like(x)
        _project[(triton.cdiv(n, 64),)](x, weight, bias, scale, gates, n, 64, 32, num_warps=4)
        _read[(n,)](x, gates, q, None, None, None, num_warps=8)
        ctx.save_for_backward(x, weight, scale, gates)
        return q, gates

    @staticmethod
    def backward(ctx, dq, dc):
        x, w, scale, gates = ctx.saved_tensors
        n = x.numel() // 1536
        dq = dq.contiguous()
        dx, dz = torch.empty_like(x), torch.empty_like(gates)
        _read[(n,)](x, gates, None, dq, dc.contiguous(), dz, num_warps=2)
        parts = gates.new_empty((triton.cdiv(n, 32), 49, 1537))
        _back[(48, parts.size(0))](x, w, scale, gates, dq, dz, dx, parts, n, 32, 32, num_warps=4)
        grad = parts.sum(0)
        dw, db = grad[:, :1536].contiguous(), grad[:, 1536].contiguous()
        ds = (dw[48] * w[48]).sum().view(1)
        dw[48].mul_(scale)
        return dx, dw, db, ds


class Write(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, f, gates):
        h, f = h.contiguous(), f.contiguous()
        y = torch.empty_like(h)
        _write[(h.numel() // 1536,)](h, f, gates, y, None, None, None, None, num_warps=8)
        ctx.save_for_backward(h, f, gates)
        return y

    @staticmethod
    def backward(ctx, dy):
        h, f, gates = ctx.saved_tensors
        dh, df, dc = map(torch.empty_like, ctx.saved_tensors)
        _write[(h.numel() // 1536,)](h, f, gates, None, dy.contiguous(), dh, df, dc, num_warps=8)
        return dh, df, dc
