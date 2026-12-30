"""Low-rank gate expansion in the read/write tiles, with FP32 bottlenecks."""
import torch
import triton
import triton.language as tl

from nexttransformer.methods.single_stream_g16_dual_step_read.kernels import _split, _tc_weight_grad
from nexttransformer.methods.single_stream_lr64.kernels import _observe


@triton.jit
def _down(X, W, B, S, Z, N, M: tl.constexpr):
    r = tl.program_id(0) * M + tl.arange(0, M)
    k = tl.arange(0, 64)
    acc = tl.full((M, 64), 0., tl.float32)
    for t in range(12):
        j = t * 128 + tl.arange(0, 128)
        x = tl.load(X + r[:, None] * 1536 + j[None, :], r[:, None] < N, 0.)
        w = tl.load(W + k[:, None] * 1536 + j[None, :], k[:, None] < 49, 0.)
        acc = tl.dot(x, tl.trans(w.to(tl.bfloat16)), acc)
    # Only row 48 gets its bias and activation here.
    val = tl.where(k[None, :] == 48, 2. * tl.sigmoid(acc * tl.load(S) + tl.load(B)), acc)
    tl.store(Z + r[:, None] * 49 + k[None, :], val, (r[:, None] < N) & (k[None, :] < 49))


@triton.jit
def _up(z, w, bias):
    # The G16 dot has an FP32 accumulator. Keep its low bits through the
    # second GEMM so a one-hot row copies it exactly, including near zero.
    hi, mid, lo = _split(z)
    u = tl.trans(w.to(tl.bfloat16))
    y = tl.dot(lo, u)
    y = tl.dot(mid, u, y)
    y = tl.dot(hi, u, y)
    return tl.sigmoid(y + bias[None, :])


@triton.jit
def _apply(X, F, Z, U, V, B, E, Y, Stats, N, M: tl.constexpr, C: tl.constexpr):
    tile = tl.program_id(0)
    r = tl.program_id(1) * M + tl.arange(0, M)
    j = tl.arange(0, C)
    if Stats is None:
        col = tile * C + j
        live = col < 1536
    else:
        col = tile * 96 + j
        live = j < 96
    k = tl.arange(0, 16)
    wi = col[:, None] * 16 + k[None, :]
    ri = r[:, None] * 49 + k[None, :]
    off = r[:, None] * 1536 + col[None, :]
    valid = (r[:, None] < N) & live[None, :]
    x = tl.load(X + off, valid, 0.).to(tl.float32)
    u = tl.load(U + wi, live[:, None], 0.)
    if F is None:
        z = tl.load(Z + ri + 32, r[:, None] < N, 0.)
        mu = _up(z, u, tl.load(B + col, live, 0.))
        tl.store(Y + off, (2. * mu) * x, valid)
        if Stats is not None:
            _observe(Stats[2], tile, mu, valid, 1000)
    else:
        zb = tl.load(Z + ri, r[:, None] < N, 0.)
        ze = tl.load(Z + ri + 16, r[:, None] < N, 0.)
        v = tl.load(V + wi, live[:, None], 0.)
        beta = _up(zb, u, tl.load(B + col, live, 0.))
        eta = _up(ze, v, tl.load(E + col, live, 0.))
        alpha = tl.load(Z + r * 49 + 48, r < N, 0.)
        f = tl.load(F + off, valid, 0.).to(tl.float32)
        tl.store(Y + off, tl.fma(beta, x, (2. * eta) * (alpha[:, None] * f)), valid)
        if Stats is not None:
            _observe(Stats[0], tile, beta, valid, 1000)
            _observe(Stats[1], tile, eta, valid, 1000)


@triton.jit
def _up_grad(X, Z, B, U, DY, DX, DZ, DU, DB, DA, N, G: tl.constexpr,
             M: tl.constexpr, CHUNK: tl.constexpr, WIDTH: tl.constexpr):
    # Each tile owns 64 channels, each with its own U row and bias.
    tile, part = tl.program_id(0), tl.program_id(1)
    j = tl.arange(0, WIDTH)
    col = tile * WIDTH + j
    k = tl.arange(0, 16)
    idx = col[:, None] * 16 + k[None, :]
    w = tl.load(U + idx).to(tl.bfloat16)
    bias = tl.load(B + col)
    du = tl.full((WIDTH, 16), 0., tl.float32)
    db = tl.full((WIDTH,), 0., tl.float32)
    for t in range(0, CHUNK, M):
        r = part * CHUNK + t + tl.arange(0, M)
        z = tl.load(Z + r[:, None] * 49 + G * 16 + k[None, :], r[:, None] < N, 0.)
        off = r[:, None] * 1536 + col[None, :]
        valid = r[:, None] < N
        dy = tl.load(DY + off, valid, 0.).to(tl.float32)
        x = tl.load(X + off, valid, 0.).to(tl.float32)
        a = _up(z, w, bias)
        direct = dy * (a if G == 0 else 2. * a)
        if G == 1:
            alpha = tl.load(Z + r * 49 + 48, r < N, 0.)
            tl.store(DA + tile * N + r, tl.sum(direct * x, 1), r < N)
            x *= alpha[:, None]
            tl.store(DX + off, alpha[:, None] * direct, valid)
        else:
            tl.store(DX + off, direct, valid)
        dl = (dy * x) * ((a if G == 0 else 2. * a) * (1. - a))
        db += tl.sum(dl, 0)
        grad = dl.to(tl.bfloat16)
        du = tl.dot(tl.trans(grad), z.to(tl.bfloat16), du)
        dz = tl.dot(grad, w)
        tl.store(DZ + (tile * N + r[:, None]) * 16 + k[None, :], dz, r[:, None] < N)
    tl.store(DU + part * 1536 * 16 + idx, du)
    tl.store(DB + part * 1536 + col, db)


@triton.jit
def _compact(P, DZ, DAlpha, N, G: tl.constexpr, M: tl.constexpr):
    r = tl.program_id(0) * M + tl.arange(0, M)
    k = tl.arange(0, 16)
    c = tl.arange(0, 32)
    p = tl.load(P + (c[:, None, None] * N + r[None, :, None]) * 16 + k[None, None, :],
                (c[:, None, None] < 24) & (r[None, :, None] < N), 0.)
    tl.store(DZ + r[:, None] * 49 + G * 16 + k[None, :], tl.sum(p, 0), r[:, None] < N)
    if G == 1:
        a = tl.load(DAlpha + c[:, None] * N + r[None, :], (c[:, None] < 24) & (r[None, :] < N), 0.)
        tl.store(DZ + r * 49 + 48, tl.sum(a, 0), r < N)


@triton.jit
def _down_dx(W, Scale, DZ, Direct, DX, N, M: tl.constexpr):
    r = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.program_id(1) * 128 + tl.arange(0, 128)
    k = tl.arange(0, 64)
    dz = tl.load(DZ + r[:, None] * 49 + k[None, :], (r[:, None] < N) & (k[None, :] < 49), 0.)
    w = tl.load(W + k[:, None] * 1536 + j[None, :], k[:, None] < 49, 0.)
    w *= tl.where(k == 48, tl.load(Scale), 1.)[:, None]
    dx = tl.dot(dz.to(tl.bfloat16), w.to(tl.bfloat16))
    off = r[:, None] * 1536 + j[None, :]
    tl.store(DX + off, dx + tl.load(Direct + off, r[:, None] < N, 0.), r[:, None] < N)


def _expand(x, f, z, u, v, b, e, stats):
    n = x.numel() // 1536
    out = torch.empty_like(x)
    cols = 128 if stats is not None else 64
    grid = (16 if stats is not None else 1536 // cols, triton.cdiv(n, 32))
    _apply[grid](x, f, z, u, v, b, e, out, stats, n, 32, cols, num_warps=4)
    return out


def _adjoint(x, z, bias, up, dy, dz, family):
    n = x.numel() // 1536
    chunk = 512
    parts = triton.cdiv(n, chunk)
    dx = torch.empty_like(x, dtype=torch.float32 if family == 2 else x.dtype)
    pu = up.new_empty(parts, 1536, 16)
    pb = bias.new_empty(parts, 1536)
    pa = bias.new_empty(24, n) if family == 1 else None
    pz = bias.new_empty(24, n, 16)
    _up_grad[(24, parts)](x, z, bias, up, dy, dx, pz, pu, pb, pa, n, family, 64, chunk, 64,
                          num_warps=4, num_stages=3)
    _compact[(triton.cdiv(n, 16),)](pz, dz, pa, n, family, 16, num_warps=4)
    return dx, pu.sum(0), pb.sum(0)


class Read(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, alpha_bias, scale, um, bm, stats):
        x = x.contiguous()
        n = x.numel() // 1536
        z = w.new_empty((*x.shape[:-1], 49))
        _down[(triton.cdiv(n, 128),)](x, w, alpha_bias, scale, z, n, 128, num_warps=8, num_stages=3)
        q = _expand(x, None, z, um, None, bm, None, stats)
        ctx.save_for_backward(x, w, scale, um, bm, z)
        return q, z

    @staticmethod
    def backward(ctx, dq, dc):
        x, w, scale, um, bm, z = ctx.saved_tensors
        n = x.numel() // 1536
        dz = dc.clone(memory_format=torch.contiguous_format)
        direct, du, db = _adjoint(x, z, bm, um, dq.contiguous(), dz, 2)
        a = z[..., 48]
        dz[..., 48].mul_(a * (1. - .5 * a))
        da = dz[..., 48].sum().view(1)
        dx = torch.empty_like(x)
        _down_dx[(triton.cdiv(n, 64), 12)](w, scale, dz, direct, dx, n, 64, num_warps=4)
        parts = w.new_empty(triton.cdiv(n, 512), 49, 1536)
        _tc_weight_grad[(12, parts.size(0))](x, None, dz, parts, n, 32, 128, 512, True,
                                             num_warps=4, num_stages=3)
        dw = parts.sum(0)
        ds = (dw[48] * w[48]).sum().view(1)
        dw[48].mul_(scale)
        return dx, dw, da, ds, du, db, None


class Write(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, f, z, ub, ue, bb, be, stats):
        h, f = h.contiguous(), f.contiguous()
        y = _expand(h, f, z, ub, ue, bb, be, stats)
        ctx.save_for_backward(h, f, z, ub, ue, bb, be)
        return y

    @staticmethod
    def backward(ctx, dy):
        h, f, z, ub, ue, bb, be = ctx.saved_tensors
        dz = torch.zeros_like(z)
        dy = dy.contiguous()
        dh, dub, dbb = _adjoint(h, z, bb, ub, dy, dz, 0)
        df, due, dbe = _adjoint(f, z, be, ue, dy, dz, 1)
        return dh, df, dz, dub, due, dbb, dbe, None
