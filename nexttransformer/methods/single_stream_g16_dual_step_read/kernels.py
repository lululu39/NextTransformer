"""Grouped residual writes fused with the next pre-norm. FP32 or tensor-core gates."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flash_residuals.ops.common._primitives import _bf, _block_tree, _dot_lanes, _sq_lanes


@triton.jit
def _split(x):
    # Keep the two successive rounding residuals for FP32 gate parameters.
    hi = x.to(tl.bfloat16)
    err = x - hi.to(tl.float32)
    mid = err.to(tl.bfloat16)
    lo = (err - mid.to(tl.float32)).to(tl.bfloat16)
    return hi, mid, lo


@triton.jit
def _project(X, W, B, S, Gates, N, R: tl.constexpr, D: tl.constexpr, TC: tl.constexpr):
    r = tl.program_id(0) * R + tl.arange(0, R)
    k = tl.arange(0, 64)
    acc = tl.full((R, 64), 0., tl.float32)
    for tile in range(1536 // D):
        col = tile * D + tl.arange(0, D)
        x = tl.load(X + r[:, None] * 1536 + col[None, :], r[:, None] < N, 0.)
        w = tl.load(W + k[:, None] * 1536 + col[None, :], k[:, None] < 49, 0.).to(tl.float32)
        if TC:
            hi, mid, lo = _split(w)
            # Keep the small correction terms out of the running high-order sum.
            low = tl.dot(x, tl.trans(lo))
            low = tl.dot(x, tl.trans(mid), low)
            acc += tl.dot(x, tl.trans(hi), low)
        else:
            acc = tl.dot(x.to(tl.float32), tl.trans(w), acc, input_precision="ieee")
    z = acc * tl.where(k == 48, tl.load(S), 1.)[None, :] + tl.load(B + k, k < 49, 0.)[None, :]
    gates = tl.sigmoid(z) * tl.where(k < 16, 1., 2.)[None, :]
    tl.store(Gates + r[:, None] * 49 + k[None, :], gates, (r[:, None] < N) & (k[None, :] < 49))


@triton.jit
def _read(X, Gates, Q, DQ, DC, DZ, Inv):
    row = tl.program_id(0)
    g = tl.arange(0, 16)
    col = tl.arange(0, 128)
    off = (row * 16 + g[:, None]) * 96 + col[None, :]
    mask = col[None, :] < 96
    x = tl.load(X + off, mask, 0.).to(tl.float32)
    if Inv is not None:
        x = _bf(x * tl.load(Inv + row))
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
def _write_norm(H, F, C, Y, X, Inv, EPS: tl.constexpr):
    r = tl.program_id(0)
    lane = tl.arange(0, 512)
    alpha = tl.load(C + r * 49 + 48)
    # Match ATen's 128-lane BF16 reduction and round the state before normalization.
    state = tl.zeros((1, 128), tl.float32)
    for t in tl.static_range(3):
        j = t * 512 + lane
        off = r * 1536 + j
        h = tl.load(H + off).to(tl.float32)
        f = tl.load(F + off).to(tl.float32)
        beta = tl.load(C + r * 49 + j // 96)
        eta = tl.load(C + r * 49 + 16 + j // 96)
        y = _bf(tl.fma(beta, h, eta * (alpha * f)))
        tl.store(Y + off, y)
        state = _sq_lanes(tl.reshape(y, (1, 512)), state, 128)
        if t == 0:
            y0 = y
        elif t == 1:
            y1 = y
        else:
            y2 = y
    var = tl.div_rn(_block_tree(state, 128), 1536.)
    inv = tl.reshape(libdevice.rsqrt(var + EPS), ())
    tl.store(Inv + r, inv)
    tl.store(X + r * 1536 + lane, y0 * inv)
    tl.store(X + r * 1536 + 512 + lane, y1 * inv)
    tl.store(X + r * 1536 + 1024 + lane, y2 * inv)


@triton.jit
def _rms_dot(G, X, r, inv):
    s = tl.zeros((1, 128), tl.float32)
    rs = tl.full((1, 128), 1., tl.float32) * inv
    for t in tl.static_range(3):
        idx = r * 1536 + t * 512 + tl.arange(0, 512)
        g = tl.load(G + idx).to(tl.float32)
        x = tl.load(X + idx).to(tl.float32)
        s = _dot_lanes(tl.reshape(g, (1, 512)), tl.reshape(x, (1, 512)), rs, s, 128)
    return tl.reshape(_block_tree(s, 128),())


@triton.jit
def _write(H, F, C, Y, Inv, DY, DX, DH, DF, DC):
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
    if DH is None:
        # Final site: the model head handles its own RMSNorm.
        tl.store(Y + off, tl.fma(beta[:, None], h, eta[:, None] * u), mask)
    else:
        if DY is not None:
            dy = tl.load(DY + off, mask, 0.).to(tl.float32)
        else:
            dy = tl.full((16, 128), 0., tl.float32)
        if DX is not None:
            inv = tl.load(Inv + r)
            y = tl.load(Y + off, mask, 0.).to(tl.float32)
            dx = tl.load(DX + off, mask, 0.).to(tl.float32)
            dot = _rms_dot(DX, Y, r, inv)
            dy = _bf(dy + _bf((1536. * dx - libdevice.mul_rn(y * inv, dot)) * (tl.div_rn(1., 1536.) * inv)))
        du = eta[:, None] * dy
        tl.store(DH + off, beta[:, None] * dy, mask)
        tl.store(DF + off, alpha * du, mask)
        tl.store(DC + r * 49 + g, tl.sum(h * dy, 1))
        tl.store(DC + r * 49 + 16 + g, tl.sum(u * dy, 1))
        tl.store(DC + r * 49 + 32 + g, 0.)
        tl.store(DC + r * 49 + 48, tl.sum(du * f))


@triton.jit
def _fp32_backward(X, W, S, C, DQ, DZ, DX, Parts, Inv, N, R: tl.constexpr, D: tl.constexpr):
    tile, split = tl.program_id(0), tl.program_id(1)
    r = split * R + tl.arange(0, R)
    col = tile * D + tl.arange(0, D)
    k = tl.arange(0, 64)
    idx = r[:, None] * 1536 + col[None, :]
    valid = r[:, None] < N
    x = tl.load(X + idx, valid, 0.).to(tl.float32)
    if Inv is not None:
        x = _bf(x * tl.load(Inv + r, r < N, 0.)[:, None])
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


@triton.jit
def _tc_input_grad(W, S, C, DQ, DZ, DX, N, R: tl.constexpr, D: tl.constexpr):
    r = tl.program_id(0) * R + tl.arange(0, R)
    tile = tl.program_id(1)
    col = tile * D + tl.arange(0, D)
    k = tl.arange(0, 64)
    valid = r[:, None] < N
    dz = tl.load(DZ + r[:, None] * 49 + k[None, :], valid & (k[None, :] < 49), 0.)
    w = tl.load(W + k[:, None] * 1536 + col[None, :], k[:, None] < 49, 0.).to(tl.float32)
    w *= tl.where(k == 48, tl.load(S), 1.)[:, None]
    # Accumulate the six products through second order, smallest terms first.
    a, b, c = _split(dz)
    x, y, z = _split(w)
    dx = tl.dot(c, x)
    dx = tl.dot(b, y, dx)
    dx = tl.dot(a, z, dx)
    dx = tl.dot(b, x, dx)
    dx = tl.dot(a, y, dx)
    dx = tl.dot(a, x, dx)
    idx = r[:, None] * 1536 + col[None, :]
    dq = tl.load(DQ + idx, valid, 0.).to(tl.float32)
    # A 128-column tile covers parts of two adjacent 96-channel groups.
    first = tile * D // 96
    mu = tl.load(C + r * 49 + 32 + first, r < N, 0.)[:, None]
    tl.static_assert(D == 128)
    other = tl.load(C + r * 49 + 33 + first, (r < N) & (first < 15), 0.)
    mu = tl.where(col[None, :] >= (first + 1) * 96, other[:, None], mu)
    tl.store(DX + idx, dx + mu * dq, valid)


@triton.jit
def _tc_weight_grad(X, Inv, DZ, Parts, N, R: tl.constexpr, D: tl.constexpr, SPLIT: tl.constexpr):
    tile, split = tl.program_id(0), tl.program_id(1)
    col = tile * D + tl.arange(0, D)
    k = tl.arange(0, 64)
    dw = tl.full((64, D), 0., tl.float32)
    for i in range(0, SPLIT, R):
        r = split * SPLIT + i + tl.arange(0, R)
        valid = r[:, None] < N
        idx = r[:, None] * 1536 + col[None, :]
        x = tl.load(X + idx, valid, 0.)
        if Inv is not None:
            inv = tl.load(Inv + r, r < N, 0.)
            x = (x.to(tl.float32) * inv[:, None]).to(tl.bfloat16)
        dz = tl.load(DZ + r[:, None] * 49 + k[None, :], valid & (k[None, :] < 49), 0.)
        hi, mid, lo = _split(dz)
        low = tl.dot(tl.trans(lo), x)
        low = tl.dot(tl.trans(mid), x, low)
        dw += tl.dot(tl.trans(hi), x, low)
    tl.store(Parts + (split * 49 + k[:, None]) * 1536 + col[None, :], dw, k[:, None] < 49)


class ProjectRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, scale, h=None, inv=None, tensor_cores=False):
        x = x.contiguous()
        n = x.numel() // 1536
        gates = x.new_empty((*x.shape[:-1], 49), dtype=torch.float32)
        q = torch.empty_like(x)
        ctx.tensor_cores = tensor_cores
        if tensor_cores:
            _project[(triton.cdiv(n, 128),)](x, weight, bias, scale, gates, n, 128, 128, True,
                                              num_warps=8, num_stages=3)
        else:
            _project[(triton.cdiv(n, 64),)](x, weight, bias, scale, gates, n, 64, 16, False, num_warps=2)
        _read[(n,)](x, gates, q, None, None, None, None, num_warps=8)
        # h is already saved by the update. Recover x tile by tile in backward.
        ctx.save_for_backward(x if inv is None else h, weight, scale, gates, inv)
        return q, gates

    @staticmethod
    def backward(ctx, dq, dc):
        x, w, scale, gates, inv = ctx.saved_tensors
        n = x.numel() // 1536
        dq = dq.contiguous()
        dx, dz = torch.empty_like(x), torch.empty_like(gates)
        _read[(n,)](x, gates, None, dq, dc.contiguous(), dz, inv, num_warps=2)
        if ctx.tensor_cores:
            _tc_input_grad[(triton.cdiv(n, 64), 12)](w, scale, gates, dq, dz, dx, n, 64, 128, num_warps=4)
            parts = gates.new_empty((triton.cdiv(n, 512), 49, 1536))
            _tc_weight_grad[(12, parts.size(0))](x, inv, dz, parts, n, 32, 128, 512,
                                                 num_warps=4, num_stages=3)
            dw, db = parts.sum(0), dz.sum(0)
        else:
            parts = gates.new_empty((triton.cdiv(n, 32), 49, 1537))
            _fp32_backward[(48, parts.size(0))](x, w, scale, gates, dq, dz, dx, parts, inv, n, 32, 32,
                                                 num_warps=4)
            grad = parts.sum(0)
            dw, db = grad[:, :1536].contiguous(), grad[:, 1536].contiguous()
        ds = (dw[48] * w[48]).sum().view(1)
        dw[48].mul_(scale)
        return dx, dw, db, ds, None, None, None


class Write(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, f, gates, prepare_next=False):
        h, f = h.contiguous(), f.contiguous()
        y = torch.empty_like(h)
        x = torch.empty_like(y) if prepare_next else None
        inv = gates.new_empty(h.numel() // 1536) if prepare_next else None
        if prepare_next:
            _write_norm[(h.numel() // 1536,)](h, f, gates, y, x, inv, torch.finfo(torch.float32).eps, num_warps=4)
        else:
            _write[(h.numel() // 1536,)](h, f, gates, y, None, None, None, None, None, None, num_warps=8)
        ctx.save_for_backward(h, f, gates, y if prepare_next else None, inv)
        ctx.set_materialize_grads(False)
        if prepare_next:
            ctx.mark_non_differentiable(inv)
            return y, x, inv
        return y

    @staticmethod
    def backward(ctx, dy, dx=None, _=None):
        h, f, gates, y, inv = ctx.saved_tensors
        dh, df, dc = map(torch.empty_like, (h, f, gates))
        _write[(h.numel() // 1536,)](h, f, gates, y, inv, None if dy is None else dy.contiguous(),
                                      None if dx is None else dx.contiguous(), dh, df, dc, num_warps=8)
        return dh, df, dc, None
