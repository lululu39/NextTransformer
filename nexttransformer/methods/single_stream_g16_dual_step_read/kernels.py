"""Grouped residual writes fused with the next pre-norm. FP32 or tensor-core gates."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flash_residuals.ops.common._primitives import _bf, _block_tree, _dot_lanes, _sq_lanes


# Power-of-two reductions of 512-row weight tiles and 1024-row bias tiles.
BOUNDARY_ROWS = (1024, 2048, 4096, 8192, 16384)
_WEIGHT_TILES = tl.constexpr(49 * 6)
_REDUCTION_TILES = tl.constexpr(49 * 6 + 1 + 13)


@triton.jit
def _split(x):
    # Keep the two successive rounding residuals for FP32 gate parameters.
    hi = x.to(tl.bfloat16)
    err = x - hi.to(tl.float32)
    mid = err.to(tl.bfloat16)
    lo = (err - mid.to(tl.float32)).to(tl.bfloat16)
    return hi, mid, lo


@triton.jit
def _project(X, W, B, S, Gates, N, R: tl.constexpr, D: tl.constexpr, TC: tl.constexpr,
             DIRECT: tl.constexpr = False):
    r = tl.program_id(0) * R + tl.arange(0, R)
    k = tl.arange(0, 64)
    acc = tl.full((R, 64), 0., tl.float32)
    for tile in range(1536 // D):
        col = tile * D + tl.arange(0, D)
        x = tl.load(X + r[:, None] * 1536 + col[None, :], r[:, None] < N, 0.)
        w = tl.load(W + k[:, None] * 1536 + col[None, :], k[:, None] < 49, 0.).to(tl.float32)
        if DIRECT:
            acc = tl.dot(x, tl.trans(w.to(tl.bfloat16)), acc)
        elif TC:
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
def _write(H, F, C, Y, Inv, DY, DX, DH, DF, DC, OFFSET: tl.constexpr = 0):
    r = tl.program_id(0) - OFFSET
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
def _tc_input_grad(W, S, C, DQ, DZ, DX, N, R: tl.constexpr, D: tl.constexpr, DIRECT: tl.constexpr = False):
    r = tl.program_id(0) * R + tl.arange(0, R)
    tile = tl.program_id(1)
    col = tile * D + tl.arange(0, D)
    k = tl.arange(0, 64)
    valid = r[:, None] < N
    dz = tl.load(DZ + r[:, None] * 49 + k[None, :], valid & (k[None, :] < 49), 0.)
    w = tl.load(W + k[:, None] * 1536 + col[None, :], k[:, None] < 49, 0.).to(tl.float32)
    w *= tl.where(k == 48, tl.load(S), 1.)[:, None]
    if DIRECT:
        dx = tl.dot(dz.to(tl.bfloat16), w.to(tl.bfloat16))
    else:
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
def _tc_weight_grad(X, Inv, DZ, Parts, N, R: tl.constexpr, D: tl.constexpr, SPLIT: tl.constexpr,
                    DIRECT: tl.constexpr = False):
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
        if DIRECT:
            dw = tl.dot(tl.trans(dz.to(tl.bfloat16)), x, dw)
        else:
            hi, mid, lo = _split(dz)
            low = tl.dot(tl.trans(lo), x)
            low = tl.dot(tl.trans(mid), x, low)
            dw += tl.dot(tl.trans(hi), x, low)
    tl.store(Parts + (split * 49 + k[:, None]) * 1536 + col[None, :], dw, k[:, None] < 49)


def _projection_grads(x, inv, w, scale, gates, dq, dz, dx, direct):
    n = x.numel() // 1536
    _tc_input_grad[(triton.cdiv(n, 64), 12)](w, scale, gates, dq, dz, dx, n, 64, 128, direct, num_warps=4)
    parts = gates.new_empty((triton.cdiv(n, 512), 49, 1536))
    _tc_weight_grad[(12, parts.size(0))](x, inv, dz, parts, n, 32, 128, 512, direct,
                                         num_warps=4, num_stages=3)
    return parts


class ProjectRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, scale, h=None, inv=None, tensor_cores=False, direct=False):
        x = x.contiguous()
        n = x.numel() // 1536
        gates = x.new_empty((*x.shape[:-1], 49), dtype=torch.float32)
        q = torch.empty_like(x)
        ctx.tensor_cores = tensor_cores or direct
        ctx.direct = direct
        if ctx.tensor_cores:
            _project[(triton.cdiv(n, 128),)](x, weight, bias, scale, gates, n, 128, 128, True, direct,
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
            parts = _projection_grads(x, inv, w, scale, gates, dq, dz, dx, ctx.direct)
            dw, db = parts.sum(0), dz.sum(0)
        else:
            parts = gates.new_empty((triton.cdiv(n, 32), 49, 1537))
            _fp32_backward[(48, parts.size(0))](x, w, scale, gates, dq, dz, dx, parts, inv, n, 32, 32,
                                                 num_warps=4)
            grad = parts.sum(0)
            dw, db = grad[:, :1536].contiguous(), grad[:, 1536].contiguous()
        ds = (dw[48] * w[48]).sum().view(1)
        dw[48].mul_(scale)
        return dx, dw, db, ds, None, None, None, None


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


@triton.jit
def _finish_boundary(H, F, Prev, Y, Inv, DY, DX, DH, DF, DPrev,
                     Parts, DZ, W, Scale, DW, DB, DS, N: tl.constexpr):
    # Independent reductions share the residual backward launch. Schedule them
    # first to hide the long reductions behind the 1,024+ token programs.
    pid = tl.program_id(0)
    splits = tl.arange(0, N // 512)
    if pid < _WEIGHT_TILES:  # 49 rows of six 256-channel tiles
        row = pid // 6
        col = (pid % 6) * 256 + tl.arange(0, 256)
        grad = tl.sum(tl.load(Parts + (splits[:, None] * 49 + row) * 1536 + col[None, :]), 0)
        tl.store(DW + row * 1536 + col, grad * tl.where(row == 48, tl.load(Scale), 1.))
    elif pid == _WEIGHT_TILES:
        # The scale gradient consumes the unscaled last row. Re-reduce it
        # locally instead of synchronizing with the programs that write DW.
        j = tl.arange(0, 256)
        ds = tl.full((256,), 0., tl.float32)
        for tile in tl.static_range(6):
            offset = 48 * 1536 + tile * 256 + j
            last = tl.sum(tl.load(Parts + splits[:, None] * (49 * 1536) + offset[None, :]), 0)
            ds += last * tl.load(W + offset)
        tl.store(DS, tl.sum(ds, 0))
    elif pid < _REDUCTION_TILES:  # 13 tiles of four bias entries
        k = (pid - _WEIGHT_TILES - 1) * 4 + tl.arange(0, 4)
        r = tl.arange(0, 1024)
        db = tl.full((1024, 4), 0., tl.float32)
        for i in range(N // 1024):
            db += tl.load(DZ + (i * 1024 + r[:, None]) * 49 + k[None, :], k[None, :] < 49, 0.)
        tl.store(DB + k, tl.sum(db, 0), k < 49)
    else:
        _write(H, F, Prev, Y, Inv, DY, DX, DH, DF, DPrev, _REDUCTION_TILES)


class Boundary(torch.autograd.Function):
    """One internal write + next read, retaining y instead of its normalized copy."""

    @staticmethod
    def forward(ctx, h, f, prev, w, b, scale):
        from .boundary import launch

        n = h.numel() // 1536
        if (not h.is_cuda or n not in BOUNDARY_ROWS or h.shape != f.shape or h.size(-1) != 1536
                or prev.shape != (*h.shape[:-1], 49) or w.shape != (49, 1536) or b.shape != (49,)
                or scale.shape != (1,) or h.dtype != torch.bfloat16 or f.dtype != h.dtype
                or any(t.dtype != torch.float32 for t in (prev, w, b, scale))
                or any(t.device != h.device or not t.is_contiguous() for t in (f, prev, w, b, scale))
                or not h.is_contiguous() or any(t.data_ptr() % 8 for t in (h, f, w))):
            raise ValueError("Invalid packed G16 boundary inputs")
        y, q = torch.empty_like(h), torch.empty_like(h)
        gates, inv = torch.empty_like(prev), prev.new_empty(n)
        launch(h, f, prev, w, b, scale, y, q, gates, inv)
        # Autograd would otherwise launch a fill for the unused inverse-RMS gradient.
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(inv)
        ctx.save_for_backward(h, f, prev, y, inv, w, scale, gates)
        return q, gates, y, inv

    @staticmethod
    def backward(ctx, dq, dc, dy, _):
        h, f, prev, y, inv, w, scale, gates = ctx.saved_tensors
        n = inv.numel()
        dq = torch.zeros_like(y) if dq is None else dq.contiguous()
        dc = torch.zeros_like(gates) if dc is None else dc.contiguous()
        dy = None if dy is None else dy.contiguous()
        dx, dz = torch.empty_like(y), torch.empty_like(gates)
        _read[(n,)](y, gates, None, dq, dc, dz, inv, num_warps=2)
        parts = _projection_grads(y, inv, w, scale, gates, dq, dz, dx, True)
        dh, df, dprev = map(torch.empty_like, (h, f, prev))
        dw, db, ds = torch.empty_like(w), gates.new_empty(49), torch.empty_like(scale)
        _finish_boundary[(n + _REDUCTION_TILES.value,)](h, f, prev, y, inv, dy, dx, dh, df, dprev,
                                     parts, dz, w, scale, dw, db, ds, n, num_warps=8)
        return dh, df, dprev, dw, db, ds
