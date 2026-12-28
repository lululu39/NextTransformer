"""Low-rank channel gates. Recompute gates in backward without saving full gate tensors."""
import torch
import triton
import triton.language as tl


@triton.jit
def _gate(x, w, b):
    logits = tl.dot(x, tl.trans(w)).to(tl.bfloat16)
    return tl.sigmoid(logits.to(tl.float32) + b[None, :])


@triton.jit
def _observe(stats, group, x, valid, BINS: tl.constexpr):
    # x is in [0, 1] for both gates. Alpha's displayed interval is [0, 2].
    counts, moments, low, high = stats
    bins = tl.minimum((x * BINS).to(tl.int32), BINS - 1)
    hist = tl.histogram(tl.reshape(bins, (bins.numel,)), 1024,
                        mask=tl.reshape(valid & (x >= 0.) & (x <= 1.), (bins.numel,)))
    j = tl.arange(0, 1024)
    tl.atomic_add(counts + group * BINS + j, hist, mask=(j < BINS) & (hist != 0), sem="relaxed")
    val = tl.where(valid, x, 0.).to(tl.float64)
    tl.atomic_add(moments + 2 * group, tl.sum(val), sem="relaxed")
    tl.atomic_add(moments + 2 * group + 1, tl.sum(val * val), sem="relaxed")
    tl.atomic_min(low + group, tl.min(tl.where(valid, x, 1.)), sem="relaxed")
    tl.atomic_max(high + group, tl.max(tl.where(valid, x, 0.)), sem="relaxed")


@triton.jit
def _forward(H, X, U, W, B, Y, Stats, N, D: tl.constexpr, R: tl.constexpr, M: tl.constexpr, C: tl.constexpr):
    tile = tl.program_id(0)
    row = tl.program_id(1) * M + tl.arange(0, M)
    j = tl.arange(0, C)
    if Stats is None:
        col = tile * C + j
        live = col < D
    else:
        # Preserve the previous 16 reporting slices, with no sharing of gate values.
        col = tile * (D // 16) + j
        live = j < D // 16
    k = tl.arange(0, R)
    xoff = row[:, None] * (2 * R) + k[None, :]
    woff = col[:, None] * R + k[None, :]
    xb = tl.load(X + xoff, row[:, None] < N, 0.)
    wb = tl.load(W + woff, live[:, None], 0.)
    xa = tl.load(X + xoff + R, row[:, None] < N, 0.)
    wa = tl.load(W + woff + D * R, live[:, None], 0.)
    beta = _gate(xb, wb, tl.load(B + col, live, 0.).to(tl.float32))
    write = _gate(xa, wa, tl.load(B + D + col, live, 0.).to(tl.float32))
    offset = row[:, None] * D + col[None, :]
    valid = (row[:, None] < N) & live[None, :]
    h = tl.load(H + offset, valid, 0.).to(tl.float32)
    u = tl.load(U + offset, valid, 0.).to(tl.float32)
    tl.store(Y + offset, tl.fma(beta, h, (2. * write) * u), valid)
    if Stats is not None:
        _observe(Stats[0], tile, beta, valid, 1000)
        _observe(Stats[1], tile, write, valid, 1000)


@triton.jit
def _backward(H, U, X, W, B, DY, DH, DU, DX, DW, DB, N, D: tl.constexpr, R: tl.constexpr,
              M: tl.constexpr, C: tl.constexpr, CHUNK: tl.constexpr):
    # One block owns a channel tile for a chunk of tokens and one of the two gates.
    # Recompute logits in registers, accumulating dW and db across the chunk.
    tile, chunk, gate = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    col = tile * C + tl.arange(0, C)
    k = tl.arange(0, R)
    woff = (gate * D + col[:, None]) * R + k[None, :]
    w = tl.load(W + woff, col[:, None] < D, 0.)
    b = tl.load(B + gate * D + col, col < D, 0.).to(tl.float32)
    dw = tl.full((C, R), 0., tl.float32)
    db = tl.full((C,), 0., tl.float32)
    src = H if gate == 0 else U
    dest = DH if gate == 0 else DU
    scale = (gate + 1).to(tl.float32)
    for i in range(0, CHUNK, M):
        row = chunk * CHUNK + i + tl.arange(0, M)
        xoff = row[:, None] * (2 * R) + gate * R + k[None, :]
        x = tl.load(X + xoff, row[:, None] < N, 0.)
        offset = row[:, None] * D + col[None, :]
        mask = (row[:, None] < N) & (col[None, :] < D)
        dy = tl.load(DY + offset, mask, 0.).to(tl.float32)
        s = _gate(x, w, b)
        value = tl.load(src + offset, mask, 0.).to(tl.float32)
        dg = dy * (s * scale)
        tl.store(dest + offset, dg, mask)
        dz = dg * value * (1. - s)
        db += tl.sum(dz, 0)
        z = dz.to(tl.bfloat16)
        dw = tl.dot(tl.trans(z), x, dw)
        dx = tl.dot(z, w)
        tl.store(DX + tile * N * (2 * R) + xoff, dx, row[:, None] < N)
    tl.store(DW + chunk * 2 * D * R + woff, dw, col[:, None] < D)
    tl.store(DB + (chunk * 2 + gate) * D + col, db, col < D)


class ChannelWrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, x, branch, up, bias, stats):
        h, x, branch = h.contiguous(), x.contiguous(), branch.contiguous()
        n, d = h.numel() // h.size(-1), h.size(-1)
        w = up.to(h.dtype)
        out = torch.empty_like(h)
        rows, cols = (32, 128) if stats is not None else (min(64, 2 * w.size(-1)), 64)
        grid = (16 if stats is not None else triton.cdiv(d, cols), triton.cdiv(n, rows))
        _forward[grid](h, x, branch, w, bias, out, stats, n, d, w.size(-1), rows, cols)
        ctx.save_for_backward(h, x, branch, w, bias)
        return out

    @staticmethod
    def backward(ctx, dy):
        h, x, branch, w, bias = ctx.saved_tensors
        d = h.size(-1)
        n = h.numel() // d
        dh, du = torch.empty_like(h), torch.empty_like(branch)
        rank = w.size(-1)
        cols, chunk = 64, 1024
        tiles, chunks = triton.cdiv(d, cols), triton.cdiv(n, chunk)
        dx = x.new_empty((tiles, n, 2 * rank), dtype=torch.float32)
        dw = x.new_empty((chunks, 2, d, rank), dtype=torch.float32)
        db = x.new_empty((chunks, 2, d), dtype=torch.float32)
        _backward[(tiles, chunks, 2)](h, branch, x, w, bias, dy.contiguous(), dh, du, dx, dw, db,
                                     n, d, rank, 64, cols, chunk, num_warps=4, num_stages=1)
        return dh, dx.sum(0).view_as(x).to(x.dtype), du, dw.sum(0), db.sum(0), None
