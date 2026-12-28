"""Single-pass BF16 folds and their backward, saving two bits per element."""
import torch
import triton
import triton.language as tl


@triton.jit
def _forward(H, U, Y, Codes, Counts, N, BLOCK: tl.constexpr, BINS: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    h = tl.load(H + idx, idx < N, 0.).to(tl.float32)
    u = tl.load(U + idx, idx < N, 0.).to(tl.float32)
    # Keep the BF16 intermediate rounding of the eager addition and bounds.
    x = (2. * h).to(tl.bfloat16).to(tl.float32)
    b = (.5 * tl.abs(u)).to(tl.bfloat16).to(tl.float32)
    total = (h + u).to(tl.bfloat16).to(tl.float32)
    y = total - tl.minimum(tl.maximum(x, -b), b)
    tl.store(Y + idx, y, idx < N)

    if Codes is not None:
        # 0 inside (including ties), 1 outside with u=0, 2/3 same/opposite signs.
        outside = tl.where(u == 0., 1, tl.where((x < 0.) == (u < 0.), 2, 3))
        code = tl.where(tl.abs(x) <= b, 0, outside)
        lo, hi = tl.split(tl.reshape(code, (BLOCK // 2, 2)))
        a, b2 = tl.split(tl.reshape(lo | (hi << 2), (BLOCK // 4, 2)))
        j = pid * (BLOCK // 4) + tl.arange(0, BLOCK // 4)
        tl.store(Codes + j, a | (b2 << 4), j * 4 < N)
    if Counts is not None:
        # Padding is (0, 0) and fails the strict predicate.
        hits = tl.sum((tl.abs(x) < b).to(tl.int32), 0)
        tl.atomic_add(Counts + pid % BINS, hits.to(tl.int64), sem="relaxed")


@triton.jit
def _backward(Codes, DY, DH, DU, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    j = pid * (BLOCK // 4) + tl.arange(0, BLOCK // 4)
    packed = tl.load(Codes + j, j * 4 < N, 0).to(tl.int32)
    pairs = tl.reshape(tl.join(packed, packed >> 4), (BLOCK // 2,))
    code = tl.reshape(tl.join(pairs, pairs >> 2), (BLOCK,)) & 3
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(DY + idx, idx < N, 0.).to(tl.float32)
    # Clamp differentiates its input at equality, neither bound. abs'(0) = 0.
    dh = tl.where(code == 0, -g, g)
    half = (.5 * g).to(tl.bfloat16).to(tl.float32)
    du = g + tl.where(code < 2, 0., tl.where(code == 2, -half, half))
    tl.store(DH + idx, dh, idx < N)
    tl.store(DU + idx, du, idx < N)


BLOCK = 2048
WARPS = 8


class FusedFold(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, u, counts, save):
        y = torch.empty_like(h)
        n = h.numel()
        codes = h.new_empty((triton.cdiv(n, 4),), dtype=torch.uint8) if save else None
        bins = counts.numel() if counts is not None else 1
        grid = (triton.cdiv(n, BLOCK),)
        _forward[grid](h, u, y, codes, counts, n, BLOCK, bins, num_warps=WARPS)
        ctx.save_for_backward(codes)
        return y

    @staticmethod
    def backward(ctx, dy):
        codes, = ctx.saved_tensors
        dy = dy.contiguous()
        dh, du = torch.empty_like(dy), torch.empty_like(dy)
        n = dy.numel()
        _backward[(triton.cdiv(n, BLOCK),)](codes, dy, dh, du, n, BLOCK, num_warps=WARPS)
        return dh, du, None, None
