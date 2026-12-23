"""Fused single-stream Delta correction with FP32 reductions and backward recomputation."""
import torch
import triton
import triton.language as tl

from . import GROUPS, KEY_REL_TOL_SQ


@triton.jit
def _write(H, F, C, OUT, DY, DH, DF, DC, D: tl.constexpr, K: tl.constexpr,
           BLOCK: tl.constexpr, TOL2: tl.constexpr, BWD: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    mask = lane < D
    offset = row.to(tl.int64) * D + lane
    h = tl.load(H + offset, mask, 0.).to(tl.float32)
    f = tl.load(F + offset, mask, 0.).to(tl.float32)
    c = row * K
    eta = tl.load(C + c)
    if K == 1:
        beta = 1.
    else:
        beta = tl.load(C + c + 1 + lane // (D // 16), mask, 0.)
    b = beta * h
    x = h + f
    xx = tl.sum(x * x, 0)
    den = tl.where(xx > 0., xx, 1.)
    r = tl.sum(f * x, 0) / den
    u = f - r * x
    uu = tl.sum(u * u, 0)
    valid = uu > TOL2 * tl.sum(f * f, 0)
    safe = tl.where(valid, uu, 1.)
    pred = tl.where(valid, tl.sum(u * b, 0) / safe, 0.)
    gain = eta * (1. - pred)
    if not BWD:
        tl.store(OUT + offset, b + gain * u, mask)
    else:
        g = tl.load(DY + offset, mask, 0.).to(tl.float32)
        ug = tl.sum(u * g, 0)
        a = tl.where(valid, eta * ug / safe, 0.)
        db = g - a * u
        du = gain * g - a * (b - 2. * pred * u)
        k = tl.sum(du * x, 0) / den
        dx = -r * du - k * (u - r * x)
        tl.store(DH + offset, beta * db + dx, mask)
        tl.store(DF + offset, dx + du - k * x, mask)
        tl.store(DC + c, ug * (1. - pred))
        if K > 1:
            # Pad each 96-channel reduction independently at model width 1536.
            part = lane % (BLOCK // 16)
            pos = (lane // (BLOCK // 16)) * (D // 16) + part
            vals = tl.gather(db * h, pos, axis=0)
            groups = tl.reshape(tl.where(part < D // 16, vals, 0.), (16, BLOCK // 16))
            tl.store(DC + c + 1 + tl.arange(0, 16), tl.sum(groups, 1))


class Write(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, force, gates):
        h, force, gates = h.contiguous(), force.contiguous(), gates.contiguous()
        d, k = h.size(-1), gates.size(-1)
        if d % GROUPS or k not in (1, 1 + GROUPS):
            raise ValueError("Expected a single Delta rate with optional G16 retention")
        ctx.grid = (h.numel() // d,)
        ctx.sizes = d, k, triton.next_power_of_2(d), KEY_REL_TOL_SQ
        out = torch.empty_like(h)
        _write[ctx.grid](h, force, gates, out, None, None, None, None, *ctx.sizes, False, num_warps=2)
        ctx.save_for_backward(h, force, gates)
        return out

    @staticmethod
    def backward(ctx, grad):
        h, force, gates = ctx.saved_tensors
        dh, df, dc = map(torch.empty_like, (h, force, gates))
        _write[ctx.grid](h, force, gates, None, grad.contiguous(), dh, df, dc, *ctx.sizes, True, num_warps=2)
        return dh, df, dc
