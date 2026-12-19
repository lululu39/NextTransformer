"""Fuse the FFN skip, endpoint step, feedback and next attention RMSNorm."""
import torch
import triton
import triton.language as tl


@triton.jit
def _read(h, p, gain, D: tl.constexpr):
    q = (h + gain * (p - h)).to(tl.bfloat16).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(q * q, 0) / D + 1.1920928955078125e-7)
    return q * inv, inv


@triton.jit
def _forward(H, Y, F, G, HN, P, READ, fraction, D: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    idx = tl.program_id(0) * D + lane
    h = tl.load(H + idx, lane < D, 0.).to(tl.float32)
    y = tl.load(Y + idx, lane < D, 0.).to(tl.float32)
    f = tl.load(F + idx, lane < D, 0.).to(tl.float32)
    p = (y + f).to(tl.bfloat16).to(tl.float32)
    hn = (h + fraction * (p - h)).to(tl.bfloat16).to(tl.float32)
    read, _ = _read(hn, p, tl.load(G), D)
    if P is not None:
        tl.store(P + idx, p, lane < D)
    tl.store(HN + idx, hn, lane < D)
    tl.store(READ + idx, read, lane < D)


@triton.jit
def _backward(HN, P, G, DHN, DR, DH, DP, DG, fraction, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    idx = row * D + lane
    hn = tl.load(HN + idx, lane < D, 0.).to(tl.float32)
    p = tl.load(P + idx, lane < D, 0.).to(tl.float32)
    gain = tl.load(G)
    dhn = tl.load(DHN + idx, lane < D, 0.).to(tl.float32)
    dr = tl.load(DR + idx, lane < D, 0.).to(tl.float32)
    read, inv = _read(hn, p, gain, D)
    dq = ((dr - read * (tl.sum(dr * read, 0) / D)) * inv).to(tl.bfloat16).to(tl.float32)
    total = dhn + (1. - gain) * dq
    tl.store(DH + idx, (1. - fraction) * total, lane < D)
    tl.store(DP + idx, fraction * total + gain * dq, lane < D)
    tl.store(DG + row, tl.sum(dq * (p - hn), 0))


class Step(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, y, f, feedback, remaining):
        h, y, f = h.contiguous(), y.contiguous(), f.contiguous()
        d = h.size(-1)
        hn, read = torch.empty_like(h), torch.empty_like(h)
        p = torch.empty_like(h) if any(ctx.needs_input_grad) else None
        ctx.fraction = 1. / remaining
        _forward[(h.numel() // d,)](h, y, f, feedback, hn, p, read, ctx.fraction,
                                   d, triton.next_power_of_2(d), num_warps=4)
        ctx.save_for_backward(hn, p, feedback)
        return hn, read

    @staticmethod
    def backward(ctx, dhn, dr):
        hn, p, feedback = ctx.saved_tensors
        d = hn.size(-1)
        rows = hn.numel() // d
        dh, dp = torch.empty_like(hn), torch.empty_like(hn)
        dg = feedback.new_empty(rows)
        _backward[(rows,)](hn, p, feedback, dhn.contiguous(), dr.contiguous(),
                           dh, dp, dg, ctx.fraction, d, triton.next_power_of_2(d), num_warps=4)
        # p = y + f. Both paths get the same adjoint.
        return dh, dp, dp, dg.sum(), None
