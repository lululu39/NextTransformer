"""Single-stream full-displacement Delta write with FP32 reductions."""
import torch
import triton
import triton.language as tl


@triton.jit
def _write(H, U, ETA, OUT, DY, DH, DU, DE, D: tl.constexpr, BLOCK: tl.constexpr, BWD: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    mask = lane < D
    offset = row.to(tl.int64) * D + lane
    h = tl.load(H + offset, mask, 0.).to(tl.float32)
    u = tl.load(U + offset, mask, 0.).to(tl.float32)
    eta = tl.load(ETA + row)
    uu = tl.sum(u * u, 0)
    den = tl.where(uu > 0., uu, 1.)
    pred = tl.sum(u * h, 0) / den
    gain = eta * (1. - pred)
    if not BWD:
        tl.store(OUT + offset, h + gain * u, mask)
    else:
        g = tl.load(DY + offset, mask, 0.).to(tl.float32)
        ug = tl.sum(u * g, 0)
        a = eta * ug / den
        tl.store(DH + offset, g - a * u, mask)
        tl.store(DU + offset, gain * g - a * (h - 2. * pred * u), mask)
        tl.store(DE + row, ug * (1. - pred))


class Write(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, force, eta):
        h, force, eta = h.contiguous(), force.contiguous(), eta.contiguous()
        if eta.shape != (*h.shape[:-1], 1) or force.shape != h.shape:
            raise ValueError("Expected one write rate per token and a full-width displacement")
        d = h.size(-1)
        ctx.grid = (h.numel() // d,)
        ctx.sizes = d, triton.next_power_of_2(d)
        out = torch.empty_like(h)
        _write[ctx.grid](h, force, eta, out, None, None, None, None, *ctx.sizes, False, num_warps=2)
        ctx.save_for_backward(h, force, eta)
        return out

    @staticmethod
    def backward(ctx, grad):
        h, force, eta = ctx.saved_tensors
        dh, du, de = map(torch.empty_like, ctx.saved_tensors)
        _write[ctx.grid](h, force, eta, None, grad.contiguous(), dh, du, de, *ctx.sizes, True, num_warps=2)
        return dh, du, de
