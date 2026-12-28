"""Keep the original BF16 forward and gate reductions. Only the direct skip VJP changes."""
import torch
import triton
import triton.language as tl

from nexttransformer.methods.single_stream_forgetting.kernels import GatedAdd, _partials


@triton.jit
def _gate_backward(H, W, Beta, DY, DQ, DZ, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    idx = row * D + j
    mask = j < D
    h = tl.load(H + idx, mask, 0.).to(tl.float32)
    w = tl.load(W + j, mask, 0.).to(tl.float32)
    dy = tl.load(DY + idx, mask, 0.).to(tl.float32)
    beta = tl.load(Beta + row)
    dz = tl.sum(dy * h, 0) * beta * (1. - beta)
    tl.store(DQ + idx, dz * w, mask)
    tl.store(DZ + row, dz)


class StraightThroughAdd(GatedAdd):
    """The inherited forward computes beta*h + u with exactly the baseline rounding."""

    @staticmethod
    def backward(ctx, dy, _):
        h, q, w, beta = ctx.saved_tensors
        n, d = beta.numel(), h.size(-1)
        dq, dz = torch.empty_like(q), torch.empty_like(beta)
        _gate_backward[ctx.grid](h, w, beta, dy.contiguous(), dq, dz, *ctx.shape, num_warps=2)
        parts = beta.new_empty((triton.cdiv(n, 64), d + 1))
        _partials[(triton.cdiv(d, 128), parts.size(0))](q, dz, parts, n, d, 64, 128)
        grad = parts.sum(0)
        # Both h and u receive dy. q still carries the gate's gradient to h via RMSNorm.
        return dy, dq, dy, grad[:d].view_as(w), grad[d:]
