"""Single-stream BF16 Flat read and write, with FP32 control and soft-force reductions."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from nexttransformer.methods.chordres_update_soft_force import FORCE_TAU, GATE_EPS
from nexttransformer.methods.chordres_update_soft_force.kernels import WRITE_WARPS
from nexttransformer.methods.chordres_update_soft_force.read_kernels import _gate_partials, _positive


@triton.jit
def _read(H, W, B, Q, A, DQ, DA, DH, DZ,
          D: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr, BWD: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    idx = row.to(tl.int64) * D + lane
    h = tl.load(H + idx, lane < D, 0.).to(tl.float32)
    w = tl.load(W + lane, lane < D, 0.)
    h2 = tl.sum(h * h, 0) / D
    inv = tl.rsqrt(h2 + EPS)
    ri = tl.rsqrt(tl.maximum(h2, 1e-12))
    unit = h * ri
    q = unit.to(tl.bfloat16).to(tl.float32)
    scale = 1. / tl.sqrt(tl.sum(q * q, 0) / D + 1.1920928955078125e-7)
    n = q * scale
    if not BWD:
        alpha = _positive(tl.load(B) + tl.sum(w * h, 0) * inv)
        tl.store(A + row, alpha)
        tl.store(Q + idx, n, lane < D)
    else:
        dy = tl.load(DQ + idx, lane < D, 0.).to(tl.float32)
        dq = ((dy - n * (tl.sum(dy * n, 0) / D)) * scale).to(tl.bfloat16).to(tl.float32)
        dh = ri * (dq - tl.where(h2 >= 1e-12, unit * (tl.sum(dq * unit, 0) / D), 0.))
        g = -tl.load(DA + row) * libdevice.expm1(-tl.load(A + row))
        tl.store(DZ + 2 * row, g)
        tl.store(DZ + 2 * row + 1, inv)
        x = h * inv
        tl.store(DH + idx, dh + (g * inv) * (w - x * (tl.sum(w * x, 0) / D)), lane < D)


class Read(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, weight, bias):
        h = h.contiguous()
        d = h.size(-1)
        q = torch.empty_like(h)
        a = weight.new_empty((*h.shape[:-1], 1))
        _read[(h.numel() // d,)](h, weight, bias, q, a, None, None, None, None,
                                  d, triton.next_power_of_2(d), GATE_EPS, False, num_warps=1)
        ctx.save_for_backward(h, weight, a)
        return q, a

    @staticmethod
    def backward(ctx, dq, da):
        h, weight, a = ctx.saved_tensors
        d = h.size(-1)
        rows = h.numel() // d
        dh = torch.empty_like(h)
        dz = weight.new_empty((rows, 2))
        _read[(rows,)](h, weight, None, None, a, dq.contiguous(), da.contiguous(), dh, dz,
                       d, triton.next_power_of_2(d), GATE_EPS, True, num_warps=1)
        splits = triton.cdiv(rows, 256)
        pw = weight.new_empty((splits, 1, d))
        pb = weight.new_empty((splits, 1))
        _gate_partials[(triton.cdiv(d, 64), splits)](h, dz, pw, pb, rows, d, 1, 256, 32, 64)
        return dh, pw.sum(0), pb.sum(0)


@triton.jit
def _write(H, Z, A, OUT, G, DZ, DA, D: tl.constexpr, BLOCK: tl.constexpr, TAU2: tl.constexpr,
           BWD: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    idx = row.to(tl.int64) * D + lane
    z = tl.load(Z + idx, lane < D, 0.).to(tl.float32)
    alpha = tl.load(A + row)
    inv = tl.rsqrt(tl.sum(z * z, 0) / D + TAU2)
    f = z * inv
    if not BWD:
        h = tl.load(H + idx, lane < D, 0.).to(tl.float32)
        # Flat rounds its FP32 step before adding h, even for zero velocity.
        step = libdevice.mul_rn(alpha, f)
        tl.store(OUT + idx, h + step, lane < D)
    else:
        g = tl.load(G + idx, lane < D, 0.).to(tl.float32)
        dot = tl.sum(g * f, 0)
        tl.store(DA + row, dot)
        tl.store(DZ + idx, alpha * inv * (g - f * (dot / D)), lane < D)


class Write(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, force, alpha):
        d = h.size(-1)
        force = force.contiguous()
        out = torch.empty_like(force)
        _write[(h.numel() // d,)](h.contiguous(), force, alpha, out, None, None, None,
                                  d, triton.next_power_of_2(d), FORCE_TAU**2, False,
                                  num_warps=WRITE_WARPS.get(d, 4))
        # The residual derivative is the identity. No position is needed in backward.
        ctx.save_for_backward(force, alpha)
        return out

    @staticmethod
    def backward(ctx, g):
        force, alpha = ctx.saved_tensors
        d = force.size(-1)
        dz, da = torch.empty_like(force), torch.empty_like(alpha)
        _write[(force.numel() // d,)](None, force, alpha, None, g.contiguous(), dz, da,
                                      d, triton.next_power_of_2(d), FORCE_TAU**2, True,
                                      num_warps=WRITE_WARPS.get(d, 4))
        return g, dz, da
