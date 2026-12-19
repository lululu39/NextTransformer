"""BF16 ablation kernels. K=1 is C, K=3/6 selects a terminal/ordinary Flat or Flat-HNorm write."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from nexttransformer.methods.chordres_update_soft_force import FORCE_TAU, GATE_EPS
from nexttransformer.methods.chordres_update_soft_force.kernels import WRITE_WARPS
from nexttransformer.methods.chordres_update_soft_force.read_kernels import _gate_partials, _positive


@triton.jit
def _read(H, V, W, B, Q, C, DQ, DC, DH, DV, DZ, D: tl.constexpr, K: tl.constexpr,
          BLOCK: tl.constexpr, EPS: tl.constexpr, BWD: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    idx = row.to(tl.int64) * D + lane
    h = tl.load(H + idx, lane < D, 0.).to(tl.float32)
    inv = tl.rsqrt(tl.sum(h * h, 0) / D + EPS)
    c = row * K
    if not BWD:
        for k in tl.static_range(K):
            w = tl.load(W + k * D + lane, lane < D, 0.)
            z = tl.load(B + k) + tl.sum(w * h, 0) * inv
            if K == 1 or k == 1 or k == 2:
                z = _positive(z)
            elif k == 3:
                z = tl.sigmoid(z)
            tl.store(C + c + k, z)
            if k == 0:
                mu = z
    elif K > 1:
        mu = tl.load(C + c)

    if K == 1:
        q = h
    else:
        v = tl.load(V + idx, lane < D, 0.).to(tl.float32)
        raw = h + mu * v
        r2 = tl.sum(raw * raw, 0) / D
        ri = tl.rsqrt(tl.maximum(r2, 1e-12))
        unit = raw * ri
        q = unit.to(tl.bfloat16).to(tl.float32)
    scale = 1.0 / tl.sqrt(tl.sum(q * q, 0) / D + 1.1920928955078125e-7)
    n = q * scale
    if not BWD:
        tl.store(Q + idx, n, lane < D)
    else:
        dy = tl.load(DQ + idx, lane < D, 0.).to(tl.float32)
        dq = ((dy - n * (tl.sum(dy * n, 0) / D)) * scale).to(tl.bfloat16).to(tl.float32)
        if K == 1:
            dh = dq
        else:
            dh = ri * (dq - tl.where(r2 >= 1e-12, unit * (tl.sum(dq * unit, 0) / D), 0.))
            tl.store(DV + idx, mu * dh, lane < D)
            dmu = tl.sum(v * dh, 0)
        dz = DZ + row * (K + 1)
        tl.store(dz + K, inv)
        dg = tl.full((BLOCK,), 0., tl.float32)
        for k in tl.static_range(K):
            g = tl.load(DC + c + k)
            if K == 1 or k == 1 or k == 2:
                g *= -libdevice.expm1(-tl.load(C + c + k))
            elif k == 0:
                g += dmu
            elif k == 3:
                beta = tl.load(C + c + k)
                g *= beta * (1. - beta)
            tl.store(dz + k, g)
            dg += g * tl.load(W + k * D + lane, lane < D, 0.)
        x = h * inv
        tl.store(DH + idx, dh + inv * (dg - x * (tl.sum(dg * x, 0) / D)), lane < D)


class Read(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, v, weight, bias):
        h = h.contiguous()
        v = v.contiguous() if v is not None else None
        k, d = weight.shape
        q = torch.empty_like(h)
        c = weight.new_empty((*h.shape[:-1], k))
        _read[(h.numel() // d,)](h, v, weight, bias, q, c, None, None, None, None, None,
                                  d, k, triton.next_power_of_2(d), GATE_EPS, False, num_warps=1)
        ctx.save_for_backward(h, v, weight, c)
        return q, c

    @staticmethod
    def backward(ctx, dq, dc):
        h, v, weight, c = ctx.saved_tensors
        k, d = weight.shape
        rows = h.numel() // d
        dh = torch.empty_like(h)
        dv = torch.empty_like(v) if v is not None else None
        dz = weight.new_empty((rows, k + 1))
        _read[(rows,)](h, v, weight, None, None, c, dq.contiguous(), dc.contiguous(), dh, dv, dz,
                       d, k, triton.next_power_of_2(d), GATE_EPS, True, num_warps=1)
        splits = triton.cdiv(rows, 256)
        pw = weight.new_empty((splits, k, d))
        pb = weight.new_empty((splits, k))
        _gate_partials[(triton.cdiv(d, 64), splits)](h, dz, pw, pb, rows, d, k, 256, 32, 64)
        return dh, dv, pw.sum(0), pb.sum(0)


@triton.jit
def _write(H, V, F, C, NH, NV, GH, GV, DH, DV, DF, DC,
           D: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr, TAU2: tl.constexpr,
           BWD: tl.constexpr, NORMALIZE: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    idx = row.to(tl.int64) * D + lane
    c = row * K
    h = tl.load(H + idx, lane < D, 0.).to(tl.float32)
    z = tl.load(F + idx, lane < D, 0.).to(tl.float32)
    inv = tl.rsqrt(tl.sum(z * z, 0) / D + TAU2)
    f = z * inv
    if BWD:
        gh = tl.load(GH + idx, lane < D, 0.).to(tl.float32)
    if K == 1:
        alpha = tl.load(C + c)
        step = alpha * f
    else:
        v = tl.load(V + idx, lane < D, 0.).to(tl.float32)
        v2 = tl.sum(v * v, 0) / D
        den = tl.maximum(v2, 1e-12)
        perp = tl.load(C + c + 1)
        gain = tl.load(C + c + 2) - perp
        along = (tl.sum(f * v, 0) / D) / den
        step = perp * f + (gain * along) * v
    # Retraction affects the position path alone. The velocity write and its
    # adjoint see the unnormalized step even when it is parallel to h.
    nxt = h + step
    if NORMALIZE:
        y2 = tl.sum(nxt * nxt, 0) / D
        yi = tl.rsqrt(tl.maximum(y2, 1e-12))
        nxt = nxt * yi
        if BWD:
            gh = yi * (gh - tl.where(y2 >= 1e-12, nxt * (tl.sum(gh * nxt, 0) / D), 0.))
    if K == 1:
        if BWD:
            df = alpha * gh
            tl.store(DC + c, tl.sum(gh * f, 0))
    else:
        if K == 6:
            beta = tl.load(C + c + 3)
            gt = tl.load(C + c + 5)
            diff = tl.load(C + c + 4) - gt
            parallel = (tl.sum(step * v, 0) / D) / den
            if not BWD:
                tl.store(NV + idx, beta * v + gt * step + (diff * parallel) * v, lane < D)
        if BWD:
            ds = gh
            dv = tl.full((BLOCK,), 0., tl.float32)
            if K == 6:
                gv = tl.load(GV + idx, lane < D, 0.).to(tl.float32)
                coeff = diff * (tl.sum(gv * v, 0) / D) / den
                ds += gt * gv + coeff * v
                dv = (beta + diff * parallel) * gv + coeff * (
                    step - tl.where(v2 >= 1e-12, 2. * parallel * v, 0.))
                tl.store(DC + c + 3, tl.sum(gv * v, 0))
                tl.store(DC + c + 4, tl.sum(gv * (parallel * v), 0))
                tl.store(DC + c + 5, tl.sum(gv * (step - parallel * v), 0))
            coeff = gain * (tl.sum(ds * v, 0) / D) / den
            df = perp * ds + coeff * v
            dv += (gain * along) * ds + coeff * (
                f - tl.where(v2 >= 1e-12, 2. * along * v, 0.))
            tl.store(DV + idx, dv, lane < D)
            tl.store(DC + c, 0.)
            tl.store(DC + c + 1, tl.sum(ds * (f - along * v), 0))
            tl.store(DC + c + 2, tl.sum(ds * (along * v), 0))
    if BWD:
        tl.store(DH + idx, gh, lane < D)
        tl.store(DF + idx, inv * (df - f * (tl.sum(df * f, 0) / D)), lane < D)
    else:
        tl.store(NH + idx, nxt, lane < D)


class Write(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, v, force, controls, normalize_position=None):
        h, force = h.contiguous(), force.contiguous()
        v = v.contiguous() if v is not None else None
        d, k = h.size(-1), controls.size(-1)
        ctx.normalize_position = (k == 1) if normalize_position is None else normalize_position
        nh = torch.empty_like(h)
        nv = torch.empty_like(v) if k == 6 else None
        _write[(h.numel() // d,)](h, v, force, controls, nh, nv, None, None, None, None, None, None,
                                  d, k, triton.next_power_of_2(d), FORCE_TAU**2, False, ctx.normalize_position,
                                  num_warps=WRITE_WARPS.get(d, 4))
        ctx.save_for_backward(h, v, force, controls)
        return nh, nv

    @staticmethod
    def backward(ctx, gh, gv):
        h, v, force, controls = ctx.saved_tensors
        d, k = h.size(-1), controls.size(-1)
        dh, df, dc = torch.empty_like(h), torch.empty_like(force), torch.empty_like(controls)
        dv = torch.empty_like(v) if v is not None else None
        _write[(h.numel() // d,)](h, v, force, controls, None, None, gh.contiguous(),
                                  gv.contiguous() if gv is not None else None, dh, dv, df, dc,
                                  d, k, triton.next_power_of_2(d), FORCE_TAU**2, True, ctx.normalize_position,
                                  num_warps=WRITE_WARPS.get(d, 4))
        return (dh, dv, df, dc, None)[:len(ctx.needs_input_grad)]
