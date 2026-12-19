"""Fused Exp lookahead. The force-angle projection is evaluated by the Arc write."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from nexttransformer.methods.chordres_update_soft_force import GATE_EPS
from nexttransformer.methods.chordres_update_soft_force.read_kernels import (
    _finish_parameters, _finish_scales, _gate_partials, _positive, _scale_group,
)


@triton.jit
def _exp_read(H, V, W, M, STEPS, BETA, GAINS, S, Q, C, AFFINE, DQ, DC, DH, DV, DZ,
              D: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr,
              BWD: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < D
    idx = row.to(tl.int64) * D + col
    h = tl.load(H + idx, mask, 0.).to(tl.float32)
    v = tl.load(V + idx, mask, 0.).to(tl.float32)
    h2 = tl.sum(h * h, 0) / D
    gi = tl.rsqrt(h2 + EPS)
    c = C + 6 * row
    if not BWD:
        for k in tl.static_range(K):
            if k != 1:
                dot = tl.sum(h * tl.load(W + k * D + col, mask, 0.), 0)
                val = dot * (gi * tl.load(S + _scale_group(k)))
                if k == 0:
                    val += tl.load(M)
                    mu = val
                elif k == 2:
                    val = _positive(val + tl.load(STEPS + 1))
                elif k == 3:
                    val = tl.sigmoid(val + tl.load(BETA))
                else:
                    val += tl.load(GAINS + k - 4)
                tl.store(c + k, val)
        tl.store(c + 1, 0.)
        if K == 3:
            tl.store(c + 3, .5)
            tl.store(c + 4, .5)
            tl.store(c + 5, .5)
        # Pack the one post-branch row once per site, independent of batch size.
        if row == 0:
            tl.store(AFFINE + col, tl.load(S + 1) * tl.load(W + D + col, mask, 0.), mask)
            tl.store(AFFINE + D, tl.load(STEPS))
    else:
        mu = tl.load(c)

    hi = tl.rsqrt(tl.maximum(h2, 1.e-12))
    base = h * hi
    radial = tl.sum(base * v, 0) / D
    w = v - radial * base
    offset = mu * w
    x = tl.sum(offset * offset, 0) / D
    safe = tl.maximum(x, 1.e-2)
    angle = tl.sqrt(safe)
    cos = tl.where(x < 1.e-2, 1. + x * (-.5 + x * (1./24. - x/720.)), tl.cos(angle))
    sinc = tl.where(x < 1.e-2, 1. + x * (-1./6. + x * (1./120. - x/5040.)), tl.sin(angle) / angle)
    q = (cos * base + sinc * offset).to(tl.bfloat16).to(tl.float32)
    inv = 1. / tl.sqrt(tl.sum(q * q, 0) / D + 1.1920928955078125e-7)
    unit = q * inv
    if not BWD:
        tl.store(Q + idx, unit, mask)
    else:
        du = tl.load(DQ + idx, mask, 0.).to(tl.float32)
        dq = ((du - unit * (tl.sum(du * unit, 0) / D)) * inv).to(tl.bfloat16).to(tl.float32)
        # Differentiate in squared angle so zero velocity and signed mu are regular.
        ds = tl.where(x < 1.e-2, -1./3. + x * (1./30. - x/840.), (cos - sinc) / safe)
        qb = tl.sum(dq * base, 0) / D
        qo = tl.sum(dq * offset, 0) / D
        qp = dq - qb * base
        go = sinc * qp + (ds * qo - sinc * qb) * offset
        dv = mu * go
        dh = hi * (cos * qp - radial * dv - sinc * qb * offset)
        dmu = tl.sum(go * w, 0)
        tl.store(DV + idx, dv, mask)

        # The common weight reduction handles the h-conditioned rows.
        dz = DZ + row * (K + 1)
        tl.store(dz + K, gi)
        tl.store(dz + 1, 0.)
        dg = tl.full((BLOCK,), 0., tl.float32)
        for k in tl.static_range(K):
            if k != 1:
                g = tl.load(DC + 6 * row + k)
                if k == 0:
                    g += dmu
                elif k == 2:
                    g *= -libdevice.expm1(-tl.load(c + k))
                elif k == 3:
                    beta = tl.load(c + k)
                    g *= beta * (1. - beta)
                tl.store(dz + k, g)
                dg += (g * tl.load(S + _scale_group(k))) * tl.load(W + k * D + col, mask, 0.)
        gate = gi * h
        dh += gi * (dg - gate * (tl.sum(dg * gate, 0) / D))
        tl.store(DH + idx, dh, mask)


class ExpRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, v, weight, mu, steps, beta, gains, scales):
        h, v = h.contiguous(), v.contiguous()
        k, d = weight.shape
        q = torch.empty_like(h)
        c = weight.new_empty((*h.shape[:-1], 6))
        affine = weight.new_empty(d + 1)
        _exp_read[(h.numel() // d,)](
            h, v, weight, mu, steps, beta, gains, scales, q, c, affine,
            None, None, None, None, None, d, k, triton.next_power_of_2(d), GATE_EPS, False, num_warps=2)
        ctx.save_for_backward(h, v, weight, scales, c)
        return q, c, affine

    @staticmethod
    def backward(ctx, dq, dc, da):
        h, v, weight, scales, c = ctx.saved_tensors
        k, d = weight.shape
        rows = h.numel() // d
        dh, dv = torch.empty_like(h), torch.empty_like(v)
        dz = weight.new_empty((rows, k + 1))
        _exp_read[(rows,)](
            h, v, weight, None, None, None, None, scales, None, c, None,
            dq.contiguous(), dc.contiguous(), dh, dv, dz,
            d, k, triton.next_power_of_2(d), GATE_EPS, True, num_warps=2)
        splits, tiles = triton.cdiv(rows, 256), triton.cdiv(d, 64)
        pw = weight.new_empty((splits, k, d))
        pb = weight.new_empty((splits, k))
        _gate_partials[(tiles, splits)](h, dz, pw, pb, rows, d, k, 256, 32, 64)
        # All partials for row 1 are zero. Insert the write's affine VJP just
        # once so the shared reduction also differentiates the position scale.
        pw[0, 1].copy_(da[:-1])
        pb[0, 1:2].copy_(da[-1:])
        dw = torch.empty_like(weight)
        db = weight.new_empty(k)
        parts = weight.new_empty((k, tiles))
        ds = torch.empty_like(scales)
        _finish_parameters[(tiles, k)](
            pw, pb, weight, scales, parts, dw, db[:1], db[1:3], db[3:4], db[4:],
            splits, d, k, triton.next_power_of_2(splits), 64)
        _finish_scales[(scales.numel(),)](
            parts, ds, tiles, k, triton.next_power_of_2(tiles * k))
        return dh, dv, dw, db[:1], db[1:3], db[3:4] if k == 6 else None, db[4:] if k == 6 else None, ds
