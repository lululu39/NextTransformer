"""Fused Flat step and rank-one delta write. Recompute the key in backward."""
import torch
import triton
import triton.language as tl

from nexttransformer.methods.chordres_flat_complement_delta import KEY_REL_TOL_SQ
from nexttransformer.methods.chordres_update_soft_force import FORCE_TAU
from nexttransformer.methods.chordres_update_soft_force.kernels import WRITE_WARPS


@triton.jit
def _pair(a, b, c, d):
    return a + c, b + d


@triton.jit
def _triple(a, b, c, d, e, f):
    return a + d, b + e, c + f


@triton.jit
def _write(H, M, Z, C, HN, MN, GH, GM, DH, DM, DZ, DC, D: tl.constexpr,
           K: tl.constexpr, BLOCK: tl.constexpr, TAU2: tl.constexpr, TOL2: tl.constexpr, BWD: tl.constexpr,
           FEEDBACK: tl.constexpr, RAW_STEP: tl.constexpr, SOFTNORM: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    mask = lane < D
    idx = row.to(tl.int64) * D + lane
    c = row * K
    h = tl.load(H + idx, mask, 0.).to(tl.float32)
    m = tl.load(M + idx, mask, 0.).to(tl.float32)
    z = tl.load(Z + idx, mask, 0.).to(tl.float32)
    perp = tl.load(C + c + 1)
    diff = tl.load(C + c + 2) - perp
    if SOFTNORM:
        inv = tl.rsqrt(tl.sum(z * z, 0) / D + TAU2)
        f = z * inv
    else:
        f = z
    mm, fm = tl.reduce((m * m, f * m), 0, _pair)
    m2 = mm / D
    den = tl.maximum(m2, 1.e-12)
    along = (fm / D) / den
    step = perp * f + (diff * along) * m
    x = h + step
    if K == 3:
        # The final FFN writes only the position. No memory pointers exist.
        if BWD:
            dh = tl.load(GH + idx, mask, 0.).to(tl.float32)
            ds = dh
            beta = 0.
            db = tl.full((BLOCK,), 0., tl.float32)
        else:
            tl.store(HN + idx, x, mask)
    else:
        if K == 20:
            # Flat Read already applied the sigmoid to row 3 (group zero).
            group = lane // (D // 16)
            slot = tl.where(group == 0, 3, 4 + group)
            z_beta = tl.load(C + c + slot, mask, 0.)
            beta = tl.where(group == 0, z_beta, tl.sigmoid(z_beta))
        else:
            beta = tl.load(C + c + 3)
        eta = tl.sigmoid(tl.load(C + c + 4))

        if RAW_STEP:
            u = step
        else:
            xx, sx, ss = tl.reduce((x * x, step * x, step * step), 0, _triple)
            safe_x = tl.where(xx > 0., xx, 1.)
            r = sx / safe_x
            u = step - r * x
        prior = beta * m
        if FEEDBACK:
            # Write along D u while preserving the correction measured along u.
            energy = beta * beta * (mm / D) + 1.e-12
            relative = prior * prior / energy
            metric = 1. / (1. + relative)
            direction = metric * u
        else:
            direction = u
        if BWD:
            gh = tl.load(GH + idx, mask, 0.).to(tl.float32)
            gm = tl.load(GM + idx, mask, 0.).to(tl.float32)
            uu, ub, ug = tl.reduce((u * u, u * prior, direction * gm), 0, _triple)
        else:
            uu, ub = tl.reduce((u * u, u * prior), 0, _pair)
        if RAW_STEP:
            valid = uu > 0.
        else:
            valid = uu > TOL2 * ss
        safe_u = tl.where(valid, uu, 1.)
        pred = ub / safe_u
        rate = tl.where(valid, eta, 0.)
        if FEEDBACK:
            normalizer = tl.where(valid, tl.sum(u * direction, 0), 1.)
            gain = rate * (uu - ub) / normalizer
        elif K == 6:
            write = tl.sigmoid(tl.load(C + c + 5))
            gain = tl.where(valid, rate * (1. - pred) + (write - eta), 0.)
        else:
            gain = rate * (1. - pred)
        if not BWD:
            tl.store(HN + idx, x, mask)
            tl.store(MN + idx, prior + gain * direction, mask)
        else:
            # Differentiate both the scalar prediction and its write direction.
            if FEEDBACK:
                w = ug / normalizer
                du = gain * metric * gm + w * (rate * (2. * u - prior) - 2. * gain * direction)
                drho = -gain * metric * direction * (gm - w * u)
                # The RMS scale couples all channels in the metric.
                db = gm - rate * w * u + (2. * prior / energy) * (drho - tl.sum(drho * relative, 0) / D)
            else:
                a = rate * (ug / safe_u)
                db = gm - a * u
                du = gain * gm - a * (prior - 2. * pred * u)
            if K == 20:
                if not RAW_STEP:
                    ux = tl.sum(du * x, 0)
                # Pad only the local gate reduction. All dot products above
                # still span D, in the same order as the original Delta.
                part = lane % (BLOCK // 16)
                pos = (lane // (BLOCK // 16)) * (D // 16) + part
                vals = tl.gather(db * m, pos, axis=0)
                bm = tl.sum(tl.reshape(tl.where(part < D // 16, vals, 0.), (16, BLOCK // 16)), 1)
            else:
                ux, bm = tl.reduce((du * x, db * m), 0, _pair)
            if RAW_STEP:
                # The memory edit depends on U directly and has no path through x.
                dh = gh
                ds = gh + du
            else:
                k = ux / safe_x
                dh = gh - r * du - k * (u - r * x)
                ds = dh + du - k * x
            if K == 20:
                g = tl.arange(0, 16)
                slot_g = tl.where(g == 0, 3, 4 + g)
                b = tl.sigmoid(tl.load(C + c + slot_g))
                tl.store(DC + c + slot_g, tl.where(g == 0, bm, bm * b * (1. - b)))
            else:
                tl.store(DC + c + 3, bm)
            if K == 6:
                tl.store(DC + c + 4, -ug * pred * rate * (1. - eta))
                tl.store(DC + c + 5, tl.where(valid, ug * write * (1. - write), 0.))
            else:
                tl.store(DC + c + 4, ug * gain * (1. - eta))

    if BWD:
        sm, sf = tl.reduce((ds * m, ds * f), 0, _pair)
        coeff = diff * (sm / D) / den
        df = perp * ds + coeff * m
        dm = beta * db + (diff * along) * ds + coeff * (
            f - tl.where(m2 >= 1.e-12, 2. * along * m, 0.))
        tl.store(DC + c, 0.)
        tl.store(DC + c + 1, sf - along * sm)
        tl.store(DC + c + 2, along * sm)
        tl.store(DH + idx, dh, mask)
        tl.store(DM + idx, dm, mask)
        if SOFTNORM:
            df = inv * (df - f * (tl.sum(df * f, 0) / D))
        tl.store(DZ + idx, df, mask)


class DeltaWrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, m, force, controls, feedback=False, raw_step=False, softnorm=True):
        ctx.softnorm = softnorm
        ctx.raw_step = raw_step
        if feedback and controls.size(-1) != 5:
            raise ValueError("State feedback uses the original five Delta controls")
        ctx.feedback = feedback
        h, m, force, controls = (x.contiguous() for x in (h, m, force, controls))
        d = h.size(-1)
        k = controls.size(-1)
        if k not in ((5, 6, 20) if softnorm else (3, 20)) or (k == 20 and d % 16):
            raise ValueError("Invalid Delta control count or group width")
        hn, mn = torch.empty_like(h), None if k == 3 else torch.empty_like(m)
        _write[(h.numel() // d,)](h, m, force, controls, hn, mn, None, None, None, None, None, None,
                                  d, controls.size(-1), triton.next_power_of_2(d), FORCE_TAU**2, KEY_REL_TOL_SQ,
                                  False, feedback, raw_step, softnorm,
                                  num_warps=WRITE_WARPS.get(d, 4))
        ctx.save_for_backward(h, m, force, controls)
        return hn, mn

    @staticmethod
    def backward(ctx, gh, gm):
        h, m, force, controls = ctx.saved_tensors
        d = h.size(-1)
        dh, dm, dz, dc = (torch.empty_like(x) for x in (h, m, force, controls))
        _write[(h.numel() // d,)](h, m, force, controls, None, None, gh.contiguous(),
                                  gm.contiguous() if gm is not None else None,
                                  dh, dm, dz, dc, d, controls.size(-1), triton.next_power_of_2(d), FORCE_TAU**2, KEY_REL_TOL_SQ,
                                  True, ctx.feedback, ctx.raw_step, ctx.softnorm,
                                  num_warps=WRITE_WARPS.get(d, 4))
        return (dh, dm, dz, dc, None, None, None)[:len(ctx.needs_input_grad)]
