"""Fuse both Flat splits and the projection into one pass per token."""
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
def _write(H, M, Z, C, HN, MN, GH, GM, DH, DM, DZ, DC,
           D: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr, TAU2: tl.constexpr, BWD: tl.constexpr,
           INCREMENT_ONLY: tl.constexpr, TOL2: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    mask = lane < D
    idx = row.to(tl.int64) * D + lane
    c = row * K
    h = tl.load(H + idx, mask, 0.).to(tl.float32)
    m = tl.load(M + idx, mask, 0.).to(tl.float32)
    z = tl.load(Z + idx, mask, 0.).to(tl.float32)
    perp = tl.load(C + c + 1)
    gain = tl.load(C + c + 2) - perp
    if K >= 22:
        # Row 3 is already sigmoid-transformed by Flat Read.
        g = tl.arange(0, 16)
        slots = tl.where(g == 0, 3, 6 + g)
        raw = tl.load(C + c + slots)
        rates = tl.where(g == 0, raw, tl.sigmoid(raw))
        beta = tl.gather(rates, tl.where(mask, lane // (D // 16), 0), axis=0)
    else:
        beta = tl.load(C + c + 3)
    gt = tl.load(C + c + 5)
    diff = tl.load(C + c + 4) - gt
    lam = tl.sigmoid(tl.load(C + c + 6))

    inv = tl.rsqrt(tl.sum(z * z, 0) / D + TAU2)
    f = z * inv
    mm, fm = tl.reduce((m * m, f * m), 0, _pair)
    m2 = mm / D
    den = tl.maximum(m2, 1.e-12)
    along = (fm / D) / den
    step = perp * f + (gain * along) * m
    hn = h + step
    parallel = (tl.sum(step * m, 0) / D) / den
    # Keep Flat's addition order so disabling projection recovers it bitwise.
    candidate = beta * m + gt * step + (diff * parallel) * m
    if INCREMENT_ONLY:
        target = gt * step + (diff * parallel) * m
    else:
        target = candidate

    xx, mx = tl.reduce((hn * hn, target * hn), 0, _pair)
    safe = tl.where(xx > 0., xx, 1.)
    r = mx / safe
    if K == 23:
        eta = tl.sigmoid(tl.load(C + c + 22))
        sx, ss = tl.reduce((step * hn, step * step), 0, _pair)
        radial = sx / safe
        u = step - radial * hn
        error = step - candidate
        uu, ue = tl.reduce((u * u, u * error), 0, _pair)
        valid = uu > TOL2 * ss
        safe_u = tl.where(valid, uu, 1.)
        rate = tl.where(valid, eta, 0.)
        correction = rate * (ue / safe_u)
    if not BWD:
        tl.store(HN + idx, hn, mask)
        updated = candidate - (lam * r) * hn
        if K == 23:
            updated += correction * u
        tl.store(MN + idx, updated, mask)
    else:
        gh = tl.load(GH + idx, mask, 0.).to(tl.float32)
        gm = tl.load(GM + idx, mask, 0.).to(tl.float32)
        # Adjoint through both arguments of the projection onto hn.
        gx = tl.sum(gm * hn, 0)
        k = gx / safe
        dh = gh - lam * (r * gm + k * (target - 2. * r * hn))
        dv = gm - (lam * k) * hn
        tl.store(DC + c + 6, -r * gx * lam * (1. - lam))

        if K == 23:
            # Differentiate both arguments of Proj_u(step - candidate).
            gu = tl.sum(gm * u, 0)
            de = (rate * (gu / safe_u)) * u
            du = correction * gm + (rate * (gu / safe_u)) * (error - 2. * (ue / safe_u) * u)
            dv -= de
            ux = tl.sum(du * hn, 0) / safe
            dh -= radial * du + ux * (u - radial * hn)
            direct = de + du - ux * hn
            tl.store(DC + c + 22, gu * correction * (1. - eta))

        axis = tl.where(m2 >= 1.e-12, 2. * m, 0.)
        if INCREMENT_ONLY:
            # The retained beta*m bypasses the projector in both directions.
            vm, db = tl.reduce((dv * m, gm * m), 0, _pair)
            dm = beta * gm + (diff * parallel) * dv
        else:
            vm = tl.sum(dv * m, 0)
            db = vm
            dm = (beta + diff * parallel) * dv
        coeff = diff * (vm / D) / den
        ds = dh + gt * dv + coeff * m
        if K == 23:
            ds += direct
        dm += coeff * (step - parallel * axis)
        if K >= 22:
            # Only the retention gradients reduce locally. Both splits and
            # the soft projection above still use the full width.
            part = lane % (BLOCK // 16)
            pos = (lane // (BLOCK // 16)) * (D // 16) + part
            values = tl.gather(dv * m, pos, axis=0)
            local = tl.where(part < D // 16, values, 0.)
            grad = tl.sum(tl.reshape(local, (16, BLOCK // 16)), 1)
            tl.store(DC + c + slots, tl.where(g == 0, grad, grad * rates * (1. - rates)))
        else:
            tl.store(DC + c + 3, db)
        tl.store(DC + c + 4, tl.sum(dv * (parallel * m), 0))
        tl.store(DC + c + 5, tl.sum(dv * (step - parallel * m), 0))

        coeff = gain * (tl.sum(ds * m, 0) / D) / den
        df = perp * ds + coeff * m
        dm += (gain * along) * ds + coeff * (f - along * axis)
        tl.store(DC + c, 0.)
        tl.store(DC + c + 1, tl.sum(ds * (f - along * m), 0))
        tl.store(DC + c + 2, tl.sum(ds * (along * m), 0))
        tl.store(DH + idx, dh, mask)
        tl.store(DM + idx, dm, mask)
        tl.store(DZ + idx, inv * (df - f * (tl.sum(df * f, 0) / D)), mask)


class ComplementWrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, m, force, controls, increment_only=False):
        h, m, force, controls = (x.contiguous() for x in (h, m, force, controls))
        d, k = h.size(-1), controls.size(-1)
        if k not in (7, 22, 23) or (k >= 22 and (d % 16 or increment_only)):
            raise ValueError("Expected scalar Complement or 16 equal groups with full projection")
        hn, mn = torch.empty_like(h), torch.empty_like(m)
        _write[(h.numel() // d,)](h, m, force, controls, hn, mn, None, None, None, None, None, None,
                                  d, k, triton.next_power_of_2(d), FORCE_TAU**2, False, increment_only, KEY_REL_TOL_SQ,
                                  num_warps=WRITE_WARPS.get(d, 4))
        ctx.increment_only = increment_only
        ctx.save_for_backward(h, m, force, controls)
        return hn, mn

    @staticmethod
    def backward(ctx, gh, gm):
        h, m, force, controls = ctx.saved_tensors
        d = h.size(-1)
        dh, dm, dz, dc = (torch.empty_like(x) for x in (h, m, force, controls))
        _write[(h.numel() // d,)](h, m, force, controls, None, None, gh.contiguous(), gm.contiguous(),
                                  dh, dm, dz, dc, d, controls.size(-1), triton.next_power_of_2(d),
                                  FORCE_TAU**2, True, ctx.increment_only, KEY_REL_TOL_SQ,
                                  num_warps=WRITE_WARPS.get(d, 4))
        return (dh, dm, dz, dc, None)[:len(ctx.needs_input_grad)]
