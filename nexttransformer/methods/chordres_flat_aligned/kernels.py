"""Fuse Flat's position step and the read-aligned correction in one token row."""
import torch
import triton
import triton.language as tl

from nexttransformer.methods.chordres_update_soft_force import FORCE_TAU
from nexttransformer.methods.chordres_update_soft_force.kernels import WRITE_WARPS


@triton.jit
def _pair(a, b, c, d):
    return a + c, b + d


@triton.jit
def _write(H, M, Z, C, Q, HN, MN, GH, GM, DM, DZ, DC, DQ,
           D: tl.constexpr, BLOCK: tl.constexpr, TAU2: tl.constexpr, BWD: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    mask = lane < D
    idx = row.to(tl.int64) * D + lane
    c = row * 5
    m = tl.load(M + idx, mask, 0.).to(tl.float32)
    z = tl.load(Z + idx, mask, 0.).to(tl.float32)
    q = tl.load(Q + idx, mask, 0.).to(tl.float32)
    perp = tl.load(C + c + 1)
    diff = tl.load(C + c + 2) - perp
    beta = tl.load(C + c + 3)
    eta = tl.sigmoid(tl.load(C + c + 4))

    inv = tl.rsqrt(tl.sum(z * z, 0) / D + TAU2)
    f = z * inv
    mm, fm = tl.reduce((m * m, f * m), 0, _pair)
    m2 = mm / D
    den = tl.maximum(m2, 1.e-12)
    along = (fm / D) / den
    step = perp * f + (diff * along) * m

    # Reuse the BF16 read the branch saw. Its squared norm need not equal D.
    retained = beta * m
    delta = step - retained
    qq, qd = tl.reduce((q * q, q * delta), 0, _pair)
    safe = tl.where(qq > 0., qq, 1.)
    ratio = qd / safe
    correction = delta - ratio * q
    if not BWD:
        h = tl.load(H + idx, mask, 0.).to(tl.float32)
        tl.store(HN + idx, h + step, mask)
        tl.store(MN + idx, retained + eta * correction, mask)
    else:
        gh = tl.load(GH + idx, mask, 0.).to(tl.float32)
        gm = tl.load(GM + idx, mask, 0.).to(tl.float32)
        # The projector is self-adjoint. Its axis also receives a gradient.
        qg, de = tl.reduce((q * gm, gm * correction), 0, _pair)
        k = qg / safe
        dd = eta * (gm - k * q)
        dq = -ratio * dd - (eta * k) * correction
        db = gm - dd
        ds = gh + dd
        sm, bm = tl.reduce((ds * m, db * m), 0, _pair)
        coeff = diff * (sm / D) / den
        df = perp * ds + coeff * m
        dm = beta * db + (diff * along) * ds + coeff * (
            f - tl.where(m2 >= 1.e-12, 2. * along * m, 0.))
        tl.store(DC + c, 0.)
        tl.store(DC + c + 1, tl.sum(ds * (f - along * m), 0))
        tl.store(DC + c + 2, tl.sum(ds * (along * m), 0))
        tl.store(DC + c + 3, bm)
        tl.store(DC + c + 4, de * eta * (1. - eta))
        tl.store(DM + idx, dm, mask)
        tl.store(DZ + idx, inv * (df - f * (tl.sum(df * f, 0) / D)), mask)
        tl.store(DQ + idx, dq, mask)


class AlignedWrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, m, force, controls, q):
        h, m, force, controls, q = (x.contiguous() for x in (h, m, force, controls, q))
        d = h.size(-1)
        hn, mn = torch.empty_like(h), torch.empty_like(m)
        _write[(h.numel() // d,)](h, m, force, controls, q, hn, mn, None, None, None, None, None, None,
                                  d, triton.next_power_of_2(d), FORCE_TAU**2, False,
                                  num_warps=WRITE_WARPS.get(d, 4))
        ctx.save_for_backward(m, force, controls, q)
        return hn, mn

    @staticmethod
    def backward(ctx, gh, gm):
        m, force, controls, q = ctx.saved_tensors
        d = m.size(-1)
        dm, dz, dc, dq = (torch.empty_like(x) for x in (m, force, controls, q))
        _write[(m.numel() // d,)](None, m, force, controls, q, None, None, gh.contiguous(), gm.contiguous(),
                                  dm, dz, dc, dq, d, triton.next_power_of_2(d), FORCE_TAU**2, True,
                                  num_warps=WRITE_WARPS.get(d, 4))
        return gh, dm, dz, dc, dq
