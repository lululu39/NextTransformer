"""Fused BF16 Flat position update and half-space memory projection."""
import torch
import triton
import triton.language as tl

from nexttransformer.methods.chordres_update_soft_force import FORCE_TAU
from nexttransformer.methods.chordres_update_soft_force.kernels import WRITE_WARPS


@triton.jit
def _sum_pair(a, b, c, d):
    return a + c, b + d


@triton.jit
def _write(H, M, Z, C, HN, MN, GH, GM, DM, DZ, DC, D: tl.constexpr,
           BLOCK: tl.constexpr, TAU2: tl.constexpr, BWD: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    mask = lane < D
    idx = row.to(tl.int64) * D + lane
    c = row * 3
    m = tl.load(M + idx, mask, 0.).to(tl.float32)
    z = tl.load(Z + idx, mask, 0.).to(tl.float32)
    perp = tl.load(C + c + 1)
    diff = tl.load(C + c + 2) - perp

    # Preserve Flat's split and FP32 evaluation order up to the position write.
    inv = tl.rsqrt(tl.sum(z * z, 0) / D + TAU2)
    f = z * inv
    m2, fm = tl.reduce((m * m, f * m), 0, _sum_pair)
    m2 = m2 / D
    den = tl.maximum(m2, 1.e-12)
    along = (fm / D) / den
    step = perp * f + (diff * along) * m

    energy, overlap = tl.reduce((step * step, m * step), 0, _sum_pair)
    safe = tl.where(energy > 0., energy, 1.)
    ratio = overlap / safe
    gain = tl.where((energy > 0.) | (m2 == 0.), tl.maximum(1. - ratio, 0.), 0.)
    if not BWD:
        h = tl.load(H + idx, mask, 0.).to(tl.float32)
        tl.store(HN + idx, h + step, mask)
        tl.store(MN + idx, m + gain * step, mask)
    else:
        gh = tl.load(GH + idx, mask, 0.).to(tl.float32)
        gm = tl.load(GM + idx, mask, 0.).to(tl.float32)
        # The hinge is inactive at equality. Differentiate the active ratio
        # through both the memory and the displacement defining the half-space.
        k = tl.where(gain > 0., tl.sum(gm * step, 0) / safe, 0.)
        ds = gh + gain * gm + k * (2. * ratio * step - m)
        dm = gm - k * step

        coeff = diff * (tl.sum(ds * m, 0) / D) / den
        df = perp * ds + coeff * m
        dm += (diff * along) * ds + coeff * (
            f - tl.where(m2 >= 1.e-12, 2. * along * m, 0.))
        dz = inv * (df - f * (tl.sum(df * f, 0) / D))
        tl.store(DM + idx, dm, mask)
        tl.store(DZ + idx, dz, mask)
        tl.store(DC + c, 0.)
        tl.store(DC + c + 1, tl.sum(ds * (f - along * m), 0))
        tl.store(DC + c + 2, tl.sum(ds * (along * m), 0))


class PAWrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, m, force, controls):
        h, m, force, controls = (x.contiguous() for x in (h, m, force, controls))
        d = h.size(-1)
        hn, mn = torch.empty_like(h), torch.empty_like(m)
        _write[(h.numel() // d,)](h, m, force, controls, hn, mn, None, None, None, None, None,
                                  d, triton.next_power_of_2(d), FORCE_TAU**2, False,
                                  num_warps=WRITE_WARPS.get(d, 4))
        ctx.save_for_backward(m, force, controls)
        return hn, mn

    @staticmethod
    def backward(ctx, gh, gm):
        m, force, controls = ctx.saved_tensors
        d = m.size(-1)
        dm, dz, dc = torch.empty_like(m), torch.empty_like(force), torch.empty_like(controls)
        _write[(m.numel() // d,)](None, m, force, controls, None, None, gh.contiguous(), gm.contiguous(),
                                  dm, dz, dc, d, triton.next_power_of_2(d), FORCE_TAU**2, True,
                                  num_warps=WRITE_WARPS.get(d, 4))
        return gh, dm, dz, dc
