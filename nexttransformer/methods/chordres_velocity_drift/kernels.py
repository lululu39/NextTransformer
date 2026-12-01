"""Fused Chord write with signed velocity drift and an FP32 scalar gradient reduction."""
import torch
import triton
import triton.language as tl

from . import FORCE_TAU


@triton.jit
def _drift_write(
    H,
    V,
    F,
    P,
    RHO,
    NH,
    NV,
    GH,
    GV,
    DH,
    DV,
    DF,
    DP,
    DRHO,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    BACKWARD: tl.constexpr,
    TAU_SQ: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    idx = row.to(tl.int64) * D + lane
    h = tl.load(H + idx, lane < D, 0).to(tl.float32)
    v = tl.load(V + idx, lane < D, 0).to(tl.float32)
    force = tl.load(F + idx, lane < D, 0).to(tl.float32)
    perp = tl.load(P + 6 * row + 1)
    gain = tl.load(P + 6 * row + 2) - perp
    beta = tl.load(P + 6 * row + 3)
    gamma_par = tl.load(P + 6 * row + 4)
    gamma_perp = tl.load(P + 6 * row + 5)
    gamma_diff = gamma_par - gamma_perp
    f2 = tl.sum(force * force, 0) / D
    fi = tl.rsqrt(f2 + TAU_SQ)
    delta = force * fi
    v2 = tl.sum(v * v, 0) / D
    den = tl.maximum(v2, 1e-12)
    along = tl.sum(delta * v, 0) / D / den
    rho = tl.load(RHO).to(tl.float32)
    mixed = h + perp * delta + (gain * along) * v + rho * v
    m2 = tl.sum(mixed * mixed, 0) / D
    mi = tl.rsqrt(tl.maximum(m2, 1e-12))
    nxt = mixed * mi
    chord = nxt - h
    # Project both vectors in FP32 before rounding the new position to BF16.
    v_radial = tl.sum(v * nxt, 0) / D
    chord_radial = tl.sum(chord * nxt, 0) / D
    u = v - v_radial * nxt
    d = chord - chord_radial * nxt
    u2 = tl.sum(u * u, 0) / D
    u_den = tl.maximum(u2, 1e-12)
    parallel = (tl.sum(d * u, 0) / D) / u_den
    # Project the common displacement term once, in the same order as the baseline.
    mix = beta * v + gamma_perp * chord
    radial = tl.sum(mix * nxt, 0) / D
    correction = gamma_diff * parallel
    if BACKWARD:
        gh = tl.load(GH + idx, lane < D, 0).to(tl.float32)
        gv = tl.load(GV + idx, lane < D, 0).to(tl.float32)
        # VJP of beta*u + gamma_perp*d + (gamma_par-gamma_perp)*parallel*u.
        coeff = gamma_diff * (tl.sum(gv * u, 0) / D) / u_den
        gd = gamma_perp * gv + coeff * u
        gu = (beta + correction) * gv + coeff * (
            d - tl.where(u2 >= 1e-12, 2.0 * parallel * u, 0.0)
        )
        gu_radial = tl.sum(gu * nxt, 0) / D
        gd_radial = tl.sum(gd * nxt, 0) / D
        gv_direct = gu - gu_radial * nxt
        g_chord = gd - gd_radial * nxt
        g_nxt = (
            gh
            + g_chord
            - v_radial * gu
            - gu_radial * v
            - chord_radial * gd
            - gd_radial * chord
        )
        g_mixed = mi * (
            g_nxt - tl.where(m2 >= 1e-12, nxt * (tl.sum(g_nxt * nxt, 0) / D), 0.0)
        )
        g_dot = gain * (tl.sum(g_mixed * v, 0) / D) / den
        g_delta = perp * g_mixed + g_dot * v
        g_v = gv_direct + (gain * along) * g_mixed
        g_v += g_dot * (delta - tl.where(v2 >= 1e-12, 2.0 * along * v, 0.0))
        # The direct position step also receives the adjoint through the velocity write.
        g_v += rho * g_mixed
        tl.store(DRHO + row, tl.sum(g_mixed * v, 0))
        # The update direction depends only on force. Differentiate its smooth RMS
        # denominator at every magnitude, including zero.
        g_force = fi * (g_delta - delta * (tl.sum(g_delta * delta, 0) / D))
        tl.store(DH + idx, g_mixed - g_chord, lane < D)
        tl.store(DV + idx, g_v, lane < D)
        tl.store(DF + idx, g_force, lane < D)
        tl.store(DP + 6 * row, 0.0)
        tl.store(DP + 6 * row + 1, tl.sum(g_mixed * (delta - along * v), 0))
        tl.store(DP + 6 * row + 2, tl.sum(g_mixed * (along * v), 0))
        tl.store(DP + 6 * row + 3, tl.sum(gv * u, 0))
        parallel_vec = parallel * u
        tl.store(DP + 6 * row + 4, tl.sum(gv * parallel_vec, 0))
        tl.store(DP + 6 * row + 5, tl.sum(gv * (d - parallel_vec), 0))
    else:
        tl.store(NH + idx, nxt, lane < D)
        tl.store(NV + idx, (mix - radial * nxt) + correction * u, lane < D)


class VelocityDriftWrite(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, h, v, force, controls, rho):
        h, v, force, controls = (t.contiguous() for t in (h, v, force, controls))
        width = h.size(-1)
        rows = h.numel() // width
        nh, nv = torch.empty_like(h), torch.empty_like(v)
        _drift_write[(rows,)](
            h, v, force, controls, rho, nh, nv, None, None, None, None, None, None, None,
            width, triton.next_power_of_2(width), False, FORCE_TAU**2,
        )
        ctx.save_for_backward(h, v, force, controls, rho)
        return nh, nv

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, gh, gv):
        h, v, force, controls, rho = ctx.saved_tensors
        width = h.size(-1)
        rows = h.numel() // width
        dh, dv, df, dc = (torch.empty_like(x) for x in (h, v, force, controls))
        # Reduce one scalar per token after the fused per-token contraction.
        dr = torch.empty(rows, device=h.device, dtype=torch.float32)
        _drift_write[(rows,)](
            h, v, force, controls, rho, None, None, gh.contiguous(), gv.contiguous(),
            dh, dv, df, dc, dr, width, triton.next_power_of_2(width), True, FORCE_TAU**2,
        )
        return dh, dv, df, dc, dr.sum().reshape_as(rho)
