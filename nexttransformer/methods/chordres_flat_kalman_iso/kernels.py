"""One Triton program per token. Recompute the gain and key in backward."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from nexttransformer.methods.chordres_flat_complement_delta import KEY_REL_TOL_SQ
from nexttransformer.methods.chordres_flat_complement_delta.kernels import _pair, _triple
from nexttransformer.methods.chordres_flat_kalman_iso import Q_OFFSET, R_FLOOR, R_OFFSET
from nexttransformer.methods.chordres_update_soft_force import FORCE_TAU
from nexttransformer.methods.chordres_update_soft_force.kernels import WRITE_WARPS


@triton.jit
def _softplus(x):
    return tl.maximum(x, 0.) + libdevice.log1p(tl.exp(-tl.abs(x)))


@triton.jit
def _kalman(H, M, P, Z, C, HN, MN, PN, GH, GM, GP, DH, DM, DP, DZ, DC,
            D: tl.constexpr, BLOCK: tl.constexpr, TAU2: tl.constexpr, TOL2: tl.constexpr,
            Q0: tl.constexpr, R0: tl.constexpr, FLOOR: tl.constexpr,
            DIAG: tl.constexpr, BWD: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    mask = lane < D
    idx = row.to(tl.int64) * D + lane
    c = row * 6
    h = tl.load(H + idx, mask, 0.).to(tl.float32)
    m = tl.load(M + idx, mask, 0.).to(tl.float32)
    z = tl.load(Z + idx, mask, 0.).to(tl.float32)
    perp = tl.load(C + c + 1)
    diff = tl.load(C + c + 2) - perp
    beta = tl.load(C + c + 3)
    raw_q = tl.load(C + c + 4) + Q0
    raw_r = tl.load(C + c + 5) + R0
    noise = _softplus(raw_r) + FLOOR
    if DIAG:
        p = tl.load(P + idx, mask, 0.)
    else:
        p = tl.load(P + row)
    prior = beta * beta * p + _softplus(raw_q)
    b = beta * m

    inv = tl.rsqrt(tl.sum(z * z, 0) / D + TAU2)
    f = z * inv
    mm, fm = tl.reduce((m * m, f * m), 0, _pair)
    m2 = mm / D
    den = tl.maximum(m2, 1.e-12)
    along = (fm / D) / den
    step = perp * f + (diff * along) * m
    x = h + step
    xx, sx, ss = tl.reduce((x * x, step * x, step * step), 0, _triple)
    safe_x = tl.where(xx > 0., xx, 1.)
    r = sx / safe_x
    u = step - r * x
    uu = tl.sum(u * u, 0)
    valid = uu > TOL2 * ss
    iv = tl.where(valid, tl.rsqrt(tl.where(valid, uu, 1.)), 0.)
    key = iv * u
    value = iv * uu
    pk = prior * key
    if DIAG:
        pred, projected = tl.reduce((key * b, key * pk), 0, _pair)
        info = D * key * key
    else:
        pred = tl.sum(key * b, 0)
        info = tl.where(valid, 1., 0.)
        projected = prior * info
    innovation_var = noise + projected
    gain = (value - pred) / innovation_var
    post_den = noise + prior * info
    shrink = noise / post_den
    if not BWD:
        tl.store(HN + idx, x, mask)
        tl.store(MN + idx, b + gain * pk, mask)
        if DIAG:
            tl.store(PN + idx, prior * shrink, mask)
        else:
            tl.store(PN + row, prior * shrink)
    else:
        gh = tl.load(GH + idx, mask, 0.).to(tl.float32)
        gm = tl.load(GM + idx, mask, 0.).to(tl.float32)
        # Adjoint of the corrected mean. Include the dependence of the
        # denominator on the key in the diagonal specialization.
        dv = tl.sum(gm * pk, 0) / innovation_var
        dsigma = -dv * gain
        db = gm - dv * key
        dk = gain * prior * gm - dv * b
        ratio = prior / post_den
        if DIAG:
            gp = tl.load(GP + idx, mask, 0.)
            variance_grad = gp * ratio * ratio
            dk += (2. * dsigma) * pk - (2. * D * noise) * variance_grad * key
            da = gain * gm * key + dsigma * key * key + gp * shrink * shrink
            dq, ap, dr_post = tl.reduce((da, da * p, variance_grad * info), 0, _triple)
            dr = dsigma + dr_post
            tl.store(DP + idx, beta * beta * da, mask)
        else:
            gp = tl.load(GP + row)
            da = gain * tl.sum(gm * key, 0) + dsigma * info + gp * shrink * shrink
            dq = da
            ap = da * p
            dr = dsigma + gp * ratio * ratio * info
            tl.store(DP + row, beta * beta * da)

        # Differentiate unit key, target length and both projector arguments.
        kk, bm = tl.reduce((dk * key, db * m), 0, _pair)
        du = iv * (dk - kk * key) + dv * key
        k = tl.sum(du * x, 0) / safe_x
        dh = gh - r * du - k * (u - r * x)
        ds = dh + du - k * x
        sm, sf = tl.reduce((ds * m, ds * f), 0, _pair)
        coeff = diff * (sm / D) / den
        df = perp * ds + coeff * m
        dm = beta * db + (diff * along) * ds + coeff * (
            f - tl.where(m2 >= 1.e-12, 2. * along * m, 0.))
        tl.store(DC + c, 0.)
        tl.store(DC + c + 1, sf - along * sm)
        tl.store(DC + c + 2, along * sm)
        tl.store(DC + c + 3, bm + 2. * beta * ap)
        tl.store(DC + c + 4, dq * tl.sigmoid(raw_q))
        tl.store(DC + c + 5, dr * tl.sigmoid(raw_r))
        tl.store(DH + idx, dh, mask)
        tl.store(DM + idx, dm, mask)
        tl.store(DZ + idx, inv * (df - f * (tl.sum(df * f, 0) / D)), mask)


def _run(h, m, p, z, c, *, outputs=(None,) * 3, incoming=(None,) * 3, grads=(None,) * 5):
    d = h.size(-1)
    _kalman[(h.numel() // d,)](
        h, m, p, z, c, *outputs, *incoming, *grads,
        d, triton.next_power_of_2(d), FORCE_TAU**2, KEY_REL_TOL_SQ,
        Q_OFFSET, R_OFFSET, R_FLOOR, p.size(-1) == d, grads[0] is not None,
        num_warps=WRITE_WARPS.get(d, 4),
    )


class KalmanWrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, m, p, force, controls):
        if p.shape[:-1] != h.shape[:-1] or p.size(-1) not in (1, h.size(-1)) or p.dtype != torch.float32:
            raise ValueError("Expected FP32 variance per token or per token and channel")
        if controls.shape != (*h.shape[:-1], 6) or controls.dtype != torch.float32:
            raise ValueError("Expected six FP32 token controls")
        inputs = tuple(t.contiguous() for t in (h, m, p, force, controls))
        outputs = tuple(torch.empty_like(t) for t in inputs[:3])
        _run(*inputs, outputs=outputs)
        ctx.save_for_backward(*inputs)
        return outputs

    @staticmethod
    def backward(ctx, gh, gm, gp):
        grads = tuple(torch.empty_like(t) for t in ctx.saved_tensors)
        _run(*ctx.saved_tensors, incoming=(gh.contiguous(), gm.contiguous(), gp.contiguous()), grads=grads)
        return grads
