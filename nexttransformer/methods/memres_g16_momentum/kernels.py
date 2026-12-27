"""Momentum lookahead and grouped full-displacement writes with FP32 reductions."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from . import GATE_EPS


@triton.jit
def _positive(x):
    # Same softplus evaluation order as the scalar reference.
    shift = tl.maximum(x, 0.0)
    return shift + libdevice.log(libdevice.exp(-shift) + libdevice.exp(x - shift))


@triton.jit
def _step_grad(step, BOUNDED: tl.constexpr):
    # Use the cached FP32 gain in both backwards. No extra sigmoid or activation cache.
    if BOUNDED:
        return step * (1. - .5 * step)
    else:
        return -libdevice.expm1(-step)


@triton.jit
def _gate_partials(
    H,
    DZ,
    PW,
    PB,
    ROWS,
    D: tl.constexpr,
    K: tl.constexpr,
    CHUNK: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    START: tl.constexpr = 0,
    TOTAL: tl.constexpr = 0,
):
    # Slice the controls in place. Matching the fused row stride also preserves
    # the reduction order for the bias when TOTAL + 1 is even.
    stride: tl.constexpr = TOTAL + 1 if TOTAL else K + 1
    tile = tl.program_id(0)
    split = tl.program_id(1)
    col = tile * BC + tl.arange(0, BC)
    controls = tl.arange(0, 16)
    sums = tl.full((16, BC), 0, tl.float32)
    biases = tl.full((16,), 0, tl.float32)
    for offset in tl.static_range(0, CHUNK, BR):
        row = split * CHUNK + offset + tl.arange(0, BR)
        ptrs = row[:, None].to(tl.int64) * D + col[None, :]
        valid = (row[:, None] < ROWS) & (col[None, :] < D)
        x = tl.load(H + ptrs, valid, 0)
        z = tl.load(
            DZ + row[:, None].to(tl.int64) * stride + START + controls[None, :],
            (row[:, None] < ROWS) & (controls[None, :] < K),
            0.0,
        )
        # Two BF16 limbs retain small FP32 control gradients in tensor-core dot products.
        if tile == 0:
            biases += tl.sum(z, 0)
        # Weight gradients use dz * inverse RMS.
        gate_inv = tl.load(DZ + row.to(tl.int64) * stride + (stride - 1), row < ROWS, 0.0)
        z = z * gate_inv[:, None]
        hi = z.to(tl.bfloat16)
        lo = (z - hi.to(tl.float32)).to(tl.bfloat16)
        sums = tl.dot(tl.trans(hi), x, sums)
        sums = tl.dot(tl.trans(lo), x, sums)
    ptrs = (split * K + controls[:, None].to(tl.int64)) * D + col[None, :]
    tl.store(PW + ptrs, sums, (controls[:, None] < K) & (col[None, :] < D))
    if tile == 0:
        tl.store(PB + split * K + controls, biases, controls < K)


@triton.jit
def _relative_scale(h2, m, D: tl.constexpr):
    m2 = tl.sum(m * m, 0) / D
    ratio = tl.sqrt(tl.maximum(h2, 1.e-12)) * tl.rsqrt(tl.maximum(m2, 1.e-12))
    return tl.where((h2 > 0.) & (m2 > 0.), ratio, 0.), m2


@triton.jit
def _relative_grad(h, m, h2, m2, mu, ratio, grad, D: tl.constexpr):
    # Differentiate h + mu * RMS(h)/RMS(m) * m, including both norms.
    dot = tl.sum(m * grad, 0)
    gain = mu * ratio
    dh = grad + h * tl.where(h2 >= 1.e-12, (gain * dot / D) / tl.maximum(h2, 1.e-12), 0.)
    dm = gain * (grad - m * tl.where(m2 >= 1.e-12, (dot / D) / tl.maximum(m2, 1.e-12), 0.))
    return dh, dm, ratio * dot


@triton.jit
def _read_states(h, v, h2, D: tl.constexpr, TAU_SQ: tl.constexpr):
    v2 = tl.sum(v * v, 0) / D
    ih = tl.rsqrt(tl.maximum(h2, 1.e-12))
    if TAU_SQ > 0.:
        iv = tl.rsqrt(v2 + TAU_SQ)
    else:
        iv = tl.rsqrt(tl.maximum(v2, 1.e-12))
    return h * ih, v * iv, ih, iv, v2


@triton.jit
def _blend(h, v, h2, alpha, D: tl.constexpr, TAU_SQ: tl.constexpr):
    x, y, ih, iv, v2 = _read_states(h, v, h2, D, TAU_SQ)
    raw = (1. - alpha) * x + alpha * y
    if TAU_SQ == 0.:
        raw = tl.where(v2 > 0., raw, x)
    return raw, x, y, ih, iv, v2


@triton.jit
def _signed_grad(x, y, ih, iv, h2, mu, grad, D: tl.constexpr):
    # One reduction supplies both the gate derivative and the soft velocity derivative.
    dmu = tl.sum(grad * y, 0)
    dh = ih * (grad - x * tl.where(h2 >= 1.e-12, tl.sum(grad * x, 0) / D, 0.))
    dv = (mu * iv) * (grad - y * (dmu / D))
    return dh, dv, dmu


@triton.jit
def _blend_grad(x, y, ih, iv, h2, v2, alpha, grad, D: tl.constexpr, TAU_SQ: tl.constexpr):
    # Two reductions supply both RMS derivatives and the scalar gate gradient.
    gx, gy = tl.sum(grad * x, 0), tl.sum(grad * y, 0)
    a = alpha if TAU_SQ > 0. else tl.where(v2 > 0., alpha, 0.)
    dh = ((1. - a) * ih) * (grad - x * tl.where(h2 >= 1.e-12, gx / D, 0.))
    # With a positive tau the RMS derivative is active even at v=0.
    radial = gy / D if TAU_SQ > 0. else tl.where(v2 >= 1.e-12, gy / D, 0.)
    dv = (a * iv) * (grad - y * radial)
    return dh, dv, tl.where(v2 > 0., gy - gx, 0.)


@triton.jit
def _read(H, M, W, B, Q, C, DQ, DC, DH, DM, DZ, D: tl.constexpr, K: tl.constexpr,
          BLOCK: tl.constexpr, EPS: tl.constexpr, BWD: tl.constexpr, READOUT: tl.constexpr, RELATIVE: tl.constexpr,
          SOFTMAX: tl.constexpr, TAU_SQ: tl.constexpr, BOUNDED: tl.constexpr, QUERY: tl.constexpr = False,
          SIGNED: tl.constexpr = False, DEFER_NORM: tl.constexpr = False, WRITE: tl.constexpr = 3):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    idx = row.to(tl.int64) * D + lane
    h = tl.load(H + idx, lane < D, 0.).to(tl.float32)
    h2 = tl.sum(h * h, 0) / D
    inv = tl.rsqrt(h2 + EPS)
    c = row * K
    if not BWD:
        for k in tl.static_range(1 if QUERY else 0, K):
            w = tl.load(W + k * D + lane, lane < D, 0.)
            z = tl.load(B + k) + tl.sum(w * h, 0) * inv
            if k == 0 and SIGNED:
                z = 2. * libdevice.tanh(.5 * z)
            elif k == 0 and SOFTMAX:
                z = tl.sigmoid(z)
            elif k == 1 or (k == 2 and WRITE == 3):
                z = 2. * tl.sigmoid(z) if BOUNDED else _positive(z)
            elif k == WRITE and not READOUT:
                z = tl.sigmoid(z)
            tl.store(C + c + k, z)
            if k == 0:
                mu = z
    else:
        mu = tl.load(C + c)

    m = tl.load(M + idx, lane < D, 0.).to(tl.float32)
    if QUERY:
        tl.static_assert(SOFTMAX and not BWD and TAU_SQ > 0.)
        # The log-odds of two scores require just one dot product.
        hx, vx, _, _, _ = _read_states(h, m, h2, D, TAU_SQ)
        weight = tl.load(W + lane, lane < D, 0.)
        mu = tl.sigmoid(tl.load(B) + tl.sum((vx - hx) * weight, 0))
        tl.store(C + c, mu)
        raw = (1. - mu) * hx + mu * vx
    elif SIGNED:
        hx, vx, ih, iv, m2 = _read_states(h, m, h2, D, TAU_SQ)
        raw = hx + mu * vx
    elif SOFTMAX:
        raw, hx, vx, ih, iv, m2 = _blend(h, m, h2, mu, D, TAU_SQ)
    elif RELATIVE:
        ratio, m2 = _relative_scale(h2, m, D)
        raw = h + (mu * ratio) * m
    else:
        raw = h + mu * m
    if DEFER_NORM:
        unit = raw
    else:
        r2 = tl.sum(raw * raw, 0) / D
        ri = tl.rsqrt(tl.maximum(r2, 1.e-12))
        unit = raw * ri
    if not BWD:
        tl.store(Q + idx, unit, lane < D)
    else:
        dq = tl.load(DQ + idx, lane < D, 0.).to(tl.float32)
        dh = dq if DEFER_NORM else ri * (dq - tl.where(r2 >= 1e-12, unit * (tl.sum(dq * unit, 0) / D), 0.))
        if SIGNED:
            dh, dm, dmu = _signed_grad(hx, vx, ih, iv, h2, mu, dh, D)
        elif SOFTMAX:
            dh, dm, dmu = _blend_grad(hx, vx, ih, iv, h2, m2, mu, dh, D, TAU_SQ)
        elif RELATIVE:
            dh, dm, dmu = _relative_grad(h, m, h2, m2, mu, ratio, dh, D)
        else:
            dm = mu * dh
            dmu = tl.sum(m * dh, 0)
        tl.store(DM + idx, dm, lane < D)
        dz = DZ + row * (K + 1)
        tl.store(dz + K, inv)
        dg = tl.full((BLOCK,), 0., tl.float32)
        for k in tl.static_range(K):
            g = tl.load(DC + c + k)
            if k == 1 or (k == 2 and WRITE == 3):
                g *= _step_grad(tl.load(C + c + k), BOUNDED)
            elif k == 0:
                g += dmu
                if SIGNED:
                    g *= 1. - .25 * mu * mu
                elif SOFTMAX:
                    g *= mu * (1. - mu)
            elif k == WRITE and not READOUT:
                gate = tl.load(C + c + k)
                g *= gate * (1. - gate)
            tl.store(dz + k, g)
            dg += g * tl.load(W + k * D + lane, lane < D, 0.)
        x = h * inv
        tl.store(DH + idx, dh + inv * (dg - x * (tl.sum(dg * x, 0) / D)), lane < D)


class Read(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, m, weight, bias, readout=False, relative_mu=False, softmax_read=False, velocity_tau=0., bounded_steps=False, query_read=False, signed_read=False, defer_norm=False, write_start=3):
        ctx.readout = readout
        ctx.relative_mu = relative_mu
        ctx.softmax_read = softmax_read
        ctx.tau_sq = velocity_tau**2
        if query_read:
            raise ValueError("Use ReadForWrite for query reads")
        ctx.bounded_steps = bounded_steps
        ctx.signed_read = signed_read
        ctx.defer_norm = defer_norm
        ctx.write_start = write_start
        h = h.contiguous()
        m = m.contiguous()
        k, d = weight.shape
        q = torch.empty_like(h)
        c = weight.new_empty((*h.shape[:-1], k))
        _read[(h.numel() // d,)](h, m, weight, bias, q, c, None, None, None, None, None,
                                  d, k, triton.next_power_of_2(d), GATE_EPS, False, readout, relative_mu, softmax_read, ctx.tau_sq, ctx.bounded_steps, False, ctx.signed_read, ctx.defer_norm, ctx.write_start, num_warps=1)
        ctx.save_for_backward(h, m, weight, c)
        return q, c

    @staticmethod
    def backward(ctx, dq, dc):
        h, m, weight, controls = ctx.saved_tensors
        k, d = weight.shape
        rows = h.numel() // d
        dh, dm = torch.empty_like(h), torch.empty_like(m)
        dz = weight.new_empty((rows, k + 1))
        _read[(rows,)](h, m, weight, None, None, controls, dq.contiguous(), dc.contiguous(), dh, dm, dz,
                       d, k, triton.next_power_of_2(d), GATE_EPS, True, ctx.readout, ctx.relative_mu, ctx.softmax_read, ctx.tau_sq, ctx.bounded_steps, False, ctx.signed_read, ctx.defer_norm, ctx.write_start, num_warps=1)

        # The two-limb tensor-core reduction handles up to 16 controls.
        splits = triton.cdiv(rows, 256)
        parts, biases = [], []
        for start in range(0, k, 16):
            width = min(16, k - start)
            pw = weight.new_empty((splits, width, d))
            pb = weight.new_empty((splits, width))
            _gate_partials[(triton.cdiv(d, 64), splits)](h, dz, pw, pb, rows, d, width, 256, 32, 64, start, k)
            parts.append(pw.sum(0))
            biases.append(pb.sum(0))
        if len(parts) == 1:
            return dh, dm, parts[0], biases[0], None, None, None, None, None, None, None, None, None
        return dh, dm, torch.cat(parts), torch.cat(biases), None, None, None, None, None, None, None, None, None


@triton.jit
def _pair(a, b, c, d):
    return a + c, b + d


@triton.jit
def _write(H, M, F, C, HN, MN, GH, GM, DH, DM, DF, DC, D: tl.constexpr,
           K: tl.constexpr, BLOCK: tl.constexpr, ETA_FIRST: tl.constexpr, BWD: tl.constexpr,
           FIXED_BETA: tl.constexpr, BETA_SCALE: tl.constexpr, WRITE: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    mask = lane < D
    idx = row.to(tl.int64) * D + lane
    c = row * K
    h = tl.load(H + idx, mask, 0.).to(tl.float32)
    m = tl.load(M + idx, mask, 0.).to(tl.float32)
    f = tl.load(F + idx, mask, 0.).to(tl.float32)
    perp = tl.load(C + c + 1)
    if WRITE == 2:
        step = perp * f
    else:
        diff = tl.load(C + c + 2) - perp
        mm, fm = tl.reduce((m * m, f * m), 0, _pair)
        m2 = mm / D
        den = tl.maximum(m2, 1.e-12)
        along = (fm / D) / den
        step = perp * f + (diff * along) * m
    x = h + step
    if BWD:
        dh = tl.load(GH + idx, mask, 0.).to(tl.float32)
        ds = dh
        dm = tl.full((BLOCK,), 0., tl.float32)
    if FIXED_BETA is not None:
        # The first write control is the activated eta for fixed retention.
        eta = tl.load(C + c + WRITE)
        if BWD:
            gm = tl.load(GM + idx, mask, 0.).to(tl.float32)
            if FIXED_BETA == 1:
                dm = gm
            ds = dh + eta * gm
            tl.store(DC + c + WRITE, tl.sum(step * gm, 0))
        else:
            velocity = eta * step
            if FIXED_BETA == 1:
                velocity += m
            tl.store(MN + idx, velocity, mask)
    elif K == WRITE + 1:
        # Terminal readout uses the incoming velocity and the same BF16 position as A.
        gamma = tl.load(C + c + WRITE)
        if BWD:
            dm = gamma * dh
            tl.store(DC + c + WRITE, tl.sum(dh * m, 0))
        else:
            x = x.to(tl.bfloat16).to(tl.float32) + gamma * m
    if not BWD:
        tl.store(HN + idx, x, mask)

    if K > WRITE + 1:
        groups: tl.constexpr = 16 if K == 21 else K - WRITE - 1
        # The first write control is activated in Read. Keep both trained gate layouts.
        group = lane // (D // groups)
        if ETA_FIRST:
            eta = tl.load(C + c + WRITE)
            beta = tl.sigmoid(tl.load(C + c + WRITE + 1 + group, mask, 0.))
        else:
            slot = tl.where(group == 0, WRITE, WRITE + 1 + group)
            z = tl.load(C + c + slot, mask, 0.)
            beta = tl.where(group == 0, z, tl.sigmoid(z))
            eta = tl.sigmoid(tl.load(C + c + WRITE + 1))
        # Scale after decoding all groups. The separate eta read stays unscaled.
        if BETA_SCALE != 1.:
            beta *= BETA_SCALE
        if BWD:
            gm = tl.load(GM + idx, mask, 0.).to(tl.float32)
        if not BWD or K == 21:
            candidate = tl.fma(beta, m, eta * step)
        if K == 21:
            # Project the entire candidate against the unrounded new position.
            strength = tl.sigmoid(tl.load(C + c + 20))
            xx, xy = tl.reduce((x * x, x * candidate), 0, _pair)
            inv = 1. / tl.where(xx > 0., xx, 1.)
            radial = xy * inv
            if BWD:
                dot = tl.sum(gm * x, 0)
                tl.store(DC + c + 20, -radial * dot * strength * (1. - strength))
                # x = h + step and candidate = beta*m + eta*step both depend on step.
                dh -= strength * (radial * gm + (dot * inv) * (candidate - 2. * radial * x))
                gm -= (strength * dot * inv) * x
            else:
                candidate -= (strength * radial) * x
        if not BWD:
            tl.store(MN + idx, candidate, mask)
        else:
            dm = beta * gm
            ds = dh + eta * gm
            deta = tl.sum(step * gm, 0)
            # Pad each contiguous group separately for non-power-of-two widths.
            part = lane % (BLOCK // groups)
            pos = (lane // (BLOCK // groups)) * (D // groups) + part
            vals = tl.gather(gm * m, pos, axis=0)
            padded = tl.where(part < D // groups, vals, 0.)
            bm = tl.sum(tl.reshape(padded, (groups, BLOCK // groups)), 1)
            # Group zero has its sigmoid derivative applied in the read backward.
            if BETA_SCALE != 1.:
                bm *= BETA_SCALE
            g = tl.arange(0, groups)
            if ETA_FIRST:
                b = tl.sigmoid(tl.load(C + c + WRITE + 1 + g))
                tl.store(DC + c + WRITE + 1 + g, bm * b * (1. - b))
                tl.store(DC + c + WRITE, deta)
            else:
                slots = tl.where(g == 0, WRITE, WRITE + 1 + g)
                b = tl.sigmoid(tl.load(C + c + slots))
                tl.store(DC + c + slots, tl.where(g == 0, bm, bm * b * (1. - b)))
                tl.store(DC + c + WRITE + 1, deta * eta * (1. - eta))

    if BWD:
        tl.store(DC + c, 0.)
        if WRITE == 2:
            df = perp * ds
            tl.store(DC + c + 1, tl.sum(ds * f, 0))
        else:
            sm, sf = tl.reduce((ds * m, ds * f), 0, _pair)
            coeff = diff * (sm / D) / den
            df = perp * ds + coeff * m
            dm = dm + (diff * along) * ds + coeff * (
                f - tl.where(m2 >= 1.e-12, 2. * along * m, 0.))
            tl.store(DC + c + 1, sf - along * sm)
            tl.store(DC + c + 2, along * sm)
        tl.store(DH + idx, dh, mask)
        tl.store(DM + idx, dm, mask)
        tl.store(DF + idx, df, mask)


_WRITE_WARPS = {256: 1, 384: 1, 1024: 2, 1536: 2}


class Write(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, m, force, controls, eta_first, fixed_beta=None, beta_scale=1., write_start=3):
        h, m, force, controls = (x.contiguous() for x in (h, m, force, controls))
        d, k = h.size(-1), controls.size(-1)
        groups = 16 if k == 21 else k - write_start - 1
        sizes = (2, 3, 19) if write_start == 2 else (3, 4, 5, 8, 20, 21)
        if k not in sizes or (groups > 0 and d % groups) or (k == 21 and eta_first):
            raise ValueError("Invalid Momentum control count or group width")
        ctx.grid = (h.numel() // d,)
        if fixed_beta is not None and (k != write_start + 1 or fixed_beta not in (0, 1)):
            raise ValueError("Fixed retention requires one write control and beta in {0, 1}")
        ctx.fixed_beta = fixed_beta
        ctx.beta_scale = beta_scale
        ctx.write_start = write_start
        ctx.sizes = d, k, triton.next_power_of_2(d), eta_first
        ctx.warps = _WRITE_WARPS.get(d, 4)
        hn = torch.empty_like(h)
        mn = torch.empty_like(m) if groups > 0 or fixed_beta is not None else None
        _write[ctx.grid](h, m, force, controls, hn, mn, None, None, None, None, None, None,
                         *ctx.sizes, False, ctx.fixed_beta, ctx.beta_scale, ctx.write_start, num_warps=ctx.warps)
        ctx.save_for_backward(h, m, force, controls)
        return hn, mn

    @staticmethod
    def backward(ctx, gh, gm):
        h, m, force, controls = ctx.saved_tensors
        dh, dm, df, dc = map(torch.empty_like, ctx.saved_tensors)
        _write[ctx.grid](h, m, force, controls, None, None, gh.contiguous(),
                         gm.contiguous() if gm is not None else None, dh, dm, df, dc,
                         *ctx.sizes, True, ctx.fixed_beta, ctx.beta_scale, ctx.write_start, num_warps=ctx.warps)
        return dh, dm, df, dc, None, None, None, None
