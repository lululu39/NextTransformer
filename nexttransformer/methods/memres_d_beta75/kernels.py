"""MemRes-D BF16 read, grouped retention and full-width Delta write with FP32 reductions."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from . import GATE_EPS, GROUPS, KEY_REL_TOL_SQ


@triton.jit
def _positive(x):
    # Same softplus evaluation order as the scalar reference.
    shift = tl.maximum(x, 0.0)
    return shift + libdevice.log(libdevice.exp(-shift) + libdevice.exp(x - shift))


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
):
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
            DZ + row[:, None].to(tl.int64) * (K + 1) + controls[None, :],
            (row[:, None] < ROWS) & (controls[None, :] < K),
            0.0,
        )
        # Two BF16 limbs retain small FP32 control gradients in tensor-core dot products.
        if tile == 0:
            biases += tl.sum(z, 0)
        # Weight gradients use dz * inverse RMS.
        gate_inv = tl.load(DZ + row.to(tl.int64) * (K + 1) + K, row < ROWS, 0.0)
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
def _read(H, M, W, B, Q, C, DQ, DC, DH, DM, DZ, D: tl.constexpr, K: tl.constexpr,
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
            if k == 1 or k == 2:
                z = _positive(z)
            elif k == 3:
                z = tl.sigmoid(z)
            tl.store(C + c + k, z)
            if k == 0:
                mu = z
    else:
        mu = tl.load(C + c)

    m = tl.load(M + idx, lane < D, 0.).to(tl.float32)
    raw = h + mu * m
    r2 = tl.sum(raw * raw, 0) / D
    ri = tl.rsqrt(tl.maximum(r2, 1e-12))
    unit = raw * ri
    if not BWD:
        tl.store(Q + idx, unit, lane < D)
    else:
        dq = tl.load(DQ + idx, lane < D, 0.).to(tl.float32)
        dh = ri * (dq - tl.where(r2 >= 1e-12, unit * (tl.sum(dq * unit, 0) / D), 0.))
        tl.store(DM + idx, mu * dh, lane < D)
        dmu = tl.sum(m * dh, 0)
        dz = DZ + row * (K + 1)
        tl.store(dz + K, inv)
        dg = tl.full((BLOCK,), 0., tl.float32)
        for k in tl.static_range(K):
            g = tl.load(DC + c + k)
            if k == 1 or k == 2:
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
    def forward(ctx, h, m, weight, bias):
        h = h.contiguous()
        m = m.contiguous()
        k, d = weight.shape
        q = torch.empty_like(h)
        c = weight.new_empty((*h.shape[:-1], k))
        _read[(h.numel() // d,)](h, m, weight, bias, q, c, None, None, None, None, None,
                                  d, k, triton.next_power_of_2(d), GATE_EPS, False, num_warps=1)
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
                       d, k, triton.next_power_of_2(d), GATE_EPS, True, num_warps=1)

        # The two-limb tensor-core reduction handles up to 16 controls.
        # Each tile carries the same inverse RMS in its final column.
        splits = triton.cdiv(rows, 256)
        parts, biases = [], []
        for chunk in dz[:, :k].split(16, dim=1):
            width = chunk.size(1)
            packed = dz if k == width else torch.cat((chunk, dz[:, k:]), dim=1)
            pw = weight.new_empty((splits, width, d))
            pb = weight.new_empty((splits, width))
            _gate_partials[(triton.cdiv(d, 64), splits)](h, packed, pw, pb, rows, d, width, 256, 32, 64)
            parts.append(pw.sum(0))
            biases.append(pb.sum(0))
        if len(parts) == 1:
            return dh, dm, parts[0], biases[0]
        return dh, dm, torch.cat(parts), torch.cat(biases)


@triton.jit
def _pair(a, b, c, d):
    return a + c, b + d


@triton.jit
def _triple(a, b, c, d, e, f):
    return a + d, b + e, c + f


@triton.jit
def _write(H, M, Z, C, HN, MN, GH, GM, DH, DM, DZ, DC, D: tl.constexpr,
           K: tl.constexpr, BLOCK: tl.constexpr, TOL2: tl.constexpr, BWD: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    mask = lane < D
    idx = row.to(tl.int64) * D + lane
    c = row * K
    h = tl.load(H + idx, mask, 0.).to(tl.float32)
    m = tl.load(M + idx, mask, 0.).to(tl.float32)
    f = tl.load(Z + idx, mask, 0.).to(tl.float32)
    perp = tl.load(C + c + 1)
    diff = tl.load(C + c + 2) - perp
    mm, fm = tl.reduce((m * m, f * m), 0, _pair)
    m2 = mm / D
    den = tl.maximum(m2, 1.e-12)
    along = (fm / D) / den
    step = perp * f + (diff * along) * m
    x = h + step

    if K == 3:
        # Final FFN has no outgoing memory.
        if BWD:
            dh = tl.load(GH + idx, mask, 0.).to(tl.float32)
            ds = dh
            beta = 0.
            db = tl.full((BLOCK,), 0., tl.float32)
        else:
            tl.store(HN + idx, x, mask)
    else:
        group = lane // (D // 16)
        slot = tl.where(group == 0, 3, 4 + group)
        z_beta = tl.load(C + c + slot, mask, 0.)
        beta = tl.where(group == 0, z_beta, tl.sigmoid(z_beta))
        eta = tl.sigmoid(tl.load(C + c + 4))

        xx, sx, ss = tl.reduce((x * x, step * x, step * step), 0, _triple)
        safe_x = tl.where(xx > 0., xx, 1.)
        r = sx / safe_x
        u = step - r * x
        prior = beta * m
        if BWD:
            gh = tl.load(GH + idx, mask, 0.).to(tl.float32)
            gm = tl.load(GM + idx, mask, 0.).to(tl.float32)
            uu, ub, ug = tl.reduce((u * u, u * prior, u * gm), 0, _triple)
        else:
            uu, ub = tl.reduce((u * u, u * prior), 0, _pair)
        valid = uu > TOL2 * ss
        safe_u = tl.where(valid, uu, 1.)
        pred = ub / safe_u
        rate = tl.where(valid, eta, 0.)
        gain = rate * (1. - pred)
        if not BWD:
            tl.store(HN + idx, x, mask)
            tl.store(MN + idx, prior + gain * u, mask)
        else:
            # Differentiate both the prediction error and the direction of the write.
            a = rate * (ug / safe_u)
            db = gm - a * u
            du = gain * gm - a * (prior - 2. * pred * u)
            ux = tl.sum(du * x, 0)
            # Pad the 16 local beta reductions without padding the global Delta key.
            part = lane % (BLOCK // 16)
            pos = (lane // (BLOCK // 16)) * (D // 16) + part
            vals = tl.gather(db * m, pos, axis=0)
            bm = tl.sum(tl.reshape(tl.where(part < D // 16, vals, 0.), (16, BLOCK // 16)), 1)
            k = ux / safe_x
            dh = gh - r * du - k * (u - r * x)
            ds = dh + du - k * x
            g = tl.arange(0, 16)
            slots = tl.where(g == 0, 3, 4 + g)
            b = tl.sigmoid(tl.load(C + c + slots))
            tl.store(DC + c + slots, tl.where(g == 0, bm, bm * b * (1. - b)))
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
        tl.store(DZ + idx, df, mask)


# Keep the same per-width reduction layout as the trained checkpoints.
_WRITE_WARPS = {256: 1, 384: 1, 1024: 2, 1536: 2}


class Write(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, m, force, controls):
        h, m, force, controls = (x.contiguous() for x in (h, m, force, controls))
        d, k = h.size(-1), controls.size(-1)
        if d % GROUPS or k not in (3, GROUPS + 4):
            raise ValueError("Invalid MemRes-D control count or group width")
        hn, mn = torch.empty_like(h), None if k == 3 else torch.empty_like(m)
        _write[(h.numel() // d,)](h, m, force, controls, hn, mn, None, None, None, None, None, None,
                                  d, k, triton.next_power_of_2(d), KEY_REL_TOL_SQ, False,
                                  num_warps=_WRITE_WARPS.get(d, 4))
        ctx.save_for_backward(h, m, force, controls)
        return hn, mn

    @staticmethod
    def backward(ctx, gh, gm):
        h, m, force, controls = ctx.saved_tensors
        d, k = h.size(-1), controls.size(-1)
        dh, dm, dz, dc = (torch.empty_like(x) for x in (h, m, force, controls))
        _write[(h.numel() // d,)](h, m, force, controls, None, None, gh.contiguous(),
                                  gm.contiguous() if gm is not None else None,
                                  dh, dm, dz, dc, d, k, triton.next_power_of_2(d), KEY_REL_TOL_SQ, True,
                                  num_warps=_WRITE_WARPS.get(d, 4))
        return dh, dm, dz, dc
