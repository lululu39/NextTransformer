"""SingleNorm read with four global projections and 16 disjoint beta segments."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from nexttransformer.methods.chordres_update_soft_force import GATE_EPS
from nexttransformer.methods.chordres_update_soft_force.read_kernels import _positive


@triton.jit
def _read(H, M, W, B, Q, C, DQ, DC, DH, DM, DZ,
          D: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr, BWD: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    valid = lane < D
    base = row.to(tl.int64) * D
    idx = base + lane
    c = row * 20
    h = tl.load(H + idx, valid, 0.).to(tl.float32)
    inv = tl.rsqrt(tl.sum(h * h, 0) / D + EPS)
    m = tl.load(M + idx, valid, 0.).to(tl.float32)
    if not BWD:
        for j in tl.static_range(4):
            k = 4 if j == 3 else j
            w = tl.load(W + k * D + lane, valid, 0.)
            z = tl.load(B + k) + tl.sum(w * h, 0) * inv
            if j == 1 or j == 2:
                z = _positive(z)
            tl.store(C + c + k, z)
            if j == 0:
                mu = z
    else:
        mu = tl.load(C + c)

    # Preserve the global reduction order for lookahead and step controls.
    raw = h + mu * m
    r2 = tl.sum(raw * raw, 0) / D
    ri = tl.rsqrt(tl.maximum(r2, 1.e-12))
    q = raw * ri
    group = tl.arange(0, 16)
    slot = tl.where(group == 0, 3, 4 + group)
    # Only these two reductions have 16 separate denominators and directions.
    local = tl.arange(0, BLOCK // 16)
    col = group[:, None] * (D // 16) + local[None, :]
    x = tl.load(H + base + col, local[None, :] < D // 16, 0.).to(tl.float32)
    bw = tl.load(W + 3 * D + col, local[None, :] < D // 16, 0.)
    linv = tl.rsqrt(tl.sum(x * x, 1) / (D // 16) + EPS)
    proj = tl.sum(x * bw, 1) * linv
    if not BWD:
        beta = tl.load(B + slot) + proj
        tl.store(C + c + slot, tl.where(group == 0, tl.sigmoid(beta), beta))
        tl.store(Q + idx, q, valid)
    else:
        dy = tl.load(DQ + idx, valid, 0.).to(tl.float32)
        dh = ri * (dy - tl.where(r2 >= 1.e-12, q * (tl.sum(dy * q, 0) / D), 0.))
        tl.store(DM + idx, mu * dh, valid)
        dmu = tl.sum(m * dh, 0)
        dz = DZ + row * 40
        dg = tl.full((BLOCK,), 0., tl.float32)
        for j in tl.static_range(4):
            k = 4 if j == 3 else j
            g = tl.load(DC + c + k)
            if j == 1 or j == 2:
                g *= -libdevice.expm1(-tl.load(C + c + k))
            elif j == 0:
                g += dmu
            tl.store(dz + k, g)
            tl.store(dz + 20 + k, g * inv)
            dg += g * tl.load(W + k * D + lane, valid, 0.)
        unit = h * inv
        dh += inv * (dg - unit * (tl.sum(dg * unit, 0) / D))

        # Group zero's sigmoid belongs to the read. The other 15 are in DeltaWrite.
        b0 = tl.load(C + c + 3)
        gb = tl.load(DC + c + slot) * tl.where(group == 0, b0 * (1. - b0), 1.)
        tl.store(dz + slot, gb)
        tl.store(dz + 20 + slot, gb * linv)
        gid = tl.where(valid, lane // (D // 16), 0)
        scale = tl.gather(gb * linv, gid, axis=0)
        factor = tl.gather(proj * linv / (D // 16), gid, axis=0)
        w = tl.load(W + 3 * D + lane, valid, 0.)
        dh += scale * (w - factor * h)
        tl.store(DH + idx, dh, valid)


@triton.jit
def _partials(H, DZ, PW, N, D: tl.constexpr, CHUNK: tl.constexpr, BC: tl.constexpr):
    # Each column tile belongs to one group, so it needs just one beta gradient.
    tile, split = tl.program_id(0), tl.program_id(1)
    tiles = tl.cdiv(D // 16, BC)
    g = tile // tiles
    pos = (tile % tiles) * BC + tl.arange(0, BC)
    col = g * (D // 16) + pos
    k = tl.arange(0, 16)
    slot = tl.where(k == 3, tl.where(g == 0, 3, 4 + g), k)
    acc = tl.full((16, BC), 0., tl.float32)
    for offset in tl.static_range(0, CHUNK, 32):
        row = split * CHUNK + offset + tl.arange(0, 32)
        x = tl.load(H + row[:, None].to(tl.int64) * D + col[None, :],
                    (row[:, None] < N) & (pos[None, :] < D // 16), 0.)
        z = tl.load(DZ + row[:, None] * 40 + 20 + slot[None, :],
                    (row[:, None] < N) & (k[None, :] < 5), 0.)
        hi = z.to(tl.bfloat16)
        lo = (z - hi.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(tl.trans(hi), x, acc)
        acc = tl.dot(tl.trans(lo), x, acc)
    tl.store(PW + (split * 5 + k[:, None]) * D + col[None, :], acc,
             (k[:, None] < 5) & (pos[None, :] < D // 16))


class LocalRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, m, weight, bias):
        h, m = h.contiguous(), m.contiguous()
        d = h.size(-1)
        if d % 16 or weight.shape != (5, d) or bias.shape != (20,):
            raise ValueError("Expected 16 equal groups, five packed rows and 20 biases")
        q = torch.empty_like(h)
        c = weight.new_empty((*h.shape[:-1], 20))
        _read[(h.numel() // d,)](h, m, weight, bias, q, c, None, None, None, None, None,
                                  d, triton.next_power_of_2(d), GATE_EPS, False, num_warps=1)
        ctx.save_for_backward(h, m, weight, c)
        return q, c

    @staticmethod
    def backward(ctx, dq, dc):
        h, m, weight, c = ctx.saved_tensors
        d = h.size(-1)
        rows = h.numel() // d
        dh, dm = torch.empty_like(h), torch.empty_like(m)
        dz = weight.new_empty((rows, 40))
        _read[(rows,)](h, m, weight, None, None, c, dq.contiguous(), dc.contiguous(), dh, dm, dz,
                       d, triton.next_power_of_2(d), GATE_EPS, True, num_warps=1)
        splits = triton.cdiv(rows, 256)
        pw = weight.new_empty((splits, 5, d))
        _partials[(16 * triton.cdiv(d // 16, 32), splits)](h, dz, pw, rows, d, 256, 32)
        return dh, dm, pw.sum(0), dz[:, :20].sum(0)
