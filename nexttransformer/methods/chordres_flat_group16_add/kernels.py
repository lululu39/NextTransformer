"""Fused Group16 writes. Save only the 16 extra gate values for SD backward."""
import torch
import triton
import triton.language as tl

from nexttransformer.methods.chordres_flat_complement_delta import KEY_REL_TOL_SQ
from nexttransformer.methods.chordres_flat_complement_delta.kernels import _pair, _triple
from nexttransformer.methods.chordres_update_soft_force import FORCE_TAU
from nexttransformer.methods.chordres_update_soft_force.kernels import WRITE_WARPS


@triton.jit
def _write(H, M, Z, C, W, BETA, HN, MN, GH, GM, DH, DM, DZ, DC, U,
           D: tl.constexpr, BLOCK: tl.constexpr, TAU2: tl.constexpr, TOL2: tl.constexpr,
           SD: tl.constexpr, BWD: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    mask = lane < D
    idx = row.to(tl.int64) * D + lane
    c = row * 20
    groups = tl.arange(0, 16)
    group = tl.where(mask, lane // (D // 16), 0)
    h = tl.load(H + idx, mask, 0.).to(tl.float32)
    m = tl.load(M + idx, mask, 0.).to(tl.float32)
    z = tl.load(Z + idx, mask, 0.).to(tl.float32)
    perp = tl.load(C + c + 1)
    diff = tl.load(C + c + 2) - perp
    eta = tl.load(C + c + 3)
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

    if SD and BWD:
        betas = tl.load(BETA + row * 16 + groups)
    else:
        logits = tl.load(C + c + 4 + groups)
        if SD:
            for g in tl.static_range(16):
                wm = tl.load(W + g * D + lane, mask, 0.)
                wu = tl.load(W + (g + 16) * D + lane, mask, 0.)
                adjustment = tl.sum(wm * m + wu * u, 0)
                logits += tl.where(groups == g, adjustment, 0.)
        betas = tl.sigmoid(logits)
        if SD:
            tl.store(BETA + row * 16 + groups, betas)
    beta = tl.gather(betas, group, axis=0)
    prior = beta * m

    uu = tl.sum(u * u, 0)
    valid = uu > TOL2 * ss
    safe_u = tl.where(valid, uu, 1.)
    rate = tl.where(valid, eta, 0.)
    if SD:
        pred = tl.sum(u * prior, 0) / safe_u
        gain = rate * (1. - pred)
    else:
        gain = rate
    if not BWD:
        tl.store(HN + idx, x, mask)
        tl.store(MN + idx, prior + gain * u, mask)
    else:
        gh = tl.load(GH + idx, mask, 0.).to(tl.float32)
        gm = tl.load(GM + idx, mask, 0.).to(tl.float32)
        ug = tl.sum(u * gm, 0)
        if SD:
            a = rate * (ug / safe_u)
            db = gm - a * u
            du = gain * gm - a * (prior - 2. * pred * u)
            deta = tl.where(valid, ug * (1. - pred), 0.)
        else:
            db = gm
            du = gain * gm
            deta = tl.where(valid, ug, 0.)

        # Only this reduction is group-local. Each group has 96 valid lanes at D=1536.
        part = lane % (BLOCK // 16)
        pos = (lane // (BLOCK // 16)) * (D // 16) + part
        vals = tl.gather(db * m, pos, axis=0)
        bm = tl.sum(tl.reshape(tl.where(part < D // 16, vals, 0.), (16, BLOCK // 16)), 1)
        dgate = bm * betas * (1. - betas)
        tl.store(DC + c + 4 + groups, dgate)
        dm = beta * db
        if SD:
            # Backpropagate the retention decision through both of its inputs.
            tl.store(U + idx, u, mask)
            for g in tl.static_range(16):
                grad = tl.sum(tl.where(groups == g, dgate, 0.), 0)
                dm += grad * tl.load(W + g * D + lane, mask, 0.)
                du += grad * tl.load(W + (g + 16) * D + lane, mask, 0.)

        k = tl.sum(du * x, 0) / safe_x
        dh = gh - r * du - k * (u - r * x)
        ds = dh + du - k * x
        sm, sf = tl.reduce((ds * m, ds * f), 0, _pair)
        coeff = diff * (sm / D) / den
        df = perp * ds + coeff * m
        dm += (diff * along) * ds + coeff * (f - tl.where(m2 >= 1.e-12, 2. * along * m, 0.))
        tl.store(DC + c, 0.)
        tl.store(DC + c + 1, sf - along * sm)
        tl.store(DC + c + 2, along * sm)
        tl.store(DC + c + 3, deta)
        tl.store(DH + idx, dh, mask)
        tl.store(DM + idx, dm, mask)
        tl.store(DZ + idx, inv * (df - f * (tl.sum(df * f, 0) / D)), mask)


class GroupWrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, m, force, controls, state_weight):
        h, m, z, c = (t.contiguous() for t in (h, m, force, controls))
        d = h.size(-1)
        if d % 16 or c.shape != (*h.shape[:-1], 20):
            raise ValueError("Expected 16 equal groups and 20 controls")
        w = state_weight
        if w is not None:
            if w.shape != (32, d):
                raise ValueError("Expected two full-width projections into 16 retention gates")
            w = w.contiguous()
        gates = c.new_empty((*h.shape[:-1], 16)) if w is not None else None
        hn, mn = torch.empty_like(h), torch.empty_like(m)
        _write[(h.numel() // d,)](h, m, z, c, w, gates, hn, mn, None, None, None, None, None, None, None,
                                  d, triton.next_power_of_2(d), FORCE_TAU**2, KEY_REL_TOL_SQ,
                                  w is not None, False, num_warps=WRITE_WARPS.get(d, 4))
        ctx.save_for_backward(h, m, z, c, w, gates)
        return hn, mn

    @staticmethod
    def backward(ctx, gh, gm):
        h, m, z, c, w, gates = ctx.saved_tensors
        d = h.size(-1)
        dh, dm, dz, dc = (torch.empty_like(t) for t in (h, m, z, c))
        u = torch.empty_like(h, dtype=torch.float32) if w is not None else None
        _write[(h.numel() // d,)](h, m, z, c, w, gates, None, None, gh.contiguous(), gm.contiguous(),
                                  dh, dm, dz, dc, u, d, triton.next_power_of_2(d), FORCE_TAU**2,
                                  KEY_REL_TOL_SQ, w is not None, True, num_warps=WRITE_WARPS.get(d, 4))
        dw = None
        if w is not None:
            dl = dc.reshape(-1, 20)[:, 4:].T
            dw = torch.cat((dl @ m.reshape(-1, d).float(), dl @ u.reshape(-1, d)))
        return dh, dm, dz, dc, dw
