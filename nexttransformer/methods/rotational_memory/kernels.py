"""One program per token. Recompute the rank-two exponential in backward."""
import torch
import triton
import triton.language as tl


@triton.jit
def _step(H, M, U, E, L, HN, MN, READ, GH, GM, GR, DH, DM, DU, DS,
          D: tl.constexpr, BLOCK: tl.constexpr, BACKWARD: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    idx = row * D + lane
    mask = lane < D
    h = tl.load(H + idx, mask, 0.).to(tl.float32)
    m = tl.load(M + idx, mask, 0.).to(tl.float32)
    u = tl.load(U + idx, mask, 0.).to(tl.float32)
    eta, gain = tl.load(E), tl.load(L)

    a = tl.sum(h * h, 0) / D
    p = tl.sum(h * m, 0) / D
    denom = tl.maximum(a, 1.e-20)
    r = (tl.sum(h * u, 0) / D) / denom
    t = u - r * h
    b = tl.sum(t * t, 0) / D
    q = tl.sum(t * m, 0) / D

    # Rodrigues coefficients in squared angle, including eta=0 and u=0.
    x = eta * eta * a * b
    small = x < 1.e-2
    safe = tl.maximum(x, 1.e-2)
    angle = tl.sqrt(safe)
    cos = tl.cos(angle)
    sinc = tl.where(small, 1. + x * (-1./6. + x * (1./120. - x/5040.)), tl.sin(angle) / angle)
    cosc = tl.where(small, -.5 + x * (1./24. + x * (-1./720. + x/40320.)), (cos - 1.) / safe)
    s, z = eta * sinc, eta * eta * cosc
    ct, ch = s * p + z * a * q, z * b * p - s * q
    hn = (h + u).to(tl.bfloat16).to(tl.float32)
    mn = (m + ct * t + ch * h).to(tl.bfloat16).to(tl.float32)
    raw = (hn + gain * mn).to(tl.bfloat16).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(raw * raw, 0) / D + 1.1920928955078125e-7)
    read = raw * inv
    if not BACKWARD:
        tl.store(HN + idx, hn, mask)
        tl.store(MN + idx, mn, mask)
        tl.store(READ + idx, read, mask)
    else:
        gh = tl.load(GH + idx, mask, 0.).to(tl.float32)
        gm = tl.load(GM + idx, mask, 0.).to(tl.float32)
        gr = tl.load(GR + idx, mask, 0.).to(tl.float32)
        draw = ((gr - read * (tl.sum(gr * read, 0) / D)) * inv).to(tl.bfloat16).to(tl.float32)
        dl = tl.sum(draw * mn, 0)
        # Match the reference accumulation at the two BF16 state boundaries.
        g = (gm + (gain * draw).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        skip = (gh + draw).to(tl.bfloat16).to(tl.float32)

        # Pull the two in-plane coefficients back to a, b, p, q and eta.
        gt, ghm = tl.sum(g * t, 0), tl.sum(g * h, 0)
        gp = s * gt + z * b * ghm
        gq = z * a * gt - s * ghm
        gs = p * gt - q * ghm
        gz = a * q * gt + b * p * ghm
        ds = tl.where(small, -1./3. + x * (1./30. - x/840.), (cos - sinc) / safe)
        dz = tl.where(small, 1./12. + x * (-1./180. + x/6720.), (-sinc - 2. * cosc) / safe)
        gx = .5 * eta * (ds * gs + eta * dz * gz)
        ga = z * q * gt + eta * eta * b * gx
        gb = z * p * ghm + eta * eta * a * gx
        de = sinc * gs + 2. * eta * (cosc * gz + a * b * gx)

        # t = u - r*h. Both the plane and the angle depend on h and u.
        dt = ct * g + (gq * m + 2. * gb * t) / D
        dr = -tl.sum(dt * h, 0) / denom
        ga -= tl.where(a >= 1.e-20, r * dr, 0.)
        dh = ch * g - r * dt + (gp * m + 2. * ga * h + dr * u) / D
        tl.store(DH + idx, skip + dh, mask)
        tl.store(DM + idx, g + (gp * h + gq * t) / D, mask)
        tl.store(DU + idx, skip + dt + (dr / D) * h, mask)
        tl.store(DS + 2 * row, de)
        tl.store(DS + 2 * row + 1, dl)


class Step(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, m, u, eta, gain):
        h, m, u = h.contiguous(), m.contiguous(), u.contiguous()
        d = h.size(-1)
        outputs = tuple(torch.empty_like(h) for _ in range(3))
        _step[(h.numel() // d,)](h, m, u, eta, gain, *outputs, None, None, None, None, None, None, None,
                                d, triton.next_power_of_2(d), False, num_warps=4)
        ctx.save_for_backward(h, m, u, eta, gain)
        return outputs

    @staticmethod
    def backward(ctx, gh, gm, gr):
        h, m, u, eta, gain = ctx.saved_tensors
        d = h.size(-1)
        rows = h.numel() // d
        grads = tuple(torch.empty_like(h) for _ in range(3))
        ds = eta.new_empty((rows, 2))
        _step[(rows,)](h, m, u, eta, gain, None, None, None, gh.contiguous(), gm.contiguous(), gr.contiguous(),
                       *grads, ds, d, triton.next_power_of_2(d), True, num_warps=4)
        return *grads, *ds.sum(0).unbind()
