"""Fused angle projection, two-state rotation and next branch RMSNorm."""
import torch
import triton
import triton.language as tl

from nexttransformer.methods.chordres_update_soft_force.read_kernels import _gate_partials


@triton.jit
def _rotate(H, V, U, W, B, HN, VN, READ, GH, GV, GR, DH, DU, DZ,
            D: tl.constexpr, BLOCK: tl.constexpr, TERMINAL: tl.constexpr, BACKWARD: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    mask = lane < D
    idx = row * D + lane
    h = tl.load(H + idx, mask, 0.).to(tl.float32)
    v = tl.load(V + idx, mask, 0.).to(tl.float32)
    u = tl.load(U + idx, mask, 0.).to(tl.float32)
    w = tl.load(W + lane, mask, 0.)
    inv = tl.rsqrt(tl.sum(h * h, 0) / D + 1.1920928955078125e-7)
    proj = tl.sum(h * w, 0) * inv
    theta = tl.load(B) + proj
    s, c = tl.sin(theta), tl.cos(theta)
    velocity = v + u
    hn = c * h + s * velocity
    vn = c * velocity - s * h
    if not TERMINAL:
        x = hn.to(tl.bfloat16).to(tl.float32)
        scale = 1. / tl.sqrt(tl.sum(x * x, 0) / D + 1.1920928955078125e-7)
        read = x * scale
    if not BACKWARD:
        tl.store(HN + idx, hn, mask)
        if not TERMINAL:
            tl.store(VN + idx, vn, mask)
            tl.store(READ + idx, read, mask)
    else:
        gh = tl.load(GH + idx, mask, 0.).to(tl.float32)
        if TERMINAL:
            gv = 0.
        else:
            gv = tl.load(GV + idx, mask, 0.).to(tl.float32)
            gr = tl.load(GR + idx, mask, 0.).to(tl.float32)
            dx = scale * (gr - read * (tl.sum(gr * read, 0) / D))
            gh = (gh + dx.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        # The angle derivative of (hn, vn) is (vn, -hn), before BF16 storage.
        dt = tl.sum(gh * vn - gv * hn, 0)
        dh = c * gh - s * gv + dt * inv * (w - (proj * inv / D) * h)
        tl.store(DH + idx, dh, mask)
        tl.store(DU + idx, s * gh + c * gv, mask)
        tl.store(DZ + 2 * row, dt)
        tl.store(DZ + 2 * row + 1, inv)


class Step(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, v, update, weight, bias, terminal):
        h, v, update = h.contiguous(), v.contiguous(), update.contiguous()
        d = h.size(-1)
        hn = torch.empty_like(h)
        vn = None if terminal else torch.empty_like(h)
        read = None if terminal else torch.empty_like(h)
        _rotate[(h.numel() // d,)](h, v, update, weight, bias, hn, vn, read, None, None, None,
                                   None, None, None, d, triton.next_power_of_2(d), terminal, False, num_warps=2)
        ctx.save_for_backward(h, v, update, weight, bias)
        ctx.terminal = terminal
        return hn, vn, read

    @staticmethod
    def backward(ctx, gh, gv, gr):
        h, v, update, weight, bias = ctx.saved_tensors
        d = h.size(-1)
        rows = h.numel() // d
        dh, du = torch.empty_like(h), torch.empty_like(h)
        dz = weight.new_empty((rows, 2))
        _rotate[(rows,)](h, v, update, weight, bias, None, None, None, gh.contiguous(),
                         None if ctx.terminal else gv.contiguous(), None if ctx.terminal else gr.contiguous(),
                         dh, du, dz, d, triton.next_power_of_2(d), ctx.terminal, True, num_warps=2)
        chunks = triton.cdiv(rows, 256)
        dw, db = weight.new_empty((chunks, 1, d)), bias.new_empty((chunks, 1))
        _gate_partials[(triton.cdiv(d, 64), chunks)](h, dz, dw, db, rows, d, 1, 256, 32, 64)
        # The input velocity and the branch output enter only through their sum.
        return dh, du, du, dw.sum(0), db.sum(0), None
