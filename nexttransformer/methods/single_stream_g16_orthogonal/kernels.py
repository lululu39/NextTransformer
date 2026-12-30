"""BF16 gate GEMMs with FP32 accumulation and a BF16 tensor-core Cayley correction."""
import torch
import triton
import triton.language as tl

from flash_residuals.ops.common._primitives import _bf


@triton.jit
def _project(X, W, B, Scale, Z, Raw, N, G: tl.constexpr, M: tl.constexpr, K: tl.constexpr):
    width: tl.constexpr = 3 * G + 1
    r = tl.program_id(0) * M + tl.arange(0, M)
    k = tl.arange(0, K)
    acc = tl.full((M, K), 0., tl.float32)
    for t in range(12):
        j = t * 128 + tl.arange(0, 128)
        x = tl.load(X + r[:, None] * 1536 + j[None, :], r[:, None] < N, 0.)
        w = tl.load(W + k[:, None] * 1536 + j[None, :], k[:, None] < width, 0.)
        acc = tl.dot(x, tl.trans(w.to(tl.bfloat16)), acc)
    s = tl.load(Scale + k // G, k < width, 0.)
    b = tl.load(B + k, k < width, 0.)
    gate = tl.sigmoid(acc * s[None, :] + b[None, :]) * tl.where(k < G, 1., 2.)[None, :]
    off = r[:, None] * width + k[None, :]
    live = (r[:, None] < N) & (k[None, :] < width)
    tl.store(Z + off, gate, live)
    if Raw is not None:
        tl.store(Raw + off, acc, live)


@triton.jit
def _read(X, Gates, Y, DQ, DC, Scale, DZ, DL, Inv, G: tl.constexpr, C: tl.constexpr):
    width: tl.constexpr = 3 * G + 1
    r = tl.program_id(0)
    g = tl.arange(0, G)
    j = tl.arange(0, C)
    off = (r * G + g[:, None]) * (1536 // G) + j[None, :]
    live = j[None, :] < 1536 // G
    x = tl.load(X + off, live, 0.).to(tl.float32)
    if Inv is not None:
        x = _bf(x * tl.load(Inv + r))
    if DQ is None:
        mu = tl.load(Gates + r * width + 2 * G + g)
        tl.store(Y + off, mu[:, None] * x, live)
    else:
        dq = tl.load(DQ + off, live, 0.).to(tl.float32)
        dmu = tl.sum(dq * x, 1)
        for i in tl.static_range(3):
            idx = r * width + i * G + g
            a = tl.load(Gates + idx)
            d = tl.load(DC + idx)
            if i == 2:
                d += dmu
            dl = d * a * (1. - a * (1. if i == 0 else .5))
            tl.store(DL + idx, dl)
            tl.store(DZ + idx, dl * tl.load(Scale + i))
        idx_a = r * width + 3 * G
        a0 = tl.load(Gates + idx_a)
        da = tl.load(DC + idx_a) * a0 * (1. - a0 * .5)
        tl.store(DL + idx_a, da)
        tl.store(DZ + idx_a, da * tl.load(Scale + 3))


@triton.jit
def _grad_x(W, Gates, DQ, DZ, DX, N, G: tl.constexpr, M: tl.constexpr, K: tl.constexpr):
    width: tl.constexpr = 3 * G + 1
    r = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.program_id(1) * 128 + tl.arange(0, 128)
    k = tl.arange(0, K)
    live = r[:, None] < N
    z = tl.load(DZ + r[:, None] * width + k[None, :], live & (k[None, :] < width), 0.)
    w = tl.load(W + k[:, None] * 1536 + j[None, :], k[:, None] < width, 0.)
    a = tl.dot(z.to(tl.bfloat16), w.to(tl.bfloat16))
    idx = r[:, None] * 1536 + j[None, :]
    dq = tl.load(DQ + idx, live, 0.).to(tl.float32)
    first = tl.program_id(1) * 128 // (1536 // G)
    mu = tl.load(Gates + r * width + 2 * G + first, r < N, 0.)[:, None]
    if G >= 8:
        right = tl.load(Gates + r * width + 2 * G + first + 1, (r < N) & (first < G - 1), 0.)
        mu = tl.where(j[None, :] >= (first + 1) * (1536 // G), right[:, None], mu)
    tl.store(DX + idx, a + mu * dq, live)


@triton.jit
def _grad_w(X, Inv, DZ, Parts, N, G: tl.constexpr, K: tl.constexpr, M: tl.constexpr, CHUNK: tl.constexpr):
    width: tl.constexpr = 3 * G + 1
    j = tl.program_id(0) * 128 + tl.arange(0, 128)
    part = tl.program_id(1)
    k = tl.arange(0, K)
    dw = tl.full((K, 128), 0., tl.float32)
    for i in range(0, CHUNK, M):
        r = part * CHUNK + i + tl.arange(0, M)
        x = tl.load(X + r[:, None] * 1536 + j[None, :], r[:, None] < N, 0.)
        if Inv is not None:
            x = (x.to(tl.float32) * tl.load(Inv + r, r < N, 0.)[:, None]).to(tl.bfloat16)
        dz = tl.load(DZ + r[:, None] * width + k[None, :], (r[:, None] < N) & (k[None, :] < width), 0.)
        dw = tl.dot(tl.trans(dz.to(tl.bfloat16)), x, dw)
    tl.store(Parts + (part * width + k[:, None]) * 1536 + j[None, :], dw, k[:, None] < width)


@triton.jit
def _mix(H, F, Gates, Delta, Y, DY, DH, DF, DC, DQ, G: tl.constexpr, C: tl.constexpr, TILE: tl.constexpr):
    # Split each group into 16/G strips of 96 channels. A block-diagonal
    # repetition of Delta operates on all 16 strips in one tensor-core tile.
    width: tl.constexpr = 3 * G + 1
    r = tl.program_id(0)
    tile = tl.program_id(1)
    i = tl.arange(0, 16)
    g = i % G
    strip = i // G
    j = tile * TILE + tl.arange(0, C)
    idx = r * 1536 + (g[:, None] * (1536 // G) + strip[:, None] * 96) + j[None, :]
    live = (j[None, :] < 96) & (j[None, :] < (tile + 1) * TILE)
    h = tl.load(H + idx, live, 0.).to(tl.float32)
    f = tl.load(F + idx, live, 0.).to(tl.float32)
    b = tl.load(Gates + r * width + g)
    e = tl.load(Gates + r * width + G + g)
    a = tl.load(Gates + r * width + 3 * G)
    block = strip[:, None] == strip[None, :]
    dq = tl.load(Delta + g[:, None] * G + g[None, :], block, 0.).to(tl.bfloat16)
    old = h * b[:, None]
    rounded = old.to(tl.bfloat16)
    if DY is None:
        correction = tl.dot(dq, rounded, out_dtype=tl.float32)
        y = (old + correction) + e[:, None] * (a * f)
        tl.store(Y + idx, y, live)
    else:
        dy = tl.load(DY + idx, live, 0.)
        grad = dy.to(tl.float32)
        d = grad + tl.dot(tl.trans(dq), dy, out_dtype=tl.float32)
        tl.store(DH + idx, b[:, None] * d, live)
        df = e[:, None] * grad
        tl.store(DF + idx, a * df, live)
        off = tile * tl.num_programs(0) + r
        db = tl.sum(h * d, 1)
        de = tl.sum(a * f * grad, 1)
        grad_q = tl.dot(dy, tl.trans(rounded), out_dtype=tl.float32)
        if G < 16:
            db = tl.sum(tl.reshape(db, (16 // G, G)), 0)
            de = tl.sum(tl.reshape(de, (16 // G, G)), 0)
            blocks = tl.reshape(tl.where(block, grad_q, 0.), (16 // G, G, 16 // G, G))
            grad_q = tl.sum(tl.sum(blocks, 2), 0)
        k = tl.arange(0, G)
        tl.store(DC + off * width + k, db)
        tl.store(DC + off * width + G + k, de)
        tl.store(DC + off * width + 2 * G + k, 0.)
        tl.store(DC + off * width + 3 * G, tl.sum(f * df))
        tl.store(DQ + off * G * G + k[:, None] * G + k[None, :], grad_q)


class Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, scales, h, inv):
        x = x.contiguous()
        g = (b.numel() - 1) // 3
        n = x.numel() // 1536
        gates = w.new_empty((*x.shape[:-1], b.numel()))
        raw = torch.empty_like(gates) if ctx.needs_input_grad[3] else None
        y = torch.empty_like(x)
        _project[(triton.cdiv(n, 128),)](x, w, b, scales, gates, raw, n, g, 128,
                                         triton.next_power_of_2(b.numel()), num_warps=8, num_stages=3)
        _read[(n,)](x, gates, y, None, None, None, None, None, None, g, 2048 // g, num_warps=8)
        ctx.save_for_backward(x if inv is None else h, w, scales, gates, raw, inv)
        return y, gates

    @staticmethod
    def backward(ctx, dq, dc):
        x, w, scales, gates, raw, inv = ctx.saved_tensors
        g, k = (w.size(0)-1)//3, triton.next_power_of_2(w.size(0))
        n = x.numel() // 1536
        dq = dq.contiguous()
        dx = torch.empty_like(x)
        dz, dl = torch.empty_like(gates), torch.empty_like(gates)
        _read[(n,)](x, gates, None, dq, dc.contiguous(), scales, dz, dl, inv, g, 2048 // g, num_warps=2)
        _grad_x[(triton.cdiv(n, 64), 12)](w, gates, dq, dz, dx, n, g, 64, k, num_warps=4)
        parts = w.new_empty(triton.cdiv(n, 512), *w.shape)
        _grad_w[(12, parts.size(0))](x, inv, dz, parts, n, g, k, 32, 512, num_warps=4, num_stages=3)
        dl = dl.flatten(0, -2)
        ds = None
        if raw is not None:
            cross = (dl * raw.view_as(dl)).sum(0)
            ds = torch.cat((cross[:-1].view(3, g).sum(1), cross[-1:]))
        return dx, parts.sum(0), dl.sum(0), ds, None, None


class Mix(torch.autograd.Function):
    """Keep the direct path in FP32. Cast only the operands of the correction."""

    @staticmethod
    def forward(ctx, h, f, gates, delta):
        h, f, delta = h.contiguous(), f.contiguous(), delta.contiguous()
        n, g = h.numel() // 1536, delta.size(0)
        y = torch.empty_like(h)
        _mix[(n, 1)](h, f, gates, delta, y, None, None, None, None, None, g, 128, 96, num_warps=2 if g > 4 else 4)
        ctx.save_for_backward(h, f, gates, delta)
        return y

    @staticmethod
    def backward(ctx, dy):
        h, f, gates, delta = ctx.saved_tensors
        n, g = h.numel() // 1536, delta.size(0)
        # Three 32-column tiles reduce register pressure for the four-group adjoint.
        nt = 3 if g == 4 else 1
        dh, df = torch.empty_like(h), torch.empty_like(f)
        dc = gates.new_empty(nt, *gates.shape)
        parts = delta.new_empty(nt * n, g, g)
        _mix[(n, nt)](h, f, gates, delta, None, dy.contiguous(), dh, df, dc, parts,
                      g, 128 if nt == 1 else 32, 96 // nt, num_warps=2)
        return dh, df, dc[0] if nt == 1 else dc.sum(0), parts.sum(0)
