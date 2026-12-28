"""Grouped dual-gate update fused with the next sublayer's pre-norm, in both directions."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flash_residuals.ops.common._primitives import _bf


@triton.jit
def _write_norm(H, U, Logits, B, Y, Gates, QNext, Inv, EPS: tl.constexpr, GROUPS: tl.constexpr):
    row = tl.program_id(0)
    width: tl.constexpr = 1536 // GROUPS
    padded: tl.constexpr = 2048 // GROUPS
    g = tl.arange(0, GROUPS)
    j = tl.arange(0, padded)
    k = row * (2 * GROUPS) + g
    beta = tl.sigmoid(tl.load(Logits + k) + tl.load(B + g).to(tl.float32))
    alpha = 2. * tl.sigmoid(tl.load(Logits + k + GROUPS) + tl.load(B + GROUPS + g).to(tl.float32))
    tl.store(Gates + k, beta)
    tl.store(Gates + k + GROUPS, alpha)
    offset = (row * GROUPS + g[:, None]) * width + j[None, :]
    live = j[None, :] < width
    h = tl.load(H + offset, live, 0.).to(tl.float32)
    u = tl.load(U + offset, live, 0.).to(tl.float32)
    y = _bf(tl.fma(beta[:, None], h, alpha[:, None] * u))
    tl.store(Y + offset, y, live)
    if QNext is not None:
        # Normalize the rounded BF16 skip state, not the pre-rounding sum.
        inv = libdevice.rsqrt(tl.div_rn(tl.sum(y * y), 1536.) + EPS)
        tl.store(Inv + row, inv)
        tl.store(QNext + offset, y * inv, live)


@triton.jit
def _backward(H, U, Gates, Y, Inv, DY, DQNext, DH, DU, DZ, GROUPS: tl.constexpr):
    row = tl.program_id(0)
    width: tl.constexpr = 1536 // GROUPS
    padded: tl.constexpr = 2048 // GROUPS
    g = tl.arange(0, GROUPS)
    j = tl.arange(0, padded)
    k = row * (2 * GROUPS) + g
    offset = (row * GROUPS + g[:, None]) * width + j[None, :]
    live = j[None, :] < width
    beta = tl.load(Gates + k)
    alpha = tl.load(Gates + k + GROUPS)
    if DY is not None:
        dy = tl.load(DY + offset, live, 0.).to(tl.float32)
    else:
        dy = tl.full((GROUPS, padded), 0., tl.float32)
    if DQNext is not None:
        inv = tl.load(Inv + row)
        y = tl.load(Y + offset, live, 0.).to(tl.float32)
        dq = tl.load(DQNext + offset, live, 0.).to(tl.float32)
        dot = tl.sum(dq * y * inv)
        grad = (1536. * dq - (y * inv) * dot) * (inv / 1536.)
        dy = _bf(dy + _bf(grad))
    h = tl.load(H + offset, live, 0.).to(tl.float32)
    u = tl.load(U + offset, live, 0.).to(tl.float32)
    tl.store(DH + offset, dy * beta[:, None], live)
    tl.store(DU + offset, dy * alpha[:, None], live)
    tl.store(DZ + k, tl.sum(dy * h, 1) * beta * (1. - beta))
    tl.store(DZ + k + GROUPS, tl.sum(dy * u, 1) * alpha * (1. - .5 * alpha))


class WriteNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, q, u, weight, bias, next_norm):
        h, q, u = h.contiguous(), q.contiguous(), u.contiguous()
        w = weight.to(h.dtype)
        logits = torch.mm(q.view(-1, 1536), w.t(), out_dtype=torch.float32)
        gates = torch.empty_like(logits)
        y = torch.empty_like(h)
        q_next = torch.empty_like(y) if next_norm else None
        inv = logits.new_empty(logits.size(0)) if next_norm else None
        _write_norm[(logits.size(0),)](h, u, logits, bias, y, gates, q_next, inv,
                                       torch.finfo(torch.float32).eps, weight.size(0) // 2, num_warps=8)
        gates = gates.view(*h.shape[:-1], weight.size(0))
        ctx.save_for_backward(h, q, u, w, gates, y if next_norm else None, inv)
        ctx.mark_non_differentiable(gates)
        ctx.set_materialize_grads(False)
        return y, gates, q_next

    @staticmethod
    def backward(ctx, dy, _, dq_next):
        h, q, u, w, gates, y, inv = ctx.saved_tensors
        dh, du = torch.empty_like(h), torch.empty_like(u)
        dz = torch.empty_like(gates.view(-1, w.size(0)))
        _backward[(dz.size(0),)](h, u, gates, y, inv, None if dy is None else dy.contiguous(),
                                 None if dq_next is None else dq_next.contiguous(), dh, du, dz, w.size(0) // 2, num_warps=8)
        grad = dz.to(q.dtype)
        dq = torch.mm(grad, w).view_as(q)
        dw = torch.mm(grad.t(), q.view(-1, 1536), out_dtype=torch.float32)
        return dh, dq, du, dw, dz.sum(0), None
