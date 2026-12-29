"""Rebuild the shared branch input and squared ReLU without replaying either GEMM."""
import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from flash_residuals.ops.common._primitives import _bf
from nexttransformer.runtime.speedups.kernels import _relu2_fwd
from .kernels import _read


class _BranchInput:
    """A single reconstruction serves Q, K, V and the value-gate view."""

    def __init__(self, q, source, inv, gates):
        self.ptr = q.data_ptr()
        self.source = source.detach()
        self.inv = inv
        self.gates = gates.detach()
        self.value = None

    def pack(self, tensor):
        if tensor.dtype == torch.bfloat16 and tensor.data_ptr() == self.ptr:
            return self, tensor.shape, tensor.stride()
        return tensor.detach()

    @staticmethod
    def unpack(saved):
        if isinstance(saved, torch.Tensor):
            return saved
        replay, shape, stride = saved
        if replay.value is None:
            value = torch.empty_like(replay.source)
            _read[(value.numel() // 1536,)](replay.source, replay.gates, value, None, None, None,
                                            replay.inv, num_warps=8)
            replay.value = value
        return replay.value.as_strided(shape, stride)


def replay_input(q, source, inv, gates):
    replay = _BranchInput(q, source, inv, gates)
    return torch.autograd.graph.saved_tensors_hooks(replay.pack, replay.unpack)


@triton.jit
def _relu_square_backward(X, DY, DX, Y, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    h = tl.load(X + i, i < N, 0.).to(tl.float32)
    dy = tl.load(DY + i, i < N, 0.).to(tl.float32)
    r = tl.where(h < 0., 0., h)
    tl.store(Y + i, r * r, i < N)
    tl.store(DX + i, tl.where(r <= 0., 0., dy * _bf(2. * r)), i < N)


class SquaredProjection(torch.autograd.Function):
    """Regenerate ReLU(x)^2 alongside its input derivative for the weight gradient."""

    @staticmethod
    def forward(ctx, x, weight):
        w = weight.to(x.dtype)
        y = torch.empty_like(x)
        n = x.numel()
        _relu2_fwd[(triton.cdiv(n, 8192),)](x, y, n, B=8192, num_warps=8)
        ctx.save_for_backward(x, w)
        return F.linear(y, w)

    @staticmethod
    def backward(ctx, dout):
        x, w = ctx.saved_tensors
        d = dout.reshape(-1, dout.shape[-1])
        dy = d.mm(w)
        dx, y = torch.empty_like(x), torch.empty_like(x)
        n = x.numel()
        _relu_square_backward[(triton.cdiv(n, 8192),)](x, dy, dx, y, n, 8192, num_warps=8)
        dw = d.t().mm(y.view(-1, y.size(-1)))
        return dx, dw
