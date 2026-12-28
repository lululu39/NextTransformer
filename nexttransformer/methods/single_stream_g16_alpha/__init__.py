"""Single-stream G16 with one token-dependent write gate per sublayer."""
import torch
from torch.nn import functional as F

from nexttransformer.methods.single_stream_forgetting import ForgetGate
from nexttransformer.methods.single_stream_g16_uniform import UniformG16, frozen as frozen


def reference_update(h, q, branch, weight, bias):
    dtype = torch.promote_types(q.dtype, torch.float32)
    gates = F.linear(q.to(dtype), weight.to(dtype), bias.to(dtype)).sigmoid()
    beta, alpha = gates[..., :16], 2 * gates[..., 16:]
    skip = h.unflatten(-1, (16, -1)) * beta.unsqueeze(-1)
    return (skip.flatten(-2) + alpha * branch).to(h.dtype), beta.detach(), alpha.detach()


class WriteGate(ForgetGate):
    """Rows 0 through 15 retain the original beta gates. Row 16 predicts alpha."""
    def __init__(self, width, block):
        if width % 16:
            raise ValueError("Single-stream G16 requires a width divisible by 16")
        super().__init__(width, outputs=17)

    @torch.no_grad()
    def reset_parameters(self):
        super().reset_parameters()
        self.bias[-1].zero_()

    def forward(self, h, q, branch):
        update = reference_update
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import GatedWrite
            update = GatedWrite.apply
        y, beta, alpha = update(h, q, branch, self.weight, self.bias)
        return y, (beta, alpha)


class G16Alpha(UniformG16):
    make_gate = WriteGate


model = G16Alpha
