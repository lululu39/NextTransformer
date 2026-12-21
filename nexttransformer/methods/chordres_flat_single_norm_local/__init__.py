"""Only the 16 beta gates use group-local inputs. The memory edit stays global."""
import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat_group16_single_norm import (
    FlatGroup16SingleNorm, SingleNormSite, frozen as frozen,
)
from nexttransformer.methods.chordres_update_soft_force import GATE_EPS


class LocalSite(SingleNormSite):
    def __init__(self, width, terminal):
        # Start with the shared three-control read. Pack the local beta
        # weights in one row, followed by the global eta row.
        super().__init__(width, terminal=True)
        if not terminal:
            self.write_bias = nn.Parameter(torch.zeros(17))
            self.token_weight = nn.Parameter(torch.zeros(5, width))
            self.mix_scales = nn.Parameter(torch.full((3,), .01))

    def forward(self, h, m):
        if not hasattr(self, "write_bias"):
            return super().forward(h, m)
        scales = torch.cat((self.mix_scales[:1], self.mix_scales[1:2].expand(2), self.mix_scales[2:].expand(2)))
        weight = self.token_weight * scales[:, None]
        bias = torch.cat((self.mu, self.steps, self.write_bias))
        if h.is_cuda and h.dtype == torch.bfloat16:
            from nexttransformer.methods.chordres_flat_single_norm_local.kernels import LocalRead
            return LocalRead.apply(h, m, weight, bias)

        x = h.to(weight.dtype)
        inv = (x.square().mean(-1, keepdim=True) + GATE_EPS).rsqrt()
        z = F.linear(x, weight[:3]) * inv + bias[:3]
        eta = F.linear(x, weight[4:]) * inv + bias[4:5]
        grouped = x.unflatten(-1, (16, -1))
        local_inv = (grouped.square().mean(-1) + GATE_EPS).rsqrt()
        beta = (grouped * weight[3].view(16, -1)).sum(-1) * local_inv
        beta = beta + torch.cat((bias[3:4], bias[5:]))
        # Preserve Group16's control layout and fused full-width write.
        controls = torch.cat((z[..., :1], F.softplus(z[..., 1:3]), beta[..., :1].sigmoid(),
                              eta, beta[..., 1:]), -1)
        return self._branch_input(x + z[..., :1] * m.to(x.dtype), h.dtype), controls


class SingleNormLocal(FlatGroup16SingleNorm):
    site_class = LocalSite


model = SingleNormLocal
