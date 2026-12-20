"""Keep Delta's global key and give erasing and writing distinct rates."""
import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat import FlatSite
from nexttransformer.methods.chordres_flat_complement_delta import FlatComplementDelta, frozen as frozen
from nexttransformer.methods.chordres_update_soft_force import GATE_EPS, unit_rms
from nexttransformer.models.backbone import norm


class DeltaGateSite(FlatSite):
    # Write controls after mu and the two position steps: beta, erase, write.
    write_controls = 3

    def __init__(self, width, terminal):
        super().__init__(width, terminal=True)
        if not terminal:
            self.write_bias = nn.Parameter(torch.zeros(self.write_controls))
            self.token_weight = nn.Parameter(torch.zeros(3 + self.write_controls, width))
            self.mix_scales = nn.Parameter(torch.full((3,), .01))

    @torch.no_grad()
    def reset_parameters(self):
        super().reset_parameters()
        if hasattr(self, "write_bias"):
            self.write_bias.zero_()

    def forward(self, h, m):
        if not hasattr(self, "write_bias"):
            return super().forward(h, m)
        scales = torch.cat((self.mix_scales[:1], self.mix_scales[1:2].expand(2),
                            self.mix_scales[2:].expand(self.write_controls)))
        weight = self.token_weight * scales[:, None]
        bias = torch.cat((self.mu, self.steps, self.write_bias))
        if h.is_cuda and h.dtype == torch.bfloat16:
            from nexttransformer.methods.chordres_flat.kernels import Read
            if weight.size(0) > 16:
                from nexttransformer.methods.chordres_flat_delta_group16.kernels import GroupRead
                return GroupRead.apply(h, m, weight, bias)
            return Read.apply(h, m, weight, bias)
        x = h.to(weight.dtype)
        z = F.linear(x, weight) * (x.square().mean(-1, keepdim=True) + GATE_EPS).rsqrt() + bias
        controls = torch.cat((z[..., :1], F.softplus(z[..., 1:3]), z[..., 3:4].sigmoid(), z[..., 4:]), -1)
        q = unit_rms(x + z[..., :1] * m.to(z.dtype))
        return norm(q.to(h.dtype)), controls


class FlatDeltaErase(FlatComplementDelta):
    site_class = DeltaGateSite


model = FlatDeltaErase
