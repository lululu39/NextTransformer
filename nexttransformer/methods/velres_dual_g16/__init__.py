"""Signed VelRes with independent, aligned G16 retention and writing."""
from typing import NamedTuple

import torch

from nexttransformer.methods.memres_g16_momentum import MomentumSite, reference_read, reference_write
from nexttransformer.methods.velres_signed import SignedVelRes, frozen as frozen


class Prepared(NamedTuple):
    velocity: torch.Tensor
    query: torch.Tensor
    controls: torch.Tensor


class DualSite(MomentumSite):
    """Rows: signed read, two gains, 16 retention logits, 16 write logits."""

    write_groups = 16

    def forward(self, h, memory, *, for_write=False):
        if isinstance(memory, Prepared):
            return memory.query, memory.controls, h, memory.velocity
        if self.readout:
            return super().forward(h, memory, for_write=for_write)
        if h.is_cuda and h.dtype == torch.bfloat16 and h.size(-1) == 1536:
            from .kernels import Boundary
            h, memory, q, controls = Boundary.apply(h, memory, None, None, *self._read_params())
        else:
            scales = self.mix_scales
            scale = torch.cat((scales[:1], scales[1:2].expand(2), scales[2:].repeat_interleave(16)))
            bias = torch.cat((self.mu, self.steps, self.write_bias))
            weight = self.token_weight * scale[:, None]
            q, controls = reference_read(h, memory, weight, bias, velocity_tau=self.velocity_tau,
                                         bounded_steps=True, signed_read=True)
        return (q, controls, h, memory) if for_write else (q, controls)

    def _read_params(self):
        return self.token_weight, self.mix_scales, self.mu, self.steps, self.write_bias

    def write(self, h, memory, force, controls, next_site=None):
        if self.readout:
            return super().write(h, memory, force, controls)
        if h.is_cuda and h.dtype == torch.bfloat16 and h.size(-1) == 1536:
            from .kernels import Boundary
            fuse = next_site is not None and not next_site.readout
            params = next_site._read_params() if fuse else (None,) * 5
            y, v, q, c = Boundary.apply(h, memory, force, controls, *params)
            return y, Prepared(v, q, c) if fuse else v
        return reference_write(h, memory, force, controls, self.eta_first)


class DualVelRes(SignedVelRes):
    site_type = DualSite


model = DualVelRes
