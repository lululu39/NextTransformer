"""Full-channel MemRes-D starts the residual stream at the smeared embedding."""
import torch

from nexttransformer.methods.chordres_flat_complement_delta import delta_write
from nexttransformer.methods.chordres_flat_group16_single_norm import (
    FlatGroup16SingleNorm, frozen as frozen,
)


class MemResD(FlatGroup16SingleNorm):
    def _ordinary_hidden(self, idx):
        # The shared embedding path already normalizes the token before smear.
        h = self._embed_reference(idx)
        m = torch.zeros_like(h)
        write = delta_write
        if h.is_cuda and h.dtype == torch.bfloat16:
            from nexttransformer.methods.chordres_flat_complement_delta.kernels import DeltaWrite
            write = DeltaWrite.apply

        length, depth = idx.size(1), self.config.n_layer
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, depth)
            q, controls = self.residual_maps[2 * i](h, m)
            force = layer.attn(q, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", residual=self.config.method)
            h, m = write(h, m, force, controls, self.feedback, self.raw_step, self.softnorm)
            q, controls = self.residual_maps[2 * i + 1](h, m)
            h, m = write(h, m, layer.mlp(q), controls, self.feedback, self.raw_step, self.softnorm)
        return h, None


model = MemResD
