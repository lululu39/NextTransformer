"""Single-stream Delta control with the full branch output as the write direction."""
import torch

from nexttransformer.methods.memres_single import SingleStream, frozen as frozen


def reference_write(h, force, eta):
    """For U = 0 take proj_U(h) = 0 and retain the gradient of the direct write."""
    x, u = h.to(eta.dtype), force.to(eta.dtype)
    uu = u.square().sum(-1, keepdim=True)
    pred = (u * x).sum(-1, keepdim=True) / torch.where(uu > 0, uu, 1.)
    return (x + eta * (1. - pred) * u).to(h.dtype)


class SingleRaw(SingleStream):
    def _ordinary_hidden(self, idx):
        h = self._embed_reference(idx)
        write = reference_write
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import Write
            write = Write.apply

        length, depth = idx.size(1), self.config.n_layer
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, depth)
            q, eta = self.residual_maps[2 * i](h)
            force = layer.attn(q, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", residual=self.config.method)
            h = write(h, force, eta)
            q, eta = self.residual_maps[2 * i + 1](h)
            h = write(h, layer.mlp(q), eta)
        return h, None


model = SingleRaw
