"""Four mHC streams carried through a weight-tied fixed recursion."""
from types import MethodType

from torch import nn

from nexttransformer.methods.recursive_residual import RecursiveResidual, frozen as frozen
from nexttransformer.models.residual import ManifoldHyperConnection


class RecursiveMHC(RecursiveResidual):
    def __init__(self, config):
        super().__init__(config)
        self.residual_maps = nn.ModuleList(
            ManifoldHyperConnection(config.width, config.residual_streams, k,
                                    config.residual_gate_init, config.sinkhorn_iterations)
            for k in range(2 * len(self.transformer.h))
        )

    def enable_nemo(self):
        from nexttransformer.runtime import nemo_mhc
        for site in self.residual_maps:
            site.read = MethodType(nemo_mhc.read, site)
            site.write = nemo_mhc.write

    def _ordinary_hidden(self, idx):
        x = self._embed_reference(idx)
        streams = x.unsqueeze(-2).expand(-1, -1, self.config.residual_streams, -1)
        for virtual, physical in enumerate(self.block_order):
            for sublayer in range(2):
                site = self.residual_maps[2 * physical + sublayer]
                h, residual, weights = site.read(streams)
                out = self.branch(h, idx, virtual, physical, sublayer)
                streams = site.write(residual, out, weights)
                self._record("residual_map", sublayer=2 * virtual + sublayer,
                             streams=self.config.residual_streams, tokens=idx.numel())
        return streams.sum(-2), None


model = RecursiveMHC
