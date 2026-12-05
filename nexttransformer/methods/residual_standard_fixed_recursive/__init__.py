"""Pure additive attention and FFN residuals on the fixed-recursive Dense shell."""
from nexttransformer.methods.recursive_residual import RecursiveResidual, frozen as frozen


class RecursiveStandardResidual(RecursiveResidual):
    def _ordinary_hidden(self, idx):
        h = self._embed_reference(idx)
        for virtual, physical in enumerate(self.block_order):
            h = h + self.branch(h, idx, virtual, physical, 0)
            h = h + self.branch(h, idx, virtual, physical, 1)
        return h, None


model = RecursiveStandardResidual
