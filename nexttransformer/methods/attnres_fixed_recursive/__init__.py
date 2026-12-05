"""Block AttnRes with shared physical queries and a history indexed by virtual depth."""
import torch
from torch import nn

from nexttransformer.methods.recursive_residual import RecursiveResidual, frozen as frozen
from nexttransformer.models.backbone import norm
from nexttransformer.models.residual import depth_attention


class ReferenceHistory:
    def __init__(self, x):
        self.blocks = []
        self.keys = []

    def read(self, partial, query, boundary):
        key = norm(partial)
        value = depth_attention(query, [*self.blocks, partial], [*self.keys, key])
        if boundary:
            self.blocks.append(partial)
            self.keys.append(key)
        return value


class TritonHistory:
    def __init__(self, x):
        self.blocks = x.new_empty((x.size(0) * x.size(1), 0, x.size(-1)))
        self.ones = x.new_ones(x.size(-1), dtype=torch.float32)

    def read(self, partial, query, boundary):
        from nexttransformer.runtime.residual_kernels.attnres import DepthMix
        prefix = partial.flatten(0, 1)
        value = DepthMix.apply(prefix, self.blocks, self.ones, query.to(partial.dtype))
        if boundary:
            self.blocks = torch.cat((self.blocks, prefix.unsqueeze(1)), dim=1)
        return value.reshape_as(partial)


class RecursiveAttnRes(RecursiveResidual):
    history_type = ReferenceHistory

    def __init__(self, config):
        super().__init__(config)
        count = config.option("history_groups")
        if not 1 <= count <= len(self.block_order):
            raise ValueError("each depth-attention group needs at least one virtual block")
        # Same balanced partition as ordinary AttnRes, applied to the executed sequence.
        size, extra = divmod(len(self.block_order), count)
        self.group_starts = tuple(i * size + min(i, extra) for i in range(count))
        self.depth_queries = nn.Parameter(torch.empty(2 * len(self.transformer.h) + 1, config.width))

    def enable_nemo(self):
        self.history_type = TritonHistory

    def _ordinary_hidden(self, idx):
        partial = self._embed_reference(idx)
        history = self.history_type(partial)
        sources = 1
        for virtual, physical in enumerate(self.block_order):
            for sublayer in range(2):
                boundary = sublayer == 0 and virtual in self.group_starts
                h = history.read(partial, self.depth_queries[2 * physical + sublayer], boundary)
                self._record("depth_read", sublayer=2 * virtual + sublayer, sources=sources, tokens=idx.numel())
                sources += int(boundary)
                out = self.branch(h, idx, virtual, physical, sublayer)
                partial = out if boundary else partial + out
        h = history.read(partial, self.depth_queries[-1], False)
        self._record("depth_read", sublayer=2 * len(self.block_order), sources=sources, tokens=idx.numel())
        return h, None


model = RecursiveAttnRes
