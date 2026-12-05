"""The fixed-recursive Dense shell for residual methods with state across depth."""
from dataclasses import replace

from torch import nn

from nexttransformer.models.backbone import norm
from nexttransformer.models.lm import ReferenceLM

frozen = ("resid_lambdas", "x0_lambdas", "backout_lambda")


def _embedding_reset_by_shell():
    """Leave the RNG stream for the native shell's embedding initialization."""


class RecursiveResidual(ReferenceLM):
    def __init__(self, config):
        end = config.pre_layers + config.core_layers
        if config.scale == "debug":
            # The generic two-layer plugin debug shell has one block in each of three stages.
            config = replace(config, layers=end + config.post_layers)
        super().__init__(config)
        if end + config.post_layers != len(self.transformer.h):
            raise ValueError("fixed recursion requires one physical prelude, core and coda")
        core = tuple(range(config.pre_layers, end))
        self.block_order = (*range(config.pre_layers), *(core * config.loops), *range(end, config.n_layer))
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                module.reset_parameters = _embedding_reset_by_shell

    def branch(self, h, idx, virtual, physical, sublayer):
        block = self.transformer.h[physical]
        if sublayer == 1:
            return block.mlp(norm(h))
        table = str(physical)
        ve = self.value_embeds[table](idx).to(h.dtype) if table in self.value_embeds else None
        t = idx.size(1)
        window = self._window(virtual, len(self.block_order))
        self._record("block", physical=physical, virtual=virtual, window=window[0], tokens=idx.numel(),
                     sequence_len=t, ve=ve is not None, mixer="softmax", residual=self.config.method)
        return block.attn(norm(h), ve, (self.cos[:, :t], self.sin[:, :t]), window, None)
