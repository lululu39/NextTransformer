"""Native Block AttnRes without its attention value tables and their gates."""
from dataclasses import replace

import torch
from torch import nn

from nexttransformer.models.lm import ReferenceLM, build_model


class BlockAttnResWithoutVE(ReferenceLM):
    def __init__(self, config):
        # The library's tiny plugin preset has fewer layers than the formal group count.
        groups = min(config.attnres_groups, config.layers) if config.scale == "debug" else config.attnres_groups
        super().__init__(replace(config, method="attnres", options=(), attnres_groups=groups))
        self.value_embeds = nn.ModuleDict()
        for block in self.transformer.h:
            block.attn.ve_gate = None

    @torch.no_grad()
    def init_weights(self):
        super().init_weights()
        # Match the VE-on seed despite the omitted initial random draws.
        donor = build_model(self.config, self.transformer.wte.weight.device, seed=torch.initial_seed())
        self.load_state_dict({k:v for k,v in donor.state_dict().items()
                              if not k.startswith("value_embeds.") and ".ve_gate." not in k}, strict=True)


model = BlockAttnResWithoutVE


def check(config):
    if config.option("attention_value_embeddings"):
        raise ValueError("This ablation requires attention_value_embeddings=false")
