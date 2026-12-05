"""Chord on Marin's Grug MoE with FSDP-owned, per-sublayer connections."""
import math

import torch
from torch import nn

from moe.model import Masks, MoELM, initialize_parameters, segments
from moe.methods.chord.loss import linear_ce
from nexttransformer.methods.chordres_channel_groups4_beta_ladder import INITIAL_RETENTIONS
from nexttransformer.methods.chordres_update_soft_force import token_reference_read, unit_rms, write


class Connection(nn.Module):
    def __init__(self, width, groups, terminal, init_std):
        super().__init__()
        self.groups, self.count = groups, 3 if terminal else 6
        self.init_std = init_std
        if init_std is None:
            # Previously saved configs use a flat Adam parameter initialized to zero.
            shape = (self.count * width,)
        elif groups == 1:
            shape = (self.count, width)
        else:
            # MuonH updates each head as its own matrix, like its batched expert matrices.
            shape = (groups, self.count, width // groups)
        self.weight = nn.Parameter(torch.empty(shape))
        self.bias = nn.Parameter(torch.empty(groups * self.count))
        self.scales = nn.Parameter(torch.empty(groups * (2 if terminal else 3)))

    @torch.no_grad()
    def reset_parameters(self):
        if self.init_std is None:
            self.weight.zero_()
        else:
            nn.init.normal_(self.weight, std=self.init_std)
        b = self.bias.view(self.groups, self.count)
        b.zero_()
        b[:, 1:3].fill_(math.log(math.expm1(.05)))
        if self.count == 6:
            b[:, 4:].fill_(.5)
            if self.groups == 4:
                b[:, 3].copy_(b.new_tensor([math.log(p / (1-p)) for p in INITIAL_RETENTIONS]))
        self.scales.fill_(.01)

    def forward(self, h, v):
        dtype = torch.promote_types(h.dtype, torch.float32)
        weight = self.weight.to(dtype).view(self.groups, self.count, -1)
        bias = self.bias.to(dtype).view(self.groups, self.count)
        scales = self.scales.to(dtype).view(self.groups, -1)
        if h.is_cuda and h.dtype == torch.bfloat16:
            from nexttransformer.methods.chordres_channel_groups4_beta_ladder.kernels import GroupedRead
            return GroupedRead.apply(h, v, weight, bias, scales)
        reads, controls = [], []
        for i in range(self.groups):
            b = bias[i]
            q, c = token_reference_read(h[..., i, :], v[..., i, :], weight[i], b[:1], b[1:3],
                                        b[3:4] if self.count == 6 else None,
                                        b[4:] if self.count == 6 else None, scales[i])
            reads.append(q)
            controls.append(c)
        return torch.stack(reads, -2), torch.stack(controls, -2)


class ChordBlock(nn.Module):
    groups = 1

    def __init__(self, block, config, layer):
        super().__init__()
        self.block = block
        self.attn_site = Connection(config.width, self.groups, False, config.option("init_std"))
        self.ffn_site = Connection(config.width, self.groups, layer == config.layers - 1, config.option("init_std"))

    def forward(self, state, cos_sin, masks):
        block = self.block
        h, v = state
        q, controls = self.attn_site(h, v)
        a = block.attn_gated(block.attn_norm(q.flatten(-2)))
        h, v = write(h, v, block.attn(a, cos_sin, masks), controls)
        q, controls = self.ffn_site(h, v)
        m = block.mlp_gated(block.mlp_norm(q.flatten(-2)))
        return write(h, v, block.ffn(m), controls)


class ChordLM(MoELM):
    groups = 1

    @torch.no_grad()
    def initialize(self):
        # Draw every backbone weight in the same order as the additive baseline.
        # Only then draw the extra Chord matrices, so they cannot shift the seed
        # of a later attention, router, expert, norm or output head.
        self.reset_buffers()
        for module in self.children():
            if module is self.blocks:
                for wrapper in module:
                    initialize_parameters(wrapper.block, self.config)
            else:
                initialize_parameters(module, self.config)
        self._init_hook(self)
        return self

    def next_token_logits(self, idx):
        """Return the native final-position scores without a full-sequence FP32 copy."""
        return self(idx, last_token_only=True)

    def forward(self, idx, targets=None, reduction="mean", *, last_token_only=False):
        if last_token_only and targets is not None:
            raise ValueError("last-token projection requires inference without targets")
        length = idx.size(1)
        if length > self.cos.size(1):
            raise ValueError("input exceeds rotary table")
        masks = Masks(segments(idx, self.config.document_token), self.config)
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        x = self.embed_gated(self.embed_norm(self.embed(idx)))
        h = unit_rms(x.unflatten(-1, (self.groups, x.size(-1) // self.groups))).to(x.dtype)
        v = torch.zeros_like(h)
        for block in self.blocks:
            h, v = block((h, v), cos_sin, masks)
        hidden = self.final_gated(self.final_norm(h.flatten(-2)))
        if targets is None:
            logits = self.head(hidden)
            # Preserve the native GEMM shapes and BF16 rounding, including ties.
            return logits[:, -1].float() if last_token_only else logits.float()
        self.last_aux = None  # the native quantile-balancing router has no auxiliary loss
        return linear_ce(self.head, hidden, targets, reduction)


def init(lm):
    for block in lm.blocks:
        block.attn_site.reset_parameters()
        block.ffn_site.reset_parameters()


model = ChordLM
block = ChordBlock
