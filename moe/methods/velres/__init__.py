"""Signed VelRes for the native Grug MoE, with one learned RMSNorm per read."""
import torch
from torch import nn

from moe.methods.chord import ChordLM
from moe.methods.chord.loss import linear_ce
from moe.model import Masks, segments
from nexttransformer.methods.memres_g16_momentum import FOUR_BAND, MomentumSite


class VelResBlock(nn.Module):
    def __init__(self, block, config, layer):
        super().__init__()
        self.block = block
        terminal = layer == config.layers - 1
        # The native block owns the RMSNorm and low-rank gate after the read.
        opts = dict(signed_read=True, velocity_tau=.05, bounded_steps=True, defer_norm=True)
        self.attn_site = MomentumSite(config.width, FOUR_BAND, **opts)
        self.ffn_site = MomentumSite(config.width, () if terminal else FOUR_BAND, readout=terminal, **opts)

    def attention(self, x, cos_sin, masks):
        b = self.block
        return b.attn(b.attn_gated(b.attn_norm(x)), cos_sin, masks)

    def feed_forward(self, x):
        b = self.block
        return b.ffn(b.mlp_gated(b.mlp_norm(x)))

    def forward(self, state, cos_sin, masks):
        h, v = self.attn_site.step(*state, self.attention, cos_sin, masks)
        return self.ffn_site.step(h, v, self.feed_forward)


class VelResLM(ChordLM):
    """Reuse the MoE backbone's initialization order, tiled loss and last-token path."""
    def forward(self, idx, targets=None, reduction="mean", *, last_token_only=False):
        if last_token_only and targets is not None:
            raise ValueError("last-token projection requires inference without targets")
        length = idx.size(1)
        if length > self.cos.size(1):
            raise ValueError("input exceeds rotary table")
        masks = Masks(segments(idx, self.config.document_token), self.config)
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        h = self.embed_gated(self.embed_norm(self.embed(idx)))
        v = torch.zeros_like(h)
        for layer in self.blocks:
            h, v = layer((h, v), cos_sin, masks)
        # The last site already combined the updated h and incoming v.
        hidden = self.final_gated(self.final_norm(h))
        if targets is None:
            logits = self.head(hidden)
            return logits[:, -1].float() if last_token_only else logits.float()
        self.last_aux = None
        return linear_ce(self.head, hidden, targets, reduction)


@torch.no_grad()
def init(lm):
    # As for MoE Chord and mHC, MuonH preserves each matrix's initial Frobenius norm.
    for layer in lm.blocks:
        for site in (layer.attn_site, layer.ffn_site):
            site.reset_parameters()
            nn.init.normal_(site.token_weight, std=lm.config.option("init_std"))


block = VelResBlock
model = VelResLM
