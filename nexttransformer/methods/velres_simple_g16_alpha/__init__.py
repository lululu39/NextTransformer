"""Single bounded step on the branch output sent to both streams."""
import torch

from nexttransformer.methods.velres_simple_g16 import SimpleVelRes, frozen as frozen


class ScaledSimpleVelRes(SimpleVelRes):
    scalar_step = True

    def _readout(self, x, backout):
        # The terminal signed read already normalized x. Only the upstream
        # readout speedup can consume BF16 logits before the cap.
        if not (getattr(self, "_fused_head", False) and x.is_cuda and x.dtype == torch.bfloat16):
            return super()._readout(x, backout)
        logits = self.lm_head(x)[..., :self.config.vocab_size]
        self._record("head", tokens=x.shape[0] * x.shape[1])
        if not logits.is_contiguous():
            return 15 * torch.tanh(logits.float() / 15)
        logits.awaiting_cap = True
        return logits


model = ScaledSimpleVelRes
