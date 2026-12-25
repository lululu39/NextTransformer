"""Velocity Residual. Every consumer reads the same two normalized states."""
import torch

from nexttransformer.methods.memres_g16_momentum import GroupMomentum, frozen as frozen


class VelRes(GroupMomentum):
    velocity_readout = True
    softmax_read = True

    def _readout(self, x, backout):
        # The terminal read already includes the final RMSNorm. Keep the native logit cap.
        logits = self.lm_head(x)[..., :self.config.vocab_size].float()
        self._record("head", tokens=x.shape[0] * x.shape[1])
        return 15 * torch.tanh(logits / 15)


model = VelRes
