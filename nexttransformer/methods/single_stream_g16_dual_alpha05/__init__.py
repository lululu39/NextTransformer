"""Dual G16 with an initial write coefficient of 0.05 instead of 1."""
import math

import torch

from nexttransformer.methods.single_stream_g16_dual import DualG16, DualGate, frozen as frozen


class SmallWriteGate(DualGate):
    @torch.no_grad()
    def reset_parameters(self):
        super().reset_parameters()
        # The existing write gate is 2 * sigmoid(logit).
        self.bias[16:].fill_(math.log(.05 / 1.95))


class SmallWriteG16(DualG16):
    make_gate = SmallWriteGate


model = SmallWriteG16
