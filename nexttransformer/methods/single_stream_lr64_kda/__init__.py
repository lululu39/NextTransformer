"""R64 control with the public Kimi Linear normal initialization for both projections."""
from torch import nn

from nexttransformer.methods.single_stream_lr64 import ChannelResidual as model, frozen as frozen


def init(model):
    # Called after the shared backbone and both gate biases have been initialized.
    for gate in model.residual_maps:
        nn.init.normal_(gate.down, std=0.02)
        nn.init.normal_(gate.up, std=0.02)
