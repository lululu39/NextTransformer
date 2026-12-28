"""Rank-16 full-channel control with the original G16 FFN and gate biases."""
from nexttransformer.methods.single_stream_lr64 import (
    ChannelGate, ChannelResidual, frozen as frozen, init as init,
)


class Rank16Gate(ChannelGate):
    rank = 16


class Rank16Residual(ChannelResidual):
    make_gate = Rank16Gate


model = Rank16Residual
