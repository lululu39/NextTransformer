"""Single-stream residual with 32 aligned gate pairs over 48 channels each."""
from nexttransformer.methods.single_stream_g64 import DualG64, frozen as frozen


class DualG32(DualG64):
    group_count = 32


model = DualG32
