"""G16 Soft Delta Read with independent retention and projection strengths."""

from nexttransformer.methods.soft_delta_read_g16 import (
    SoftDeltaRead, SoftDeltaReadSite, ffn as ffn, frozen as frozen,
)


class FreeDeltaReadSite(SoftDeltaReadSite):
    coupled = False


class FreeDeltaRead(SoftDeltaRead):
    site_type = FreeDeltaReadSite


model = FreeDeltaRead
