"""Input memory with retention-coupled soft projection and native zero-output initialization."""

from nexttransformer.methods.delta_read_g16 import DeltaRead, DeltaReadSite, ffn as ffn, frozen as frozen


class SoftDeltaReadSite(DeltaReadSite):
    soft_projection = True


class SoftDeltaRead(DeltaRead):
    site_type = SoftDeltaReadSite


model = SoftDeltaRead
