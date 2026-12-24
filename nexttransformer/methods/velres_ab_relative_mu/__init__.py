"""VelRes A+B with a per-token RMS ratio on the lookahead velocity only."""
from nexttransformer.methods.velres_ab import ReadoutVelRes, frozen as frozen


class RelativeMuVelRes(ReadoutVelRes):
    relative_mu = True


model = RelativeMuVelRes
