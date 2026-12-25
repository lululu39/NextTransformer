"""VelRes B with a per-token RMS ratio on the lookahead velocity only."""
from nexttransformer.methods.velres_b import VelResB, frozen as frozen


class RelativeMuVelResB(VelResB):
    relative_mu = True


model = RelativeMuVelResB
