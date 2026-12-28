"""Single bounded step on the branch output sent to both streams."""
from nexttransformer.methods.velres_simple_g16 import SimpleVelRes, frozen as frozen


class ScaledSimpleVelRes(SimpleVelRes):
    scalar_step = True


model = ScaledSimpleVelRes
