"""All signed reads and update gates observe position and soft-normalized velocity."""
from nexttransformer.methods.single_stream_g16_dual_step_read import ffn as ffn
from nexttransformer.methods.velres_simple_g16_alpha import ScaledSimpleVelRes, frozen as frozen


class JointGateVelRes(ScaledSimpleVelRes):
    velocity_gates = True


model = JointGateVelRes
