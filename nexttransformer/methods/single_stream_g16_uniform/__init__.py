"""Single-stream G16 with the original scalar gate's uniform 0.99 initialization."""
from nexttransformer.methods.single_stream_forgetting import ForgetGate
from nexttransformer.methods.single_stream_g16 import GroupGate, SingleStreamG16, frozen as frozen


class UniformGate(GroupGate):
    # Reuse the scalar control's zero weights and log(99) bias on all 16 rows.
    reset_parameters = ForgetGate.reset_parameters


class UniformG16(SingleStreamG16):
    make_gate = UniformGate


model = UniformG16
