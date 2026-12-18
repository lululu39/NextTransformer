"""Use the normalized lookahead as the write origin, retaining only the latest displacement."""
from nexttransformer.methods.chordres_step_memory import StepMemoryChord, frozen as frozen


class AnchorStepChord(StepMemoryChord):
    anchor = True


model = AnchorStepChord
