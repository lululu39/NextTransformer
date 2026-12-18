"""Keep B's unsplit coefficients and advance position along the new velocity."""
from nexttransformer.methods.chordres_step_memory import StepMemoryChord, frozen as frozen
from nexttransformer.methods.chordres_unsplit import UnsplitSite


class VelocityFirstSite(UnsplitSite):
    def __init__(self, width, terminal):
        # The last position also depends on beta and gamma in this ordering.
        super().__init__(width, terminal=False)


class VelocityFirstChord(StepMemoryChord):
    site_class = VelocityFirstSite
    velocity_first = True


model = VelocityFirstChord
