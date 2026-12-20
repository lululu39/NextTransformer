"""Independent retention on 16 channel groups with one full-width Delta edit."""
from nexttransformer.methods.chordres_flat_complement_delta import FlatComplementDelta, frozen as frozen
from nexttransformer.methods.chordres_flat_delta_erase import DeltaGateSite


class GroupSite(DeltaGateSite):
    # beta[0], shared delta logit, beta[1:16]. Each row sees the entire token.
    write_controls = 17

    def __init__(self, width, terminal):
        if width % 16:
            raise ValueError("Delta group retention needs 16 equal channel groups")
        super().__init__(width, terminal)


class FlatDeltaGroup16(FlatComplementDelta):
    site_class = GroupSite


model = FlatDeltaGroup16
