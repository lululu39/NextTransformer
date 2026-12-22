"""MemRes-D with the existing 0.75 retention initialization."""
from nexttransformer.methods.chordres_flat_single_norm_beta75 import Beta75Site
from nexttransformer.methods.memres_d import MemResD, frozen as frozen


class MemResDBeta75(MemResD):
    site_class = Beta75Site


model = MemResDBeta75
