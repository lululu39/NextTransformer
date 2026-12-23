"""Apply the original full-channel G16 retention directly to the single stream."""
from nexttransformer.methods.memres_single import SingleStream, frozen as frozen


class SingleStreamG16(SingleStream):
    forget = True


model = SingleStreamG16
