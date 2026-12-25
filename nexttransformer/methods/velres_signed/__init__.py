"""VelRes with a signed, bounded velocity coefficient for every normalized read."""
from nexttransformer.methods.velres_bounded import BoundedVelRes, frozen as frozen


class SignedVelRes(BoundedVelRes):
    softmax_read = False
    signed_read = True


model = SignedVelRes
