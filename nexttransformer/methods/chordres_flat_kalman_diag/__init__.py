"""Use the same token-level noise model with one variance per channel."""
from nexttransformer.methods.chordres_flat_kalman_iso import FlatKalman, frozen as frozen


class FlatKalmanDiagonal(FlatKalman):
    diagonal = True


model = FlatKalmanDiagonal
