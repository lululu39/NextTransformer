"""Remove a token-dependent fraction of the velocity parallel to the new position."""
from nexttransformer.methods.memres_g16_momentum import GroupMomentum, frozen as frozen


class ProjectedVelRes(GroupMomentum):
    project_velocity = True


model = ProjectedVelRes
