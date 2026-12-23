"""Accumulate the complementary displacement with no directional erasure."""
from nexttransformer.methods.memres_g16_momentum import GroupMomentum, frozen as frozen, init as init


class GroupAdd(GroupMomentum):
    complement = True


model = GroupAdd
