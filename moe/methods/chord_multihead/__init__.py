"""Four disjoint Chord heads on the native MoE trunk."""
from moe.methods.chord import ChordBlock, ChordLM, init as init


class FourHeadBlock(ChordBlock):
    groups = 4


class FourHeadLM(ChordLM):
    groups = 4


block = FourHeadBlock
model = FourHeadLM
