"""One learned query per read shared by the normalized position and soft velocity."""
from nexttransformer.methods.velres_bounded import BoundedVelRes, frozen as frozen
from nexttransformer.methods.velres_h90 import init as init


class QueryVelRes(BoundedVelRes):
    query_read = True


model = QueryVelRes
