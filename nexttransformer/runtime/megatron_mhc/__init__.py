"""Megatron Core stream kernels sharing the Next-compatible NeMo routing path."""
from types import MethodType

import torch

from nexttransformer.runtime import nemo_mhc
from nexttransformer.runtime.residual_kernels.sinkhorn import LogSinkhorn
from . import operators


class Aggregate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, streams, pre):
        ctx.save_for_backward(streams, pre)
        return operators._triton_h_aggregate_fwd(streams, pre)

    @staticmethod
    def backward(ctx, grad):
        streams, pre = ctx.saved_tensors
        return operators._torch_h_aggregate_bwd(grad, streams, pre)


class Expand(torch.autograd.Function):
    @staticmethod
    def forward(ctx, matrix, streams, post, output):
        ctx.save_for_backward(matrix, streams, post, output)
        return operators._triton_h_post_bda_fwd(matrix, streams, post, output, None)

    @staticmethod
    def backward(ctx, grad):
        return operators._triton_h_post_bda_bwd(grad, *ctx.saved_tensors, None)[:4]


def read(site, streams):
    pre, post, logits = nemo_mhc.project(streams, site.projection, site.bias, site.gates)
    matrix = LogSinkhorn.apply(logits, site.iterations).transpose(-1, -2).to(streams.dtype)
    return Aggregate.apply(streams, pre.to(streams.dtype)), (matrix, streams), post.to(streams.dtype)


def write(residual, output, post):
    matrix, streams = residual
    return Expand.apply(matrix, streams, post, output)


def attach(model):
    nemo_mhc.attach(model)
    for site in model.residual_maps:
        site.read = MethodType(read, site)
        site.write = write
    return model
