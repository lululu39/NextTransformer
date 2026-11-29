"""Opt-in execution kernels for the existing mHC and Block AttnRes state dictionaries."""
from types import MethodType
import torch


def attach(model):
    """Attach only to the matching residual branch, after ordinary seeded initialization."""
    from nexttransformer.models.residual import ManifoldHyperConnection
    method=model.config.method
    if method not in ('mhc','attnres'):
        raise ValueError(f'Expected the native mHC or Block AttnRes forward, got {method}')
    if model.transformer.wte.weight.device.type!='cuda' or model.transformer.wte.weight.dtype!=torch.bfloat16:
        raise ValueError('The accelerated residual path requires CUDA BF16')
    if method=='mhc':
        from .mhc import read,write
        for site in model.residual_maps:
            if type(site) is not ManifoldHyperConnection or site.streams!=4:
                raise ValueError('The accelerated mHC path requires the native four-stream router')
            site.read=MethodType(read,site)
            site.write=write
    else:
        from .attnres import hidden
        model._residual_hidden=MethodType(hidden,model)
    return model
