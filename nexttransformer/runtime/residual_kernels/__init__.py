"""NeMo research backends for the registered NextTransformer residual controls."""

from types import MethodType

import torch


METHODS = {
    "mhc": "nemo-automodel-mhc-v1",
    "mhc_official_no_ve": "nemo-automodel-mhc-v1",
    "attnres": "nemo-attnres-triton-v1",
    "attnres_no_ve": "nemo-attnres-triton-v1",
}


def attach(model):
    """Keep the seeded parameter objects and replace only their residual execution."""
    method = model.config.method
    if method == "mhc":
        from nexttransformer.runtime import nemo_mhc

        return nemo_mhc.attach(model)
    if method != "attnres":
        raise ValueError(f"Expected native mHC or Block AttnRes, got {method!r}")
    weight = model.transformer.wte.weight
    if not weight.is_cuda or weight.dtype != torch.bfloat16:
        raise ValueError("NeMo Block AttnRes requires CUDA BF16.")
    from .attnres import hidden

    model._residual_hidden = MethodType(hidden, model)
    return model
