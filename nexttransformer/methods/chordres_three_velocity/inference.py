"""Shape-polymorphic compiled control transform for variable-length evaluation."""
import torch

from nexttransformer.methods.chordres_three_velocity import coefficients


@torch.compile(fullgraph=True, dynamic=True)
def _flat_coefficients(rows, bias, scales):
    # Only the number of tokens varies. Specialize the six- and fifteen-output
    # layouts so the compiler keeps the same feature reductions as training.
    torch._dynamo.mark_static(rows, 1)
    torch._dynamo.mark_static(bias, 0)
    torch._dynamo.mark_static(scales, 0)
    return coefficients(rows, bias, scales)


def inference_coefficients(z, bias, scales):
    if torch.is_grad_enabled():
        raise RuntimeError("Inference control transform requires disabled gradients")
    # Controls act independently on each token. One row axis handles varying
    # prompt lengths and numbers of answer choices without padding the model.
    rows = z.reshape(-1, z.shape[-1])
    return _flat_coefficients(rows, bias.detach(), scales.detach()).reshape_as(z)
