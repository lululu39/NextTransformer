"""Token-tiled linear CE for scalar objectives. All state stays on the GPU."""
import torch
from torch.nn import functional as F


class TiledLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, target, mean):
        # As in native CE the logits and normalization are FP32, with the
        # logits gradient rounded to the linear output dtype before both GEMMs.
        hidden = x.reshape(-1, x.size(-1)).contiguous()
        labels = target.reshape(-1)
        denominator = (labels != -1).sum() if mean else 1
        gradient_denominator = denominator.clamp_min(1) if mean else 1
        loss = hidden.new_zeros((), dtype=torch.float32)
        dx = torch.empty_like(hidden)
        dw = torch.zeros_like(weight, dtype=torch.float32)
        for start in range(0, labels.numel(), 1024):
            rows = slice(start, start + 1024)
            chunk, y = hidden[rows], labels[rows]
            logits = F.linear(chunk, weight).float()
            loss += F.cross_entropy(logits, y, ignore_index=-1, reduction="sum")
            grad = logits.softmax(-1)
            index = y.clamp_min(0).unsqueeze(1)
            grad.scatter_add_(1, index, -torch.ones_like(index, dtype=grad.dtype))
            grad = (grad * (y != -1).unsqueeze(1) / gradient_denominator).to(hidden.dtype)
            dx[rows] = grad @ weight
            dw.add_(torch.mm(grad.T, chunk, out_dtype=torch.float32))
        ctx.save_for_backward(dx.view_as(x), dw.to(weight.dtype))
        return loss / denominator

    @staticmethod
    def backward(ctx, grad_output):
        dx, dw = ctx.saved_tensors
        return dx * grad_output, dw * grad_output, None, None


def linear_ce(head, x, targets, reduction):
    if x.is_cuda and x.dtype == torch.bfloat16 and torch.is_grad_enabled() and reduction in ("sum", "mean"):
        return TiledLinearCE.apply(x, head.weight.to(x.dtype), targets, reduction == "mean")
    # Per-token BPB can also be evaluated without materializing the full vocabulary axis.
    if x.is_cuda and not torch.is_grad_enabled():
        chunks = [F.cross_entropy(head(h).float(), y, ignore_index=-1, reduction="none")
                  for h, y in zip(x.reshape(-1, x.size(-1)).split(1024), targets.reshape(-1).split(1024))]
        loss = torch.cat(chunks)
        if reduction == "none":
            return loss
        if reduction == "sum":
            return loss.sum()
        if reduction == "mean":
            return loss.sum() / (targets != -1).sum()
        raise ValueError(f"unknown reduction {reduction}")
    return F.cross_entropy(head(x).float().reshape(-1, head.out_features), targets.reshape(-1),
                           ignore_index=-1, reduction=reduction)
