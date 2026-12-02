"""Track the three trajectory directions without changing training or evaluations."""

from functools import wraps

import torch
from torch.nn import functional as F


def install(trainer):
    evaluate = trainer.evaluate_bpb

    @wraps(evaluate)
    def measured(model, *args, **kwargs):
        if kwargs["rank"] != 0:
            return evaluate(model, *args, **kwargs)
        samples, handles = [], []

        def observe(site, inputs, output):
            h = inputs[0].detach()[:, ::32].float()
            v = inputs[1].detach()[:, ::32].float()
            c = output[1].detach()[:, ::32].float()
            weights = (
                (h * v.unsqueeze(-2)).sum(-1) * h.size(-1) ** -0.5
                + site.read_bias.detach()
            ).softmax(-1)
            pair_cos = torch.stack(
                [
                    F.cosine_similarity(h[..., i, :], h[..., j, :], dim=-1).mean()
                    for i, j in ((0, 1), (0, 2), (1, 2))
                ]
            )
            samples.append(
                torch.cat((pair_cos, weights.mean((0, 1)), c[..., 2:5].mean((0, 1))))
            )
            handles[len(samples) - 1].remove()

        handles.extend(
            site.register_forward_hook(observe) for site in model.residual_maps
        )
        try:
            result = evaluate(model, *args, **kwargs)
        finally:
            for handle in handles:
                handle.remove()
        values = torch.stack(samples).mean(0).tolist()
        names = (
            "position_cos_01",
            "position_cos_02",
            "position_cos_12",
            "position_read_0",
            "position_read_1",
            "position_read_2",
            "position_write_0",
            "position_write_1",
            "position_write_2",
        )
        result.update(zip(names, values, strict=True))
        return result

    trainer.evaluate_bpb = measured
