"""Sample the four native Chord controllers on the first validation minibatch."""

from functools import wraps
import torch


def install(trainer):
    evaluate = trainer.evaluate_bpb

    @wraps(evaluate)
    def measured(model, *args, **kwargs):
        if kwargs["rank"] != 0:
            return evaluate(model, *args, **kwargs)
        samples, handles = [], []

        def observe(site, inputs, output):
            c = output[1].detach()[:, ::32].float().reshape(-1, 4, 6)
            samples.append(c.std(0, unbiased=False))
            handles[len(samples) - 1].remove()

        handles.extend(
            site.register_forward_hook(observe) for site in model.residual_maps
        )
        try:
            result = evaluate(model, *args, **kwargs)
        finally:
            for handle in handles:
                handle.remove()
        s = torch.stack(samples)
        pooled = torch.cat((s[:, :, :3].mean(0), s[:-1, :, 3:].mean(0)), dim=-1)
        for group, row in enumerate(pooled.tolist()):
            for name, value in zip(
                (
                    "mu",
                    "alpha_perp",
                    "alpha_parallel",
                    "beta",
                    "gamma_parallel",
                    "gamma_perp",
                ),
                row,
                strict=True,
            ):
                result[f"group_{group}_token_std_{name}"] = value
        return result

    trainer.evaluate_bpb = measured
