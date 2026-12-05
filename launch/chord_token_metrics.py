"""Sample cross-token coefficient dispersion once per validation on rank zero."""
import torch


def wrap_validation(evaluate):
    def measured(model, *args, **kwargs):
        if kwargs["rank"] != 0 or model.config.method not in ("chordres_update_soft_force", "chord_fixed_recursive"):
            return evaluate(model, *args, **kwargs)

        dispersions = []
        handles = []

        def sample(site, inputs, output):
            controls = output[1].detach().reshape(-1, 6)
            dispersions.append(controls.std(dim=0, unbiased=False))
            handles[len(dispersions) - 1].remove()

        handles.extend(site.register_forward_hook(sample) for site in model.residual_maps)
        try:
            result = evaluate(model, *args, **kwargs)
        finally:
            for handle in handles:
                handle.remove()
        if len(dispersions) != len(model.residual_maps):
            raise RuntimeError("Expected one conditioning sample from every Chord site")
        # The terminal MLP has a position read and write but no consumed velocity.
        spread = torch.stack(dispersions)
        values = torch.cat((spread[:, :3].mean(0), spread[:-1, 3:].mean(0))).tolist()
        names = ("mu", "alpha_perp", "alpha_parallel", "beta", "gamma_parallel", "gamma_perp")
        result.update({f"token_std_{name}": value for name, value in zip(names, values, strict=True)})
        scales = [site.mix_scales.detach() for site in model.residual_maps]
        summaries = torch.stack((torch.stack([s[0] for s in scales]).mean(),
                                 torch.stack([s[1] for s in scales]).mean(),
                                 torch.stack([s[2] for s in scales[:-1]]).mean()))
        result.update(dict(zip(("mix_scale_read_mean", "mix_scale_position_mean", "mix_scale_velocity_mean"),
                               summaries.tolist(), strict=True)))
        return result

    return measured
