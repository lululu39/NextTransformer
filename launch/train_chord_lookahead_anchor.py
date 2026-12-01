"""Train and measure Chord with a lookahead-anchored position update."""
import torch

from launch.chord_screen import install_screen


def measure_anchor(evaluate):
    def measured(model, *args, **kwargs):
        if kwargs["rank"] != 0:
            return evaluate(model, *args, **kwargs)

        samples = []

        def observe(module, inputs, output):
            # Sample every 32nd token of the first rank-zero evaluation minibatch.
            h = inputs[0].detach()[:, ::32].float()
            p = inputs[-1].detach()[:, ::32].float()
            nxt = output[0].detach()[:, ::32].float()
            from_h = (nxt - h).square().mean(-1)
            from_p = (nxt - p).square().mean(-1)
            samples.append(torch.stack((
                (p - h).square().mean().sqrt(), from_p.mean().sqrt(),
                from_h.mean().sqrt(), (from_p < from_h).float().mean(),
            )))
            if len(samples) == len(model.residual_maps):
                handle.remove()

        handle = model.position_write.register_forward_hook(observe)
        try:
            result = evaluate(model, *args, **kwargs)
        finally:
            handle.remove()
        if len(samples) != len(model.residual_maps):
            raise RuntimeError("Missing sublayer measurements for the lookahead anchor")
        for i, values in enumerate(torch.stack(samples).tolist()):
            for key, value in zip(("anchor_offset_rms", "anchor_correction_rms", "position_step_rms", "closer_to_anchor"), values, strict=True):
                result[f"{key}_site_{i:02}"] = value
        return result
    return measured


def install(trainer, target_step=2000):
    install_screen(trainer, target_step, measure_anchor)


if __name__ == "__main__":
    from nexttransformer.runtime.site import bootstrap_runtime
    bootstrap_runtime()
    import nexttransformer.train as trainer
    install(trainer)
    trainer.main()
