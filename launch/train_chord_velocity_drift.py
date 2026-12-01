"""Screen the velocity drift method on the native schedule and measure its position contribution."""
import torch

from launch.chord_token_metrics import wrap_validation


def measure_drift(evaluate):
    def measured(model, *args, **kwargs):
        if kwargs["rank"] != 0:
            return evaluate(model, *args, **kwargs)
        handles = []
        samples = []

        def observe(site, inputs, output):
            # The first validation minibatch, every 32nd token, all hidden coordinates.
            h, v = (x.detach()[:, ::32].float() for x in inputs[:2])
            nxt = output[0].detach()[:, ::32].float()
            rho = site.rho.detach().float().reshape(())
            samples.append(torch.stack((rho, rho.square() * v.square().mean(), (nxt - h).square().mean())))
            handles[len(samples) - 1].remove()

        for site in model.residual_maps:
            handles.append(site.drift_write.register_forward_hook(observe))
        try:
            result = evaluate(model, *args, **kwargs)
        finally:
            for handle in handles:
                handle.remove()
        if len(samples) != len(model.residual_maps):
            raise RuntimeError("Expected one validation measurement per Chord sublayer")
        values = torch.stack(samples)
        ratio = torch.where(values[:, 2] > 0, (values[:, 1] / values[:, 2]).sqrt(), 0.0)
        for i, (rho, fraction) in enumerate(torch.stack((values[:, 0], ratio), dim=1).tolist()):
            result[f"drift_rho_site_{i:02}"] = rho
            result[f"drift_rms_ratio_site_{i:02}"] = fraction
        return result
    return measured


def install(trainer, target_step=2000):
    original_parse, original_schedule = trainer.parse, trainer.set_schedule
    options = None

    def parse(argv=None):
        nonlocal options
        options = original_parse(argv)
        return options

    def schedule(optimizer, step, config):
        if not options.smoke_steps and step + 1 == target_step:
            # Stop through the native segment path after this update, validation and checkpoint.
            options.max_wall_hours = 1e-12
        return original_schedule(optimizer, step, config)

    trainer.parse = parse
    trainer.set_schedule = schedule
    trainer.evaluate_bpb = measure_drift(wrap_validation(trainer.evaluate_bpb))


if __name__ == "__main__":
    from nexttransformer.runtime.site import bootstrap_runtime
    bootstrap_runtime()
    import nexttransformer.train as trainer
    install(trainer)
    trainer.main()
