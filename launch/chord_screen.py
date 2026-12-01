"""Run a bounded prefix without changing the native schedule or evaluation cadence."""
from launch.chord_token_metrics import wrap_validation


def install_screen(trainer, target_step, measure):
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
    trainer.evaluate_bpb = measure(wrap_validation(trainer.evaluate_bpb))
