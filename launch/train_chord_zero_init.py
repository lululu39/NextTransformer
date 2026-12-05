"""Chord research launcher using native zero branch outputs and native auxiliary AdamW."""
from launch.chord_token_metrics import wrap_validation


def install(trainer):
    trainer.evaluate_bpb = wrap_validation(trainer.evaluate_bpb)


if __name__ == "__main__":
    from nexttransformer.runtime.site import bootstrap_runtime

    bootstrap_runtime()
    import nexttransformer.train as trainer

    install(trainer)
    trainer.main()
