"""Report elementwise folding fractions on logged updates and BPB passes."""
import torch
import torch.distributed as dist

from nexttransformer.runtime.files import atomic_json


class FoldCounts:
    def __init__(self, model):
        self.names, self.sites = [], []
        self.width = model.config.width
        for i, layer in enumerate(model.transformer.h, 1):
            for kind, site in (("attn", layer.attn_add), ("ffn", layer.ffn_add)):
                self.sites.append(site)
                self.names.append(f"{kind}_{i:02d}")
        # Spread block atomics over independent counters, then reduce once per event.
        self.bins = torch.zeros((len(self.sites), 256), dtype=torch.int64, device=model.resid_lambdas.device)
        for site, bins in zip(self.sites, self.bins.unbind(), strict=True):
            site.counts, site.elements = bins, 0

    def finish(self, tokens):
        for site in self.sites:
            site.counts = None
        counts = self.bins.sum(1)
        world = dist.get_world_size() if dist.is_initialized() else 1
        n = tokens * self.width
        if any(site.elements * world != n for site in self.sites):
            raise ValueError("Expected every hidden element exactly once per sublayer")
        if world > 1:
            dist.all_reduce(counts)
            if dist.get_rank() != 0:
                return {}
        return dict(zip(self.names, (counts.double() / n).tolist(), strict=True))


def install(trainer):
    build, schedule, evaluate = trainer.build_optimizer, trainer.set_schedule, trainer.evaluate_bpb
    pending = {}
    interval = model = active = None

    def build_optimizer(net, train):
        nonlocal model
        opt = build(net, train)
        if net.config.method == "foldres":
            model = net

            def finish(*_):
                nonlocal active
                if active is not None:
                    pending["train"] = active.finish(train.global_batch_tokens)
                    active = None

            opt.register_step_post_hook(finish)
        return opt

    def set_schedule(opt, step, cfg):
        nonlocal active
        if model is not None and (step == 0 or (step + 1) % interval == 0):
            active = FoldCounts(model)
        return schedule(opt, step, cfg)

    def measured(model, *args, **kwargs):
        if model.config.method != "foldres" or kwargs.get("split", "val") != "val":
            return evaluate(model, *args, **kwargs)
        counts = FoldCounts(model)
        result = evaluate(model, *args, **kwargs)
        pending["validation"] = counts.finish(result["input_tokens"])
        return result

    class FoldTracker(trainer.ReferenceTracker):
        def __init__(self, args, *rest):
            nonlocal interval
            interval = args.log_every
            super().__init__(args, *rest)

        def log(self, event):
            kind = event["event"]
            ratios = pending.pop(kind, None)
            if ratios:
                step = event["step"]
                path = self.path.parent / "folding_ratio" / kind / f"step_{step:08d}.json"
                atomic_json(path, dict(step=step, sites=ratios))
                if self.run is not None:
                    prefix = "folding_ratio" if kind == "train" else "val_folding_ratio"
                    self.run.log({f"{prefix}/{k}": v for k, v in ratios.items()}, commit=False)
            super().log(event)

    trainer.build_optimizer = build_optimizer
    trainer.set_schedule = set_schedule
    trainer.evaluate_bpb = measured
    trainer.ReferenceTracker = FoldTracker


if __name__ == "__main__":
    from nexttransformer.runtime.site import bootstrap_runtime

    bootstrap_runtime()
    import nexttransformer.train as trainer

    install(trainer)
    trainer.main()
