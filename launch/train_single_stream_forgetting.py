"""Collect per-sublayer gate distributions during the scheduled BPB passes only."""
from functools import partial

import torch
import torch.distributed as dist

from nexttransformer.runtime.files import atomic_json

BINS = 1000
CHANNEL_READ = "single_stream_r16_dual_step_read"
ORTHOGONAL = "single_stream_g16_orthogonal"
VELOCITY_ORTHOGONAL = "velres_simple_g16_alpha_orthogonal"
GROUPED_READ = ("single_stream_g16_dual_step_read", ORTHOGONAL)
DUAL_STEP = ("single_stream_g16_dual_step", *GROUPED_READ)


def summarize(values, world):
    """Reduce per-rank histograms and moments without all-gathering token activations."""
    n = values.size(1) * world
    counts = torch.stack([torch.histc(x, BINS, 0., 1.) for x in values]).long()
    moments = torch.stack((values.sum(1, dtype=torch.float64),
                           torch.linalg.vector_norm(values, dim=1, dtype=torch.float64).square()))
    lo, hi = torch.aminmax(values, dim=1)
    if world > 1:
        dist.all_reduce(counts)
        dist.all_reduce(moments)
        dist.all_reduce(lo, op=dist.ReduceOp.MIN)
        dist.all_reduce(hi, op=dist.ReduceOp.MAX)
        if dist.get_rank() != 0:
            return {}
    if not (counts.sum(1) == n).all():
        raise ValueError("Missing, nonfinite or out-of-range retention gates")
    mean, second = moments / n
    std = (second - mean.square()).clamp_min(0.).sqrt()
    stats = torch.stack((mean, std, lo, hi), dim=1).tolist()
    return {f"{('attn', 'ffn')[i % 2]}_{i // 2 + 1:02d}":
            dict(mean=m, std=s, minimum=a, maximum=b, counts=c)
            for i, ((m, s, a, b), c) in enumerate(zip(stats, counts.tolist(), strict=True))}


def _measure_channels(model, evaluate, pending, *args, **kwargs):
    """The fused up projection streams statistics into 16 reporting slices per site."""
    from launch.alternating_g16_stats import GateHistograms

    sites = model.residual_maps
    if model.config.width % 16 or BINS != 1000:
        raise ValueError("Channel logging expects 16 equal slices and 1,000 histogram bins")
    with_read = model.config.method == CHANNEL_READ
    keys = ("beta", "eta", "mu") if with_read else ("beta", "alpha")
    histograms = [GateHistograms(len(sites), kwargs["device"], BINS, groups=16) for _ in keys]
    hooks = []
    if with_read:
        steps = GateHistograms(len(sites), kwargs["device"], BINS, groups=1, limit=2.)

        def capture(i, module, inputs, outputs):
            steps.observe(i, outputs[1][..., 48:].contiguous())

        hooks = [site.register_forward_hook(partial(capture, i)) for i, site in enumerate(sites)]
    for i, site in enumerate(sites):
        site.statistics = tuple((h.counts[i], h.moments[i], h.low[i], h.high[i]) for h in histograms)
    try:
        result = evaluate(model, *args, **kwargs)
    finally:
        for site in sites:
            site.statistics = None
        for hook in hooks:
            hook.remove()
    if with_read:
        pending["alpha"] = steps.finish(result["input_tokens"], kwargs["world"])
    elements = result["input_tokens"] * (model.config.width // 16)
    for key, h in zip(keys, histograms, strict=True):
        # Each rank fits int32. The global total for a 96-channel slice exceeds it.
        h.counts = h.counts.long()
        if key != "beta":
            h.moments[..., 0].mul_(2)
            h.moments[..., 1].mul_(4)
            h.low.mul_(2)
            h.high.mul_(2)
        pending[key] = h.finish(elements, kwargs["world"])
    return result


def _measure_velocity(model, evaluate, pending, *args, **kwargs):
    """Observe all 46 writes and the independent signed read after the last FFN."""
    from launch.alternating_g16_stats import GateHistograms

    sites = model.residual_maps
    device = kwargs["device"]
    soft_read = model.config.method in ("soft_delta_read_g16", "free_delta_read_g16")
    terminal_only = soft_read or model.config.method == "delta_read_g16"
    reads = GateHistograms(1 if terminal_only else len(sites), device, BINS, groups=16, lower=-2., limit=2.)
    beta = GateHistograms(len(sites) - 1, device, BINS, groups=16)
    strength = GateHistograms(len(sites) - 1, device, BINS, groups=16) if soft_read else None
    writes = 1 if sites[0].global_delta else 16
    eta = GateHistograms(len(sites) - 1, device, BINS, groups=writes)
    alpha = GateHistograms(len(sites) - 1, device, BINS, groups=1, limit=2.) if model.scalar_step else None

    def capture(i, module, inputs, outputs):
        gates = outputs[1]
        if not terminal_only or i == len(sites) - 1:
            reads.observe(0 if terminal_only else i, gates[..., :16].contiguous())
        if i < len(sites) - 1:
            start = 0 if terminal_only else 16
            beta.observe(i, gates[..., start:start + 16].contiguous())
            eta.observe(i, gates[..., start + 16:start + 16 + writes].contiguous())
            if strength is not None:
                strength.observe(i, gates[..., 32:48].contiguous())
            if alpha is not None:
                alpha.observe(i, gates[..., -1:].contiguous())

    hooks = [site.register_forward_hook(partial(capture, i)) for i, site in enumerate(sites)]
    try:
        result = evaluate(model, *args, **kwargs)
    finally:
        for hook in hooks:
            hook.remove()
    if alpha is not None:
        pending["alpha"] = alpha.finish(result["input_tokens"], kwargs["world"])
    if strength is not None:
        pending["lambda"] = strength.finish(result["input_tokens"], kwargs["world"])
    for kind, hist in (("mu", reads), ("beta", beta), ("eta", eta)):
        records = hist.finish(result["input_tokens"], kwargs["world"])
        if kind == "mu" and records:
            records["readout"] = records.pop("attn_01" if terminal_only else f"attn_{len(sites) // 2 + 1:02d}")
        pending[kind] = records
    return result


def install(trainer):
    evaluate = trainer.evaluate_bpb
    pending = {}
    rotations = {}

    def measured(model, *args, **kwargs):
        method = model.config.method
        if method == "simplehc_alpha" and kwargs.get("split", "val") == "val":
            from launch.alternating_g16_stats import GateHistograms
            steps = [step for group in model.residual_maps for step in group.steps]
            hist = GateHistograms(len(steps), kwargs["device"], BINS, groups=1, limit=2.)
            hooks = [step.register_forward_hook(partial(hist.capture, i)) for i, step in enumerate(steps)]
            try:
                result = evaluate(model, *args, **kwargs)
            finally:
                for hook in hooks:
                    hook.remove()
            pending["alpha"] = hist.finish(result["input_tokens"], kwargs["world"])
            return result
        if method in ("velres_simple_g16", "velres_simple_g16_alpha", "velres_simple_g16_alpha_hv",
                      "velres_simple_g16_alpha_sum", "velres_simple_g16_alpha_sum_readout_wv",
                      "velres_simple_g16_alpha_sum_lambda",
                      "velres_simple_g16_alpha_sum_lambda_depth", "velres_simple_g16_alpha_sum_lambda_005",
                      "velres_sum_global_delta", "velres_sum_group_delta", "delta_read_g16", "soft_delta_read_g16",
                      "free_delta_read_g16",
                      VELOCITY_ORTHOGONAL) and kwargs.get("split", "val") == "val":
            result = _measure_velocity(model, evaluate, pending, *args, **kwargs)
            if method == VELOCITY_ORTHOGONAL and kwargs["rank"] == 0:
                rotations.update(model.residual_maps.diagnostics())
            return result
        if method in ("single_stream_lr16", "single_stream_lr64", "single_stream_lr64_kda", CHANNEL_READ) and kwargs.get("split", "val") == "val":
            return _measure_channels(model, evaluate, pending, *args, **kwargs)
        velocity = method == "velres_dual_g16"
        grouped_read = method in GROUPED_READ
        extra_step = method in DUAL_STEP
        has_alpha = velocity or extra_step or method in ("single_stream_g16_alpha", "single_stream_g16_dual", "single_stream_g16_dual_alpha05",
                                           "single_stream_g32", "single_stream_g64")
        grouped = has_alpha or method in ("alternating_g16", "single_stream_g16", "single_stream_g16_uniform")
        scalar = method in ("single_stream_forgetting", "single_stream_forgetting_ste")
        if not (scalar or grouped) or kwargs.get("split", "val") != "val":
            return evaluate(model, *args, **kwargs)
        world, tokens = kwargs["world"], kwargs["tokens"]
        sites = model.residual_maps
        if velocity:
            sites = list(sites)[:-1]  # Terminal readout has no velocity write.
        if grouped:
            from launch.alternating_g16_stats import GateHistograms
            groups = {"alternating_g16": 8, "single_stream_g32": 32, "single_stream_g64": 64}.get(method, 16)
            if method == ORTHOGONAL:
                groups = model.config.option("groups")
            hist = GateHistograms(len(sites), kwargs["device"], BINS, groups=groups,
                                  alternating=method == "alternating_g16")
            if has_alpha:
                write_groups = 1 if method == "single_stream_g16_alpha" else groups
                alpha_limit = 1. if velocity else 2.
                writes = GateHistograms(len(sites), kwargs["device"], BINS, groups=write_groups, limit=alpha_limit,
                                        alternating=False)

                if grouped_read:
                    reads = GateHistograms(len(sites), kwargs["device"], BINS, groups=groups, limit=2.,
                                           alternating=False)
                if extra_step:
                    steps = GateHistograms(len(sites), kwargs["device"], BINS, groups=1, limit=2.)

                def capture(i, module, inputs, outputs):
                    if extra_step:
                        if grouped_read:
                            beta, write, mu, alpha = outputs[1].split((groups, groups, groups, 1), -1)
                            reads.observe(i, mu.contiguous())
                        else:
                            beta, write, alpha = outputs[1]
                        steps.observe(i, alpha.contiguous())
                    else:
                        beta, write = outputs[1][..., 3:].chunk(2, -1) if velocity else outputs[1]
                    hist.observe(i, beta.contiguous())
                    writes.observe(i, write.contiguous())
            else:
                capture = hist.capture
        else:
            values = torch.empty(len(sites), tokens // world, device=kwargs["device"], dtype=torch.float32)
            offsets = [0] * len(sites)

            def capture(i, module, inputs, outputs):
                beta = outputs[1].flatten()
                start = offsets[i]
                offsets[i] += beta.numel()
                values[i, start:offsets[i]].copy_(beta)

        hooks = [site.register_forward_hook(partial(capture, i)) for i, site in enumerate(sites)]
        try:
            result = evaluate(model, *args, **kwargs)
        finally:
            for hook in hooks:
                hook.remove()
        if method == ORTHOGONAL and kwargs["rank"] == 0:
            rotations.update(model.residual_maps.diagnostics())
        if grouped_read:
            pending["mu"] = reads.finish(tokens, world)
        if grouped:
            pending["beta"] = hist.finish(tokens, world)
            if extra_step:
                pending["eta"] = writes.finish(tokens, world)
                pending["alpha"] = steps.finish(tokens, world)
            elif has_alpha:
                pending["alpha"] = writes.finish(tokens, world)
        else:
            if any(count * world != tokens for count in offsets):
                raise ValueError("Expected one gate per sublayer per validation token")
            pending["beta"] = summarize(values, world)
        return result

    class RetentionTracker(trainer.ReferenceTracker):
        def log(self, event):
            if pending and event["event"] == "validation":
                step = event["step"]
                data = {}
                if rotations:
                    atomic_json(self.path.parent / "rotation" / f"step_{step:08d}.json",
                                dict(step=step, sites=rotations))
                    for name, item in rotations.items():
                        for key, value in item.items():
                            data[f"rotation/{name}/{key}"] = value
                    rotations.clear()
                for kind, records in pending.items():
                    two = (kind == "alpha" and self.model_config.method != "velres_dual_g16"
                           or kind == "eta" and self.model_config.method in (*DUAL_STEP, CHANNEL_READ))
                    limit = 2. if two else 1.
                    lower = 0.
                    if kind == "mu":
                        lower = 0. if self.model_config.method in (*GROUPED_READ, CHANNEL_READ) else -2.
                        limit = 2.
                    path = self.path.parent / kind / f"step_{step:08d}.json"
                    atomic_json(path, dict(step=step, tokens=event["input_tokens"], bins=BINS,
                                           interval=[lower, limit], sites=records))
                    if self.run is None:
                        continue
                    import numpy as np
                    import wandb
                    # W&B supports at most 512 bins. Keep 1,000 bins locally.
                    edges = np.linspace(lower, limit, BINS // 2 + 1)
                    for name, record in records.items():
                        bins = np.asarray(record["counts"]).reshape(-1, 2).sum(1)
                        data[f"{kind}/{name}"] = wandb.Histogram(np_histogram=(bins, edges))
                        data[f"{kind}_mean/{name}"] = record["mean"]
                if data and self.run is not None:
                    self.run.log(data, commit=False)
                pending.clear()
            super().log(event)

    trainer.evaluate_bpb = measured
    trainer.ReferenceTracker = RetentionTracker


if __name__ == "__main__":
    from nexttransformer.runtime.site import bootstrap_runtime

    bootstrap_runtime()
    import nexttransformer.train as trainer

    install(trainer)
    trainer.main()
