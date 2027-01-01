"""G1 EMA diagnostics. Inspect the actual pre-write states and rounded branch inputs."""

from functools import partial

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from nexttransformer.runtime.files import atomic_json


def _name(i):
    return f"{('attn', 'ffn')[i % 2]}_{i // 2 + 1:02d}"


@triton.jit
def _measure(H, M, Q, NextM, Out, D: tl.constexpr):
    r = tl.program_id(0)
    k = tl.arange(0, 2048)
    off = r * D + k
    h = tl.load(H + off, k < D, 0.).to(tl.float32)
    m = tl.load(M + off, k < D, 0.).to(tl.float32)
    q = tl.load(Q + off, k < D, 0.).to(tl.float32)
    v = tl.load(NextM + off, k < D, 0.).to(tl.float32)
    hh = tl.sum(h * h, 0)
    mm = tl.sum(m * m, 0)
    qq = tl.sum(q * q, 0)
    tl.store(Out + 4 * r, tl.sqrt(mm / D))
    tl.store(Out + 4 * r + 1, tl.sqrt(tl.sum(v * v, 0) / D))
    tl.store(Out + 4 * r + 2, tl.sum(h * m, 0) * tl.rsqrt(tl.maximum(hh * mm, 1.e-24)))
    # Normalizing h before cosine would cancel the same scalar.
    tl.store(Out + 4 * r + 3, tl.sum(q * h, 0) * tl.rsqrt(tl.maximum(hh * qq, 1.e-24)))


def install(trainer):
    """Return the pre-optimizer callback for accumulated, DDP-reduced gate gradients."""
    from launch.alternating_g16_stats import GateHistograms
    from launch.train_single_stream_forgetting import BINS

    evaluate = trainer.evaluate_bpb
    validation, gradients = {}, {}

    def grad_stats(model):
        params = [p.grad for s in model.residual_maps for g in (s.lambda_gate, s.beta_gate)
                  for p in (g.weight, g.bias)]
        norms = torch.stack(torch._foreach_norm(params)).reshape(-1, 2, 2).norm(dim=-1)
        for i, (lam, beta) in enumerate(norms.tolist()):
            gradients[f"lambda_grad_norm/{_name(i)}"] = lam
            gradients[f"beta_grad_norm/{_name(i)}"] = beta

    def measured(model, *args, **kwargs):
        if kwargs.get("split", "val") != "val":
            return evaluate(model, *args, **kwargs)
        sites = model.residual_maps
        device = kwargs["device"]
        hist = {k: GateHistograms(len(sites), device, BINS, groups=1) for k in ("lambda", "beta")}
        totals = torch.zeros((len(sites), 4), dtype=torch.float64, device=device)

        def observe(i, module, inputs, outputs):
            h, v, q, gates = outputs
            for j, table in enumerate(hist.values()):
                table.observe(i, gates[..., j].contiguous())
            n = h.numel() // h.size(-1)
            stats = gates.new_empty(n, 4)
            _measure[(n,)](h, inputs[1], q, v, stats, h.size(-1), num_warps=4)
            totals[i] += stats.sum(0, dtype=torch.float64)

        hooks = [s.register_forward_hook(partial(observe, i)) for i, s in enumerate(sites)]
        try:
            result = evaluate(model, *args, **kwargs)
        finally:
            for hook in hooks:
                hook.remove()
        tokens, world = result["input_tokens"], kwargs["world"]
        for k, table in hist.items():
            validation[k] = table.finish(tokens, world)
        if world > 1:
            dist.all_reduce(totals)
        if kwargs["rank"] == 0:
            names = ("m_rms", "m_next_rms", "cos_h_m", "cos_q_norm_h")
            validation["memory"] = {
                _name(i): {k: v for k, v in zip(names, row) if i or k != "cos_h_m"}
                for i, row in enumerate((totals / tokens).tolist())
            }
        return result

    class EMATracker(trainer.ReferenceTracker):
        def log(self, event):
            step = event.get("step")
            if event["event"] == "train" and gradients:
                atomic_json(self.path.parent / "gate_grad" / f"step_{step:08d}.json",
                            dict(step=step, values=gradients))
                if self.run is not None:
                    self.run.log(dict(gradients), commit=False)
                gradients.clear()
            if event["event"] == "validation" and validation:
                data = {}
                for kind, records in validation.items():
                    meta = {} if kind == "memory" else dict(bins=BINS, interval=[0., 1.])
                    atomic_json(self.path.parent / kind / f"step_{step:08d}.json",
                                dict(step=step, tokens=event["input_tokens"], sites=records, **meta))
                    if self.run is None:
                        continue
                    for site, record in records.items():
                        if kind == "memory":
                            data.update({f"{k}/{site}": v for k, v in record.items()})
                        else:
                            import numpy as np
                            import wandb
                            edges = np.linspace(0., 1., BINS // 2 + 1)
                            counts = np.asarray(record["counts"]).reshape(-1, 2).sum(1)
                            data[f"{kind}/{site}"] = wandb.Histogram(np_histogram=(counts, edges))
                            data[f"{kind}_mean/{site}"] = record["mean"]
                if data:
                    self.run.log(data, commit=False)
                validation.clear()
            super().log(event)

    trainer.evaluate_bpb = measured
    trainer.ReferenceTracker = EMATracker
    return grad_stats
