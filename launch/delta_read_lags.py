"""Observe actual Attention and FFN inputs on the same validation rows as the Delta Read probes."""
from functools import partial

import torch
import torch.distributed as dist
from torch.nn import functional as F

from nexttransformer.runtime.files import atomic_json

LAGS = (1, 2, 4, 8)
STEPS = (500, 1000, 2000)


class InputCosines:
    def __init__(self, model):
        self.rows = 0
        self.inputs = []
        self.handles = [
            layer.register_forward_pre_hook(partial(self.observe, 2 * i + j))
            for i, block in enumerate(model.transformer.h)
            for j, layer in enumerate((block.attn, block.mlp))
        ]

    def observe(self, i, module, args):
        x = args[0]
        if i == 0:
            self.start = self.rows
            self.rows += x.size(0)
        if self.rows <= 100 or self.start >= 124:
            return
        part = x[max(0, 100 - self.start):124 - self.start, 31::32]
        self.inputs.append(F.normalize(part.reshape(-1, x.size(-1)).float(), dim=-1))

    def close(self):
        for h in self.handles:
            h.remove()

    def finish(self, world):
        by_batch = [torch.stack(self.inputs[i:i + 46], 1) for i in range(0, len(self.inputs), 46)]
        q = torch.cat(by_batch)
        values = torch.cat([(q[:, lag:] * q[:, :-lag]).sum(-1) for lag in LAGS], 1)
        sums = torch.stack((values.sum(0, dtype=torch.float64), values.abs().sum(0, dtype=torch.float64)))
        if world > 1:
            dist.all_reduce(sums)
        count = q.size(0) * world
        result = {"tokens": count}
        for lag, part in zip(LAGS, (sums / count).split([46 - lag for lag in LAGS], 1)):
            result[f"lag{lag}"] = dict(mean=part[0].mean().item(), mean_abs=part[1].mean().item(),
                                       by_pair=part[0].tolist())
        return result


def install_lags(trainer, references, *, label="soft", every_validation=False):
    """Collect without a second model pass or any advance of the training data cursor."""
    evaluate = trainer.evaluate_bpb
    pending = {}

    def measure(model, *args, **kwargs):
        # The zero-based optimizer step stays in force through its post-update evaluation.
        if kwargs.get("split", "val") != "val" or (not every_validation and model.optimizer_step + 1 not in STEPS):
            return evaluate(model, *args, **kwargs)
        capture = InputCosines(model)
        try:
            result = evaluate(model, *args, **kwargs)
        finally:
            capture.close()
        pending.update(capture.finish(kwargs["world"]))
        return result

    class LagTracker(trainer.ReferenceTracker):
        def log(self, event):
            if pending and event["event"] == "validation":
                step = event["step"]
                measured = dict(bpb=event["val_bpb"], **pending)
                records = {label: measured, **references.get(str(step), {})}
                atomic_json(self.path.parent / "input_cosine" / f"step_{step:08d}.json",
                            dict(step=step, models=records))
                if self.run is not None:
                    scalars = {}
                    for name, row in records.items():
                        if "bpb" in row:
                            scalars[f"comparison/{name}_bpb"] = row["bpb"]
                            if name != label:
                                scalars[f"comparison/bpb_minus_{name}"] = measured["bpb"] - row["bpb"]
                        for lag in LAGS:
                            key = f"lag{lag}"
                            if key in row:
                                scalars[f"input_cosine/{name}_{key}"] = row[key]["mean"]
                                scalars[f"input_cosine_abs/{name}_{key}"] = row[key]["mean_abs"]
                    self.run.log(scalars, commit=False)
                pending.clear()
            super().log(event)

    trainer.evaluate_bpb = measure
    trainer.ReferenceTracker = LagTracker
