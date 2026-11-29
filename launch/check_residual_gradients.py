"""Compare trained native Torch weights and all DDP-averaged gradients across residual backends."""

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


def moments(observed, reference):
    """Accumulate in chunks to bound temporary GPU allocations for large token tables."""
    values = torch.zeros(4, dtype=torch.float64, device=observed.device)
    for obs, ref in zip(
        observed.detach().flatten().split(1048576),
        reference.flatten().split(1048576),
        strict=True,
    ):
        obs, ref = obs.float(), ref.float()
        values += torch.stack(
            [
                torch.sum(v, dtype=torch.float64)
                for v in ((obs - ref).square(), ref.square(), obs.square(), obs * ref)
            ]
        )
    return values


def describe(values):
    diff, ref, obs, dot = values.tolist()
    return dict(
        relative_l2=math.sqrt(diff / ref) if ref else None,
        cosine=dot / math.sqrt(ref * obs) if ref and obs else None,
        reference_l2=math.sqrt(ref),
        observed_l2=math.sqrt(obs),
    )


def gradient_groups(name):
    if name.startswith("residual_maps."):
        return ("all", "routing", name.split(".")[-1])
    if name == "depth_queries":
        return ("all", "routing", "depth_queries")
    return ("all", "backbone")


def compare(args, device, rank, world, after_first_backward=None):
    from nanochat.tokenizer import RustBPETokenizer
    from nexttransformer.models.lm import build_model
    from nexttransformer.protocol.spec import load_config
    from nexttransformer.runtime.data import BestFitStream
    from nexttransformer.runtime import megatron_mhc, nemo_mhc, residual_kernels

    project = Path(__file__).resolve().parents[1]
    site = json.loads(Path(args.site_config).read_text())
    tokenizer = RustBPETokenizer.from_directory(Path(site["resources"]) / "tokenizer")
    stream = BestFitStream(
        site["data_dir"], tokenizer, "val", rank, world, 2048, tokenizer_threads=1
    )
    inputs, targets = stream.batch(1, device)
    batch_hash = hashlib.sha256(
        inputs.cpu().numpy().tobytes() + targets.cpu().numpy().tobytes()
    ).hexdigest()
    hashes = [None] * world
    dist.all_gather_object(hashes, batch_hash)
    result = {
        "tokens": targets.numel() * world,
        "seed": 42,
        "step": 50,
        "packed_batch_digests": hashes,
        "methods": {},
    }
    for method, checkpoint, candidates in [
        (
            "mhc",
            args.mhc_checkpoint,
            ("torch", "torch_repeat", "previous", "automodel", "megatron"),
        ),
        ("attnres", args.attnres_checkpoint, ("torch", "torch_repeat", "previous")),
    ]:
        result["methods"][method] = {}
        config = load_config(project / "configs/residual" / f"{method}.json")
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            weights = torch.load(
                checkpoint, mmap=True, map_location="cpu", weights_only=True
            )["model"]
        for backend in candidates:
            model = build_model(config, device, 42)
            model.load_state_dict(weights)
            model.set_training_stage(50)
            model.set_step(50)
            if backend in ("previous", "automodel", "megatron"):
                {
                    "previous": residual_kernels,
                    "automodel": nemo_mhc,
                    "megatron": megatron_mhc,
                }[backend].attach(model)
            wrapped = DistributedDataParallel(
                model, device_ids=[device.index], broadcast_buffers=False
            )
            logits = wrapped(inputs)
            loss = model._token_loss(logits, targets).mean()
            loss.backward()
            if after_first_backward is not None:
                after_first_backward()
                after_first_backward = None
            logits = logits.detach()
            ce = loss.detach().double()
            dist.all_reduce(ce)
            ce /= world
            params = {
                name: p for name, p in model.named_parameters() if p.requires_grad
            }
            assert all(p.grad is not None for p in params.values())
            if backend == "torch":
                reference_logits, reference_ce = logits, ce.item()
                if rank == 0:
                    reference_grads = {
                        k: p.grad.detach().clone() for k, p in params.items()
                    }
                result["methods"][method]["torch_ce"] = reference_ce
            else:
                log_stats = moments(logits, reference_logits)
                dist.all_reduce(log_stats)
                changed = (logits.argmax(-1) != reference_logits.argmax(-1)).sum()
                dist.all_reduce(changed)
                if rank == 0:
                    groups = {}
                    for k, p in params.items():
                        stats = moments(p.grad, reference_grads[k])
                        for g in gradient_groups(k):
                            if g not in groups:
                                groups[g] = torch.zeros_like(stats)
                            groups[g] += stats
                    outcome = dict(
                        ce=ce.item(),
                        delta_ce=ce.item() - reference_ce,
                        logits=describe(log_stats),
                        top1_changed=changed.item(),
                        parameter_tensors=len(params),
                        grads={g: describe(v) for g, v in groups.items()},
                    )
                    if not all(
                        math.isfinite(d["relative_l2"])
                        for d in [outcome["logits"], *outcome["grads"].values()]
                    ):
                        raise ValueError("Nonfinite gradient or output discrepancy")
                    result["methods"][method][backend] = outcome
                    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
                    print(
                        method,
                        backend,
                        outcome["logits"],
                        outcome["grads"]["all"],
                        flush=True,
                    )
            del params, loss, wrapped, model, logits
            gc.collect()
            torch.cuda.empty_cache()
            dist.barrier()
        del reference_logits, weights
        if rank == 0:
            del reference_grads
    return result


def main(after_init=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-config", required=True)
    parser.add_argument("--mhc-checkpoint", required=True)
    parser.add_argument("--attnres-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    from nexttransformer.runtime.site import bootstrap_runtime

    bootstrap_runtime()
    from nexttransformer.runtime.process import initialize

    rank, world, device = initialize(42)
    assert world == 8
    after_backward = after_init(rank) if after_init else None
    compare(args, device, rank, world, after_backward)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
