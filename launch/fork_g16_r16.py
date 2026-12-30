"""Create an independent, explicitly attributed G16 -> R16 checkpoint.

Run against a trusted native 8-rank checkpoint. No training, no changes to
the parent and no edits to native resume validation. The prefix keeps the
parent's evaluation history and charged FLOPs.
"""
import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from nexttransformer.checks.validate import source_hash as reference_source_hash
from nexttransformer.methods.single_stream_r16_dual_step_read import broadcast_matrix
from nexttransformer.models.lm import build_model
from nexttransformer.models.native.config import NativeTrainConfig
from nexttransformer.protocol.admission import BudgetState, admit_config
from nexttransformer.protocol.spec import config_path
from nexttransformer.runtime.checkpoint import _write
from nexttransformer.runtime.files import atomic_json, sha256
from nexttransformer.runtime.process import source_manifest
from nexttransformer.training.optimizer import parameter_groups

SOURCE = "single_stream_g16_dual_step_read"
TARGET = "single_stream_r16_dual_step_read"
FAMILIES = ("beta", "eta", "mu")


def lift_weights(weights, layers, width):
    result = weights.copy()
    p = broadcast_matrix(width)
    for i in range(2 * layers):
        prefix = f"residual_maps.{i}."
        bias = result.pop(prefix + "bias")
        if bias.shape != (49,) or bias.dtype != torch.float32:
            raise ValueError("Expected packed G16 beta, eta, mu and step biases")
        result[prefix + "alpha_bias"] = bias[48:].clone()
        for j, family in enumerate(FAMILIES):
            result[prefix + "up_" + family] = p.clone()
            result[prefix + "bias_" + family] = bias[16*j:16*j+16].repeat_interleave(width // 16)
    return result


def lift_optimizer(saved, groups, world):
    """Match by name, never by the numerical parameter index of a different model."""
    if "sharding_layout" in saved:
        raise ValueError("This fork expects one node with standard world sharding")
    states = {}
    updated = []
    pid = 0
    for old, new in zip(saved["param_groups"], groups, strict=True):
        if old["kind"] != new["kind"] or old["initial_lr"] != new["initial_lr"]:
            raise ValueError("Optimizer recipe differs from parent")
        names = new["parameter_names"]
        origin = dict(zip(old["parameter_names"], old["params"], strict=True))
        inherited = []
        ids = []
        for name, param in zip(names, new["params"], strict=True):
            ids.append(pid)
            if name.startswith("residual_maps.") and name.split(".")[-1].startswith(("bias_", "up_")):
                if old["kind"] != "adamw" or param.shape[0] % world != 0:
                    raise ValueError(f"Invalid new channel gate layout for {name}")
                shape = (param.shape[0] // world, *param.shape[1:])
                states[pid] = dict(step=0, exp_avg=torch.zeros(shape), exp_avg_sq=torch.zeros(shape))
            else:
                is_alpha = name.endswith(".alpha_bias")
                parent_name = name.removesuffix("alpha_bias") + "bias" if is_alpha else name
                inherited.append(parent_name)
                src_id = origin[parent_name]
                if src_id in saved["state"]:
                    state = saved["state"][src_id]
                    if is_alpha:
                        state = {**state, **{k: state[k][48:].clone() for k in ("exp_avg", "exp_avg_sq")}}
                    states[pid] = state
                elif old["kind"] == "adamw" or src_id == old["params"][0]:
                    raise ValueError(f"Missing optimizer state for {parent_name}")
            pid += 1
        # Muon packs each group under its first key, preserving order is essential.
        if inherited != old["parameter_names"]:
            raise ValueError("Changing the order of existing parameters is unsupported")
        updated.append(dict(old, params=ids, parameter_names=names))
    return dict(state=states, param_groups=updated)


def convert(parent, dest, *, parent_run):
    manifest = json.loads((parent / "complete.json").read_text())
    n, world = manifest["step"], manifest["world_size"]
    if world != 8 or n <= 0 or dest.exists() or parent.resolve() in dest.resolve().parents:
        raise ValueError("Expected an eight-rank parent and a fresh, independent output directory")
    config, _ = admit_config(config_path(TARGET))
    source = replace(config, method=SOURCE)

    def read_file(name):
        p = parent / name
        if sha256(p) != manifest["files"][name]["sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch for {name}")
        return torch.load(p, map_location="cpu", mmap=True, weights_only=False)

    old = read_file("model.pt")
    state = old["state"]
    if (old["model_config"] != asdict(source) or old["train_config"] != asdict(NativeTrainConfig())
            or old["world_size"] != world or state["step"] != n or state["model_hash"] != source.fingerprint
            or state["smoke"] or state["input_tokens"] != n * NativeTrainConfig().global_batch_tokens):
        raise ValueError("Unexpected G16 checkpoint or training budget")
    budget = BudgetState.from_state_dict(state["budget"])
    if budget.optimizer_step != n or state["next_global_sequence"] * config.sequence_len != state["input_tokens"]:
        raise ValueError("Invalid training cursor")
    model = build_model(config, "meta")
    model.set_training_stage(n)
    groups = parameter_groups(model)
    weights = lift_weights(old["model"], config.n_layer, config.width)
    def signature(m):
        return {key: tuple(t.shape) for key, t in m.items()}

    if signature(weights) != signature(model.state_dict()):
        raise ValueError("R16 shape mismatch")
    native = source_manifest()
    lineage = dict(parent_run=parent_run, parent_method=SOURCE, parent_step=n,
                   parent_manifest=sha256(parent / "complete.json"), parent_model_hash=state["model_hash"],
                   parent_software=state["software"], inherited_prefix=True,
                   reset_adam=["up_beta", "up_eta", "up_mu", "bias_beta", "bias_eta", "bias_mu"])
    # Retain the runtime and accelerator requirements; record both source identities.
    software = dict(state["software"], git_commit=native["commit"], native_source_sha256=native["sha256"],
                    reference_source_hash=reference_source_hash())
    converted = dict(old, model=weights, model_config=asdict(config),
                     state=dict(state, software=software, model_hash=config.fingerprint, fork=lineage))
    dest.mkdir(parents=True)
    files = {"model.pt": _write(dest, "model.pt", converted)}
    for rank in range(world):
        name = f"rank_{rank:04d}.pt"
        shard = read_file(name)
        if shard["data"]["rows"] * world * config.sequence_len != state["input_tokens"]:
            raise ValueError(f"Rank {rank} has the wrong data cursor")
        shard["optimizer"] = lift_optimizer(shard["optimizer"], groups, world)
        files[name] = _write(dest, name, shard)
        del shard
    atomic_json(dest / "fork.json", dict(lineage, method=TARGET, software=software))
    atomic_json(dest / "complete.json", dict(step=n, world_size=world, files=files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--parent-run", required=True)
    args = parser.parse_args()
    convert(args.parent, args.output, parent_run=args.parent_run)
