"""Select loop residuals with the upstream fixed_recursive depth and FFN rules.

The generic plugin grid searches 16..32 physical layers. Fixed recursion
searches the shared core with prelude, repeats and coda held fixed. Present
that shell to the native depth search and audit the residual on every trial.
The final registered model goes through the native verification and writer.
"""
import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import replace

import torch

from nexttransformer.models.config import candidate_config
from nexttransformer.protocol import calibrate
from nexttransformer.protocol.spec import Protocol, config_file, write_config


class RecursiveGrid(calibrate.Auditor):
    def __init__(self, cache, method):
        super().__init__(cache)
        self.start = candidate_config(method)

    def model(self, shell):
        return replace(self.start, layers=shell.n_layer, core_layers=shell.core_layers,
                       pre_layers=shell.pre_layers, post_layers=shell.post_layers, loops=shell.loops,
                       mlp_width=shell.mlp_width)

    def aggregate(self, shell):
        return super().aggregate(self.model(shell))


def select(method, cache, target):
    grid = RecursiveGrid(cache, method)
    shell = candidate_config("fixed_recursive")
    initial = grid.aggregate(shell)
    shell, cost, trials = grid.structure(shell, initial, target)
    config = grid.model(shell)
    evidence = dict(rule="upstream fixed_recursive core-depth search and 128-wide FFN grid",
                    starting_ffn=grid.start.mlp_width, starting_core=grid.start.core_layers,
                    initial_flops_per_token=initial["flops_per_token"], structural_trials=trials)
    if abs(cost["flops_per_token"] / target - 1) > Protocol().preflight_tolerance:
        slope = grid.ffn_slope(config)
        width = 128 * round((config.mlp_width + (target - cost["flops_per_token"]) / slope) / 128)
        if not 3 * config.width <= width <= 5 * config.width:
            raise ValueError("fixed-recursive residual falls outside the registered FFN grid")
        config = replace(config, mlp_width=width)
        evidence["ffn_slope"] = slope
    return config, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=("residual_standard_fixed_recursive", "attnres_fixed_recursive", "mhc_fixed_recursive"),
                        default=["residual_standard_fixed_recursive", "attnres_fixed_recursive", "mhc_fixed_recursive"])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("configs"))
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    auditor = calibrate.Auditor(args.cache)
    dense = auditor.aggregate(candidate_config("dense"))
    with TemporaryDirectory() as tmp:
        for method in args.methods:
            config, evidence = select(method, args.cache, dense["flops_per_token"])
            write_config(config_file(tmp, method), config, evidence)
        subprocess.run([sys.executable, "-m", "nexttransformer.protocol.calibrate",
                        "--methods", *args.methods, "--cache", str(args.cache), "--reuse-configs", tmp,
                        "--results", str(args.results), "--output", str(args.output)], check=True)


if __name__ == "__main__":
    main()
