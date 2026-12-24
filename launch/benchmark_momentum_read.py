"""Check and time one full-displacement G16 read/write on each local GPU."""
import argparse
import gc
import json
import os
import random
from pathlib import Path

import torch

from nexttransformer.methods.memres_g16_momentum import FOUR_BAND, MomentumSite
from nexttransformer.methods.memres_g16_momentum.fused_backward import read_for_write
from nexttransformer.methods.memres_g16_momentum.kernels import Read, Write


def reference(site, h, m):
    if site.token_weight.dtype == torch.float32:
        return (*site(h, m), h, m)
    # Mirror the FP32 controls used for BF16-sharded MoE parameters.
    scales = site.mix_scales.float()
    w = site.token_weight.float() * torch.cat((scales[:1], scales[1:2].expand(2), scales[2:].expand(17)))[:, None]
    b = torch.cat((site.mu, site.steps, site.write_bias)).float()
    return (*Read.apply(h, m, w, b), h, m)


def measure(shape, param_dtype, replays, rank):
    torch.manual_seed(123 + rank)
    h, m, f = [torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    seeds = tuple(torch.randn_like(h) for _ in range(3))
    site = MomentumSite(shape[-1], FOUR_BAND).to(device="cuda", dtype=param_dtype)
    with torch.no_grad():
        site.token_weight.normal_(std=.035)
        site.mu.fill_(.28)
        site.steps[1].add_(.52)
        site.mix_scales.fill_(.11)
    reads = {"stock": reference, "fused": read_for_write}

    def run(key, backward):
        q, c, x, mem = reads[key](site, h, m)
        out = (q, *Write.apply(x, mem, f, c, False))
        if backward:
            return torch.autograd.grad(out, (h, m, f, *site.parameters()), seeds)
        return out

    results = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for case, backward in (("forward", False), ("pair", True)):
            old, new = run("stock", backward), run("fused", backward)
            for i, (a, b) in enumerate(zip(old, new, strict=True)):
                if not torch.equal(a, b):
                    raise RuntimeError(f"{shape} {case} tensor {i} differs on rank {rank}")
            del old, new
            samples = {key: {"us": []} for key in reads}
            graphs = {}
            for key in reads:
                for _ in range(4):
                    run(key, backward)
                torch.cuda.reset_peak_memory_stats()
                start = torch.cuda.memory_allocated()
                run(key, backward)
                samples[key]["peak"] = torch.cuda.max_memory_allocated() - start
                graphs[key] = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graphs[key], stream=stream):
                    run(key, backward)
                graphs[key].replay()
            stream.synchronize()
            order = list(reads)
            rng = random.Random(193 + rank)
            events = []
            for _ in range(replays):
                rng.shuffle(order)
                for key in order:
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    begin.record()
                    graphs[key].replay()
                    end.record()
                    events.append((key, begin, end))
            stream.synchronize()
            for key, begin, end in events:
                samples[key]["us"].append(begin.elapsed_time(end) * 1000)
            results[case] = samples
            del graphs
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replays", type=int, default=101)
    parser.add_argument("--memory-fraction", type=float)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    if args.memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, rank)
    args.output.mkdir(exist_ok=True, parents=True)
    results = {}
    for name, shape, dtype in (("dense", (8, 2048, 1536), torch.float32), ("moe", (8, 4096, 1024), torch.bfloat16)):
        results[name] = measure(shape, dtype, args.replays, rank)
        gc.collect()
        torch.cuda.empty_cache()
    (args.output / f"timing-{rank}.json").write_text(json.dumps(results) + "\n")


if __name__ == "__main__":
    main()
