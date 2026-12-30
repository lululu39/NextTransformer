"""Distributed validation histograms for scalar write and grouped retention gates."""
import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _observe(X, Counts, Moments, Low, High, N, GROUPS: tl.constexpr, BINS: tl.constexpr,
             LIMIT: tl.constexpr, BLOCK: tl.constexpr, LOWER: tl.constexpr = 0.):
    # Reduce each tile before updating the site totals, including when all gates are equal.
    k = tl.program_id(1)
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = row < N
    x = tl.load(X + row * GROUPS + k, active, 0.)
    valid = active & (x >= LOWER) & (x <= LIMIT)
    bins = tl.minimum(((x - LOWER) * (BINS / (LIMIT - LOWER))).to(tl.int32), BINS - 1)
    hist = tl.histogram(bins, 1024, mask=valid)
    j = tl.arange(0, 1024)
    tl.atomic_add(Counts + k * BINS + j, hist, mask=(j < BINS) & (hist != 0), sem="relaxed")
    val = x.to(tl.float64)
    tl.atomic_add(Moments + 2 * k, tl.sum(val, 0), sem="relaxed")
    tl.atomic_add(Moments + 2 * k + 1, tl.sum(val * val, 0), sem="relaxed")
    tl.atomic_min(Low + k, tl.min(tl.where(active, x, LIMIT), 0), sem="relaxed")
    tl.atomic_max(High + k, tl.max(tl.where(active, x, LOWER), 0), sem="relaxed")


class GateHistograms:
    """Keep sufficient statistics on-device without retaining validation activations."""
    def __init__(self, sites, device, bins, groups=8, limit=1., lower=0., *, alternating=None):
        if groups not in (1, 4, 8, 16, 32, 64):
            raise ValueError("Expected 1, 4, 8, 16, 32 or 64 gates")
        # Older eight-row callers record the alternating half of 16 groups.
        self.alternating = groups == 8 if alternating is None else alternating
        self.lower = lower
        self.limit = limit
        self.groups = groups
        self.bins = bins
        self.counts = torch.zeros((sites, groups, bins), dtype=torch.int32, device=device)
        self.moments = torch.zeros((sites, groups, 2), dtype=torch.float64, device=device)
        self.low = torch.full((sites, groups), limit, dtype=torch.float32, device=device)
        self.high = torch.full_like(self.low, lower)

    def capture(self, i, module, inputs, outputs):
        self.observe(i, outputs[1])

    def observe(self, i, values):
        n = values.numel() // self.groups
        _observe[(triton.cdiv(n, 2048), self.groups)](
            values, self.counts[i], self.moments[i], self.low[i], self.high[i], n, self.groups, self.bins, self.limit, 2048, self.lower)

    def finish(self, tokens, world):
        if world > 1:
            dist.all_reduce(self.counts)
            dist.all_reduce(self.moments)
            dist.all_reduce(self.low, op=dist.ReduceOp.MIN)
            dist.all_reduce(self.high, op=dist.ReduceOp.MAX)
            if dist.get_rank() != 0:
                return {}
        if not (self.counts.sum(-1) == tokens).all():
            raise ValueError("Expected one finite value per active gate and validation token")
        # Append a pooled row for the existing per-sublayer W&B panels.
        counts = torch.cat((self.counts, self.counts.sum(1, keepdim=True)), 1).tolist()
        moments = torch.cat((self.moments, self.moments.mean(1, keepdim=True)), 1) / tokens
        mean, second = moments.unbind(-1)
        std = (second - mean.square()).clamp_min(0.).sqrt()
        lo = torch.cat((self.low, self.low.amin(1, keepdim=True)), 1)
        hi = torch.cat((self.high, self.high.amax(1, keepdim=True)), 1)
        stats = torch.stack((mean, std, lo, hi), -1).tolist()
        result = {}
        for i, row in enumerate(stats):
            records = [dict(mean=m, std=s, minimum=a, maximum=b, counts=counts[i][k])
                       for k, (m, s, a, b) in enumerate(row)]
            pooled = records.pop()
            if self.groups > 1:
                indices = range((i // 2) % 2, 16, 2) if self.alternating else range(self.groups)
                pooled["groups"] = {str(k): r for k, r in zip(indices, records, strict=True)}
            result[f"{('attn', 'ffn')[i % 2]}_{i // 2 + 1:02d}"] = pooled
        return result
