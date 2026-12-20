"""Independent normalized-key check for the memory-weighted Delta direction."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat_complement_delta import delta_write
from nexttransformer.methods.chordres_flat_complement_delta.kernels import DeltaWrite

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def compare(width):
    h, m, z = [torch.randn(2, width, 73, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
               for _ in range(3)]
    m[:, :6].zero_()
    z[:, 4:12].zero_()
    h[:, 10:17].zero_()
    m[:, 20:30, 0] *= 10
    c = torch.rand(2, 73, 5, device=h.device)
    inputs = tuple(v.requires_grad_() for v in (h, m, z, c))
    ref = tuple(v.detach().double().requires_grad_() for v in inputs)
    pos, memory, force, ctl = ref
    _, perp, par, beta, logit = ctl.split(1, -1)
    f = F.rms_norm(force, (width,), eps=.05**2)
    axis = F.normalize(memory, dim=-1)
    fp = axis * (f * axis).sum(-1, True)
    step = par * fp + perp * (f - fp)
    unit = F.normalize(pos + step, dim=-1)
    u = step - (step * unit).sum(-1, True) * unit
    v = u.norm(dim=-1, keepdim=True)
    k = torch.where(v > 1.e-6 * step.norm(dim=-1, keepdim=True), F.normalize(u, dim=-1), 0.)
    b = beta * memory
    dk = k / (1. + b.square() / (b.square().mean(-1, True) + 1.e-12))
    error = logit.sigmoid() * (v - (k * b).sum(-1, True))
    mn = b + error * dk / (k * dk).sum(-1, True).clamp_min(1.e-12)
    expected = pos + step, mn
    seeds = torch.randn_like(h), torch.randn_like(m)
    exact = torch.autograd.grad(expected, ref, tuple(s.double() for s in seeds))
    for write in (delta_write, DeltaWrite.apply):
        out = write(*inputs, True)
        got = torch.autograd.grad(out, inputs, seeds)
        stats = []
        for i, (a, truth) in enumerate(zip(out + got, expected + exact, strict=True)):
            a, truth = a.detach().double(), truth.detach()
            rel = float((a - truth).norm() / truth.norm().clamp_min(1.e-12))
            cs = float(F.cosine_similarity(a.flatten(), truth.flatten(), dim=0))
            assert rel < .01 and cs > .9999, (i, rel, cs)
            stats.append((i, rel, cs))
    assert torch.equal(out[0], DeltaWrite.apply(*inputs)[0])
    base = delta_write(*ref)[1]
    weighted = delta_write(*ref, True)[1]
    torch.testing.assert_close((weighted * k).sum(-1), (base * k).sum(-1))
    assert (weighted - base).norm() > 0
    return stats


@pytest.mark.parametrize("width", [128, 1536])
def test_feedback(width):
    torch.manual_seed(68)
    compare(width)


def test_group16_h0():
    from nexttransformer.models.lm import build_model
    from nexttransformer.protocol.spec import config_path, load_config

    cfg = load_config(config_path("chordres_flat_delta_group16_h0"))
    model = build_model(cfg, torch.device("cuda", torch.cuda.current_device()), seed=42)
    seen = []

    def check_first_read(_, args):
        h, m = args
        assert h is m and h.requires_grad and h.norm() > 0
        seen.append(h.shape)

    hook = model.residual_maps[0].register_forward_pre_hook(check_first_read)
    model(torch.arange(128, device="cuda").reshape(1, -1))
    hook.remove()
    assert seen == [(1, 128, cfg.width)]
