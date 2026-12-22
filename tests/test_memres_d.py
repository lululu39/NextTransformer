"""Independent reference equations and gradient checks for the default MemRes-D."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.memres_d_beta75 import MemResSite, reference_read, reference_write
from nexttransformer.methods.memres_d_beta75.kernels import Read, Write
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def oracle(h, m, f, weight, bias):
    z = F.linear(F.rms_norm(h, (h.size(-1),), eps=1e-6), weight, bias)
    q = F.rms_norm(h + z[..., :1] * m, (h.size(-1),), eps=0.)
    perp, par = F.softplus(z[..., 1:3]).chunk(2, -1)
    axis = F.normalize(m, dim=-1)
    parallel = axis * (axis * f).sum(-1, keepdim=True)
    step = perp * (f - parallel) + par * parallel
    x = h + step
    if z.size(-1) == 3:
        return q, x
    rates = torch.cat((z[..., 3:4], z[..., 5:]), -1).sigmoid()
    prior = rates.repeat_interleave(h.size(-1) // 16, -1) * m
    pos = F.normalize(x, dim=-1)
    u = step - pos * (step * pos).sum(-1, keepdim=True)
    value = u.norm(dim=-1, keepdim=True)
    key = torch.where(value > 1e-6 * step.norm(dim=-1, keepdim=True), F.normalize(u, dim=-1), 0.)
    error = value - (key * prior).sum(-1, keepdim=True)
    return q, x, prior + z[..., 4:5].sigmoid() * error * key


def compare(width, terminal):
    h, m, f = [torch.randn(2, width, 137, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
               for _ in range(3)]
    m[:, :9].zero_()
    f[:, 9:16].zero_()
    h[:, 16:27] *= 20.
    count = 3 if terminal else 20
    w = torch.randn(count, width, device=h.device) * .013
    b = torch.randn(count, device=h.device)
    inputs = tuple(x.requires_grad_() for x in (h, m, f, w, b))
    exact_inputs = tuple(x.detach().double().requires_grad_() for x in inputs)
    expected = oracle(*exact_inputs)
    seeds = tuple(torch.randn_like(h) for _ in expected)
    exact = torch.autograd.grad(expected, exact_inputs, tuple(s.double() for s in seeds))
    stats = []
    for read, write in ((reference_read, reference_write), (Read.apply, Write.apply)):
        q, c = read(h, m, w, b)
        x, updated = write(h, m, f, c)
        assert (updated is None) == terminal
        out = (q, x) if terminal else (q, x, updated)
        grads = torch.autograd.grad(out, inputs, seeds)
        for a, target in zip(out + grads, expected + exact, strict=True):
            a, target = a.detach().double().flatten(), target.detach().flatten()
            rel = float((a - target).norm() / target.norm().clamp_min(1e-12))
            cos = float(F.cosine_similarity(a, target, dim=0))
            assert rel < .01 and cos > .9999, (rel, cos)
            stats.append((rel, cos))
    return stats


@pytest.mark.parametrize("width", [128, 1536])
@pytest.mark.parametrize("terminal", [False, True])
def test_equations(width, terminal):
    torch.manual_seed(42)
    compare(width, terminal)


@pytest.mark.parametrize("write", [reference_write, Write.apply])
def test_retention_without_direction(write):
    site = MemResSite(1536).cuda()
    h = torch.randn(2, 1536, device="cuda", dtype=torch.bfloat16)
    m = torch.randn_like(h)
    _, c = site(h, m)
    rates = torch.cat((c[:, 3:4], c[:, 5:].sigmoid()), -1)
    torch.testing.assert_close(rates, torch.full_like(rates, .75))
    assert not c[:, 4].count_nonzero()
    # Use an exactly representable sigmoid at zero to isolate the no-edit path.
    # A one-ULP difference in sigmoid(log(3)) can break a BF16 rounding tie.
    c = c.detach().clone()
    c[:, 3] = .5
    c[:, 5:] = 0.
    for f in (torch.zeros_like(h), h):
        _, kept = write(h, m, f, c)
        torch.testing.assert_close(kept, m * .5, rtol=0, atol=0)


def test_direct_smear():
    cfg = debug_config("memres_d_beta75", width=128, sequence_len=64)
    model = build_model(cfg, "cuda", seed=42)
    ids = torch.arange(64, device="cuda").repeat(2, 1)
    assert not hasattr(model.residual_maps[-1], "write_bias")
    assert model.residual_maps[-1].token_weight.shape == (3, 128)
    with torch.no_grad():
        model.smear_lambda.fill_(.7)
        expected = model._embed_reference(ids)
        h, last_memory = model._ordinary_hidden(ids)
        assert last_memory is None and torch.equal(h, expected)
