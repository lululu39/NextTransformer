"""Check independent erase/write gates and 16-way retention on one global key."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat_complement_delta import delta_write
from nexttransformer.methods.chordres_flat_complement_delta.kernels import DeltaWrite
from nexttransformer.methods.chordres_flat_delta_erase import DeltaGateSite
from nexttransformer.methods.chordres_flat_delta_group16 import GroupSite

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def oracle(h, m, z, c, raw_step=False):
    _, perp, par, beta, eta = c[..., :5].split(1, dim=-1)
    erase = eta.sigmoid()
    if c.size(-1) == 20:
        beta = torch.cat((beta, c[..., 5:].sigmoid()), dim=-1).repeat_interleave(h.size(-1) // 16, -1)
        write = erase
    else:
        write = c[..., 5:].sigmoid()
    f = F.rms_norm(z, (h.size(-1),), eps=.05**2)
    axis = F.normalize(m, dim=-1)
    fp = axis * (axis * f).sum(-1, True)
    step = par * fp + perp * (f - fp)
    pos = F.normalize(h + step, dim=-1)
    u = step if raw_step else step - pos * (step * pos).sum(-1, True)
    v = u.norm(dim=-1, keepdim=True)
    k = torch.where(v > 1.e-6 * step.norm(dim=-1, keepdim=True), F.normalize(u, dim=-1), 0.)
    prior = beta * m
    return h + step, prior + (write * v - erase * (k * prior).sum(-1, True)) * k


def compare(width, count, raw_step=False):
    h, m, z = [torch.randn(2, width, 73, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
               for _ in range(3)]
    m[:, :8].zero_()
    z[:, 4:16].zero_()
    h[:, 12:20].zero_()
    c = torch.randn(2, 73, count, device=h.device)
    c[..., 1:3] = F.softplus(c[..., 1:3])
    c[..., 3].sigmoid_()
    inputs = tuple(x.requires_grad_() for x in (h, m, z, c))
    ref = tuple(x.detach().double().requires_grad_() for x in inputs)
    want = oracle(*ref, raw_step)
    seeds = torch.randn_like(h), torch.randn_like(m)
    exact = torch.autograd.grad(want, ref, tuple(x.double() for x in seeds))
    for fn in (delta_write, DeltaWrite.apply):
        out = fn(*inputs, False, raw_step)
        grads = torch.autograd.grad(out, inputs, seeds)
        stats = []
        for i, (a, b) in enumerate(zip(out + grads, want + exact, strict=True)):
            a, b = a.detach().double(), b.detach()
            rel = float((a - b).norm() / b.norm().clamp_min(1.e-12))
            cos = float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0))
            assert rel < .01 and cos > .9999, (i, rel, cos)
            stats.append((i, rel, cos))
        assert torch.all(grads[-1][..., 3:].flatten(0, 1).norm(dim=0) > 0)
    return stats


@pytest.mark.parametrize("width", [128, 1536])
@pytest.mark.parametrize("count", [6, 20])
def test_forward_backward(width, count):
    torch.manual_seed(39)
    compare(width, count)


def test_gate_limits():
    z = torch.ones(3, 1536, device="cuda", dtype=torch.bfloat16)
    z[:, ::2] = -1
    h, m = 1 - z, 1 + 4 * z
    c = torch.tensor([0., 1., 1., .5, 0., 0.], device="cuda").repeat(3, 1)
    c[:, 1:3] *= (1. + .05**2)**.5
    c[:, 4:] = c.new_tensor([[-torch.inf, -torch.inf], [torch.inf, -torch.inf], [-torch.inf, torch.inf]])
    # No edit, erase only, add only. The retained constant component stays.
    expected = .5 + z * z.new_tensor([2., 0., 3.])[:, None]
    for fn in (delta_write, DeltaWrite.apply):
        assert torch.equal(fn(h, m, z, c)[1], expected)
        gates = torch.zeros(3, 20, device=h.device)
        gates[:, 3] = .25
        gates[:, 5:] = torch.linspace(-3., 3., 15, device=h.device)
        _, retained = fn(h, m, torch.zeros_like(z), gates)
        beta = torch.cat((gates[:, 3:4], gates[:, 5:].sigmoid()), dim=-1)
        assert torch.equal(retained, (beta.repeat_interleave(96, dim=1) * m).bfloat16())


@pytest.mark.parametrize("cls", [DeltaGateSite, GroupSite])
def test_gate_rows(cls):
    torch.manual_seed(41)
    site = cls(1536, False).cuda()
    h, m, z = [torch.randn(1, 387, 1536, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    _, c = site(h, m)
    assert torch.all(c[..., 3] == .5) and torch.all(c[..., 4:] == 0.)
    hn, mn = DeltaWrite.apply(h, m, z, c)
    base = DeltaWrite.apply(h, m, z, c[..., :5])
    assert torch.equal(hn, base[0]), (cls, (hn != base[0]).sum(), (hn - base[0]).abs().max())
    assert torch.equal(mn, base[1]), (cls, (mn != base[1]).sum(), (mn - base[1]).abs().max())
    with torch.no_grad():
        site.token_weight.normal_(std=.01)
        site.mix_scales.fill_(.09)
        site.write_bias.normal_(std=.2)
    _, c = site(h, m)
    out = DeltaWrite.apply(h, m, z, c)
    seed = torch.randn_like(h), torch.randn_like(m)
    params = site.token_weight, site.write_bias, site.mix_scales
    grads = torch.autograd.grad(out, params, seed)
    x = F.rms_norm(h.float(), (1536,), eps=1.e-6)
    raw = F.linear(x, site.token_weight)
    steps = F.softplus(raw[..., 1:3] * site.mix_scales[1] + site.steps)
    r = raw[..., 3:] * site.mix_scales[2] + site.write_bias
    gates = torch.cat((raw[..., :1], steps, r[..., :1].sigmoid(), r[..., 1:]), -1)
    expected = oracle(h.float(), m.float(), z.float(), gates)
    exact = torch.autograd.grad(expected, params, tuple(x.float() for x in seed))
    for a, b in zip(grads, exact, strict=True):
        assert (a - b).norm() < .01 * b.norm() + 1.e-5
    rows = grads[0][3:]
    assert torch.all(rows.norm(dim=-1) > 0)
    assert torch.all((rows - exact[0][3:]).norm(dim=-1) < .01 * exact[0][3:].norm(dim=-1))


@pytest.mark.parametrize("width", [128, 1536])
def test_raw_step(width):
    torch.manual_seed(42)
    compare(width, 20, raw_step=True)


def test_raw_step_retains_collinear_observation():
    # For U parallel to h_next, only the raw variant observes a nonzero key.
    h = torch.ones(3, 1536, dtype=torch.bfloat16, device="cuda")
    z, m = h.clone(), torch.zeros_like(h)
    m[1] = 4
    m[2] = 2
    z[2] = 0
    c = torch.zeros(3, 20, device=h.device)
    c[:, 1:3] = (1. + .05**2)**.5
    c[:, 3] = .5
    for fn in (delta_write, DeltaWrite.apply):
        x, baseline = fn(h, m, z, c)
        xn, raw = fn(h, m, z, c, False, True)
        assert torch.equal(xn, x)
        assert torch.equal(baseline, .5 * m)
        # Halfway from the retained value to one, or decay only on zero step.
        assert torch.equal(raw, h * h.new_tensor([.5, 1.5, 1.])[:, None])
