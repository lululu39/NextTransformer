"""Paired checks for Group16 without prediction subtraction and with state gates."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat_complement_delta.kernels import DeltaWrite
from nexttransformer.methods.chordres_flat_delta_group16 import GroupSite
from nexttransformer.methods.chordres_flat_group16_add import group_write
from nexttransformer.methods.chordres_flat_group16_add.kernels import GroupWrite
from nexttransformer.methods.chordres_flat_group16_sd import StateGateSite, Group16StateDependent

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def oracle(h, m, z, controls, weights=None):
    _, perp, par, eta = controls[..., :4].split(1, -1)
    f = F.rms_norm(z, (h.size(-1),), eps=.05**2)
    axis = F.normalize(m, dim=-1)
    fp = axis * (f * axis).sum(-1, True)
    step = par * fp + perp * (f - fp)
    x = F.normalize(h + step, dim=-1)
    u = step - x * (step * x).sum(-1, True)
    v = u.norm(dim=-1, keepdim=True)
    k = torch.where(v > 1.e-6 * step.norm(dim=-1, keepdim=True), F.normalize(u, dim=-1), 0.)
    logits = controls[..., 4:]
    if weights is not None:
        wm, wu = weights.chunk(2)
        logits = logits + F.linear(torch.cat((m, u), -1), torch.cat((wm, wu), -1))
    prior = m * torch.sigmoid(logits).repeat_interleave(h.size(-1) // 16, dim=-1)
    target = v if weights is None else v - (k * prior).sum(-1, True)
    return h + step, prior + eta * target * k


def compare(width, sd):
    h, m, z = [torch.randn(2, width, 91, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
               for _ in range(3)]
    m[:, :7].zero_()
    z[:, 4:15].zero_()
    h[:, 13:18].zero_()
    c = torch.randn(2, 91, 20, device=h.device)
    c[..., 1:3] = F.softplus(c[..., 1:3])
    c[..., 3].sigmoid_()
    values = [h, m, z, c]
    if sd:
        values.append(torch.randn(32, width, device=h.device) * .018)
    inputs = tuple(v.requires_grad_() for v in values)
    ref = tuple(v.detach().double().requires_grad_() for v in inputs)
    want = oracle(*ref)
    seeds = torch.randn_like(h), torch.randn_like(m)
    exact = torch.autograd.grad(want, ref, tuple(v.double() for v in seeds))
    for write in (group_write, GroupWrite.apply):
        out = write(*inputs, *(() if sd else (None,)))
        grads = torch.autograd.grad(out, inputs, seeds)
        stats = []
        for i, (a, b) in enumerate(zip(out + grads, want + exact, strict=True)):
            a, b = a.detach().double(), b.detach()
            rel = float((a - b).norm() / b.norm().clamp_min(1.e-12))
            cos = float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0))
            assert rel < .01 and cos > .9999, (i, rel, cos)
            stats.append((i, rel, cos))
        if sd:
            assert torch.all(grads[-1].norm(dim=-1) > 0)
    return stats


@pytest.mark.parametrize("width", [128, 1536])
@pytest.mark.parametrize("sd", [False, True])
def test_forward_backward(width, sd):
    torch.manual_seed(81)
    compare(width, sd)


def test_matched_edit():
    # A unit per-channel step, exactly orthogonal to the all-ones next position.
    u = torch.ones(2, 1536, device="cuda", dtype=torch.bfloat16)
    u[:, ::2] = -1
    h, m = 1 - u, 2 * u
    c = torch.zeros(2, 20, device=h.device)
    c[:, 1:3] = (1. + .05**2)**.5
    c[:, 3] = .5
    for write in (group_write, GroupWrite.apply):
        x1, add = write(h, m, u, c, None)
        x2, delta = write(h, m, u, c, c.new_zeros(32, 1536))
        assert torch.equal(x1, x2)
        assert torch.equal(delta, u) and torch.equal(add - delta, .5 * u)


def test_gate_paths():
    torch.manual_seed(37)
    original = GroupSite(1536, False).cuda()
    site = StateGateSite(1536, False).cuda()
    with torch.no_grad():
        original.token_weight.normal_(std=.012)
        original.write_bias.normal_(std=.3)
        # Row 3 now carries the write rate, row 4 the first retention logit.
        site.token_weight.copy_(original.token_weight)
        site.token_weight[[3, 4]] = original.token_weight[[4, 3]]
        site.write_bias.copy_(original.write_bias)
        site.write_bias[[0, 1]] = original.write_bias[[1, 0]]
    h, m, z = [torch.randn(1, 383, 1536, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    q, c = original(h, m)
    expected = DeltaWrite.apply(h, m, z, c)
    read, controls = site(h, m)
    got = GroupWrite.apply(h, m, z, controls, Group16StateDependent.gate_weight(site))
    assert torch.equal(q, read)
    for a, b in zip(got, expected, strict=True):
        assert torch.equal(a, b)
    seed = torch.randn_like(m)
    dw = torch.autograd.grad(got[1], site.state_weight, seed)[0]
    assert torch.all(dw.norm(dim=-1) > 0)
    assert not hasattr(StateGateSite(1536, True), "state_weight")
