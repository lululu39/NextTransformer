"""Independent checks of raw branch outputs and the two-axis memory edit."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat_complement import complement_write
from nexttransformer.methods.chordres_flat_complement.kernels import ComplementWrite
from nexttransformer.methods.chordres_flat_complement_delta import delta_write
from nexttransformer.methods.chordres_flat_complement_delta.kernels import DeltaWrite
from nexttransformer.methods.chordres_flat_group16_dual import DualSite

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def oracle(h, m, z, c):
    def project(a, x):
        unit = F.normalize(a, dim=-1)
        return (unit * x).sum(-1, True) * unit

    dual = c.size(-1) == 23
    f = F.rms_norm(z, (h.size(-1),), eps=.05**2) if dual else z
    fp = project(m, f)
    step = c[..., 2:3] * fp + c[..., 1:2] * (f - fp)
    x = h + step
    if c.size(-1) == 3:
        return (x,)
    rates = torch.cat((c[..., 3:4], (c[..., 7:22] if dual else c[..., 5:]).sigmoid()), -1)
    prior = rates.repeat_interleave(h.size(-1) // 16, -1) * m
    u = step - project(x, step)
    valid = u.norm(dim=-1, keepdim=True) > 1.e-6 * step.norm(dim=-1, keepdim=True)
    if dual:
        sp = project(m, step)
        candidate = prior + c[..., 4:5] * sp + c[..., 5:6] * (step - sp)
        retained = candidate - c[..., 6:7].sigmoid() * project(x, candidate)
        correction = c[..., 22:23].sigmoid() * project(u, step - candidate)
    else:
        retained = prior
        correction = c[..., 4:5].sigmoid() * project(u, step - prior)
    return x, retained + torch.where(valid, correction, 0.)


def compare(width, count):
    h, m, z = [torch.randn(2, width, 83, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
               for _ in range(3)]
    m[:, :6].zero_()
    z[:, 4:15].zero_()
    h[:, 12:20].zero_()
    z[:, 22:28] *= .01
    c = torch.randn(2, 83, count, device=h.device)
    c[..., 1:3] = F.softplus(c[..., 1:3])
    if count > 3:
        c[..., 3].sigmoid_()
    inputs = tuple(t.requires_grad_() for t in (h, m, z, c))
    ref = tuple(t.detach().double().requires_grad_() for t in inputs)
    want = oracle(*ref)
    seeds = (torch.randn_like(h), torch.randn_like(m))[:len(want)]
    exact = torch.autograd.grad(want, ref, tuple(x.double() for x in seeds))
    writers = (complement_write, ComplementWrite.apply) if count == 23 else (delta_write, DeltaWrite.apply)
    for fn in writers:
        got = fn(*inputs) if count == 23 else fn(*inputs, False, False, False)
        if count == 3:
            assert got[1] is None
            got = got[:1]
        grads = torch.autograd.grad(got, inputs, seeds)
        stats = []
        for i, (a, b) in enumerate(zip(got + grads, want + exact, strict=True)):
            a, b = a.detach().double(), b.detach()
            rel = float((a - b).norm() / b.norm().clamp_min(1.e-12))
            cos = float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0))
            assert rel < .01 and cos > .9999, (count, i, rel, cos)
            stats.append((i, rel, cos))
    return stats


@pytest.mark.parametrize("width", [128, 1536])
@pytest.mark.parametrize("count", [3, 20, 23])
def test_forward_backward(width, count):
    torch.manual_seed(142)
    compare(width, count)


def test_raw_amplitude():
    h = torch.zeros(2, 1536, device="cuda", dtype=torch.bfloat16)
    z = torch.ones_like(h)
    z[1] *= 4.
    c = torch.ones(2, 20, device=h.device)
    for count in (3, 20):
        for write in (delta_write, DeltaWrite.apply):
            x, _ = write(h, h, z, c[:, :count], False, False, False)
            assert torch.equal(x, z)


def test_dual_limits():
    torch.manual_seed(87)
    h, m, z = [torch.randn(1, 257, 1536, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    site = DualSite(1536, False).cuda()
    _, c = site(h, m)
    assert c.size(-1) == 23 and torch.all(c[..., 6:] == 0.)
    x, memory = ComplementWrite.apply(h, m, z, c)
    dw, db = torch.autograd.grad(memory.float().square().sum(), (site.token_weight, site.delta_bias))
    assert torch.all(dw[[6, 22]].norm(dim=-1) > 0) and db.abs().item() > 0
    with torch.no_grad():
        c = c.clone()
        c[..., 22] = -torch.inf
        base = ComplementWrite.apply(h, m, z, c[..., :22])
        off = ComplementWrite.apply(h, m, z, c)
        assert all(torch.equal(a, b) for a, b in zip(base, off, strict=True))
        c[..., 22] = 0.
        c[..., 4:6] = 0.
        c[..., 6] = -torch.inf
        delta = DeltaWrite.apply(h, m, z, torch.cat((c[..., :4], c[..., 22:], c[..., 7:22]), -1))
        dual = ComplementWrite.apply(h, m, z, c)
        assert torch.equal(dual[0], delta[0])
        assert (dual[1].float() - delta[1].float()).norm() < 1.e-4 * delta[1].float().norm()
