"""Check SingleNorm's compact retention read and independent initializations."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat_complement_delta.kernels import DeltaWrite
from nexttransformer.methods.chordres_flat_group16_single_norm import SingleNormSite
from nexttransformer.methods.chordres_flat_single_norm_bias import BiasSite
from nexttransformer.methods.chordres_flat_single_norm_local import LocalSite
from nexttransformer.methods.chordres_flat_single_norm_local.kernels import LocalRead

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def retention(c):
    return torch.cat((c[..., 3:4], c[..., 5:].sigmoid()), -1)


def oracle(h, m, w, bias):
    width = h.size(-1)
    x = F.rms_norm(h, (width,), eps=1.e-6)
    z = F.linear(x, w[[0, 1, 2, 4]], bias[[0, 1, 2, 4]])
    groups = F.rms_norm(h.unflatten(-1, (16, -1)), (width // 16,), eps=1.e-6)
    slopes = w[3].reshape(16, -1)
    rates = torch.einsum("...gd,gd->...g", groups, slopes) + torch.cat((bias[3:4], bias[5:]))
    controls = torch.cat((z[..., :1], F.softplus(z[..., 1:3]), rates[..., :1].sigmoid(),
                          z[..., 3:4], rates[..., 1:]), dim=-1)
    raw = h + z[..., :1] * m
    return raw / raw.square().mean(-1, True).clamp_min(1.e-12).sqrt(), controls


def compare(width):
    h, m = [torch.randn(2, width, 193, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
            for _ in range(2)]
    h[:, :8, :width // 16].zero_()
    h[:, 8:16, -width // 16:] *= 30.
    m[:, 5:12].zero_()
    inputs = tuple(v.requires_grad_() for v in (h, m, torch.randn(5, width, device=h.device) * .01,
                                                torch.randn(20, device=h.device)))
    ref = tuple(v.detach().double().requires_grad_() for v in inputs)
    out, target = LocalRead.apply(*inputs), oracle(*ref)
    seeds = tuple(torch.randn_like(t) for t in out)
    grads = torch.autograd.grad(out, inputs, seeds)
    exact = torch.autograd.grad(target, ref, tuple(t.double() for t in seeds))
    stats = []
    for i, (a, b) in enumerate(zip(out + grads, target + exact, strict=True)):
        a, b = a.detach().double(), b.detach()
        rel = float((a - b).norm() / b.norm().clamp_min(1.e-12))
        cos = float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0))
        assert rel < .01 and cos > .9999, (i, rel, cos)
        stats.append((i, rel, cos))
    g = grads[2][3].view(16, -1)
    gt = exact[2][3].view(16, -1)
    assert torch.all((g.double() - gt).norm(dim=-1) < .001 * gt.norm(dim=-1))
    return stats


@pytest.mark.parametrize("width", [128, 1536])
def test_local_gradient(width):
    torch.manual_seed(73)
    compare(width)


def test_group_isolation():
    torch.manual_seed(85)
    site = LocalSite(1536, False).cuda()
    full = SingleNormSite(1536, False).cuda()
    h, m = [torch.randn(1, 64, 1536, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    with torch.no_grad():
        site.token_weight.normal_(std=.1)
        site.mix_scales.fill_(.1)
        site.mu.fill_(.3)
        site.write_bias.normal_(std=.3)
        for name, param in site.named_parameters():
            if name != 'token_weight':
                dict(full.named_parameters())[name].copy_(param)
        full.token_weight[:5].copy_(site.token_weight)
    q, c = site(h, m)
    q0, c0 = full(h, m)
    assert torch.equal(q, q0) and torch.equal(c[..., [0, 1, 2, 4]], c0[..., [0, 1, 2, 4]])
    expected = site.double()(h.double(), m.double())
    torch.testing.assert_close(c.double(), expected[1], rtol=1.e-5, atol=2.e-6)
    site.float()
    changed = h.clone()
    changed[..., 7 * 96:8 * 96] *= -9.
    new = retention(site(changed, m)[1])
    affected = (retention(c) != new).any(dim=1)[0]
    assert torch.equal(affected, torch.arange(16, device=h.device) == 7)
    _, c = site(h, m)
    _, mn = DeltaWrite.apply(h, m, torch.randn_like(h), c, False, False, False)
    dw, db = torch.autograd.grad(mn.float().square().sum(), (site.token_weight, site.write_bias))
    assert torch.all(dw[3].reshape(16, -1).norm(dim=-1) > 0)
    assert torch.all(db.abs() > 0)


def test_bias_initialization():
    site = BiasSite(1536, False).cuda()
    h = torch.randn(1, 19, 1536, device="cuda", dtype=torch.bfloat16)
    expected = torch.tensor([.2, .4, .6, .8], device=h.device).repeat_interleave(4)
    for _ in range(2):
        _, c = site(h, torch.zeros_like(h))
        torch.testing.assert_close(retention(c), expected.expand(1, 19, 16))
        assert not c[..., 4].count_nonzero()
        assert site.write_bias.requires_grad and not site.token_weight.count_nonzero()
        site.reset_parameters()
    assert not hasattr(BiasSite(1536, True), "write_bias")
