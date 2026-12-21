"""The single read normalizes the FP32 lookahead once, including the last FFN."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat.kernels import Read
from nexttransformer.methods.chordres_flat_delta_group16 import GroupSite
from nexttransformer.methods.chordres_flat_delta_group16.kernels import GroupRead
from nexttransformer.methods.chordres_flat_group16_single_norm import SingleNormSite

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def oracle(h, memory, weight, bias):
    # Compute the controls independently from the normalized position.
    z = F.linear(F.rms_norm(h, (h.size(-1),), eps=1.e-6), weight, bias)
    controls = [z[..., :1], F.softplus(z[..., 1:3])]
    if weight.size(0) > 3:
        controls.extend((z[..., 3:4].sigmoid(), z[..., 4:]))
    raw = h + z[..., :1] * memory
    q = raw / raw.square().mean(-1, keepdim=True).clamp_min(1.e-12).sqrt()
    return q, torch.cat(controls, -1)


def compare(width, terminal):
    count = 3 if terminal else 20
    read = Read if terminal else GroupRead
    h, m = [torch.randn(2, width, 193, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
            for _ in range(2)]
    m[:, :6].zero_()
    h[:, 6:13] *= 25.
    w = torch.randn(count, width, device="cuda") * .02
    bias = torch.randn(count, device="cuda")
    inputs = tuple(v.requires_grad_() for v in (h, m, w, bias))
    ref = tuple(v.detach().double().requires_grad_() for v in inputs)
    out = read.apply(*inputs, True)
    baseline = read.apply(*inputs)
    assert torch.equal(out[1], baseline[1])
    target = oracle(*ref)
    seeds = tuple(torch.randn_like(x) for x in out)
    grads = torch.autograd.grad(out, inputs, seeds)
    exact = torch.autograd.grad(target, ref, tuple(x.double() for x in seeds))
    stats = []
    for i, (a, b) in enumerate(zip(out + grads, target + exact, strict=True)):
        a, b = a.detach().double(), b.detach()
        rel = float((a - b).norm() / b.norm().clamp_min(1.e-12))
        cos = float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0))
        assert rel < .01 and cos > .9999, (i, rel, cos)
        stats.append((i, rel, cos))
    assert torch.all(grads[2].norm(dim=-1) > 0)
    return stats


@pytest.mark.parametrize("terminal", [False, True])
@pytest.mark.parametrize("width", [128, 1536])
def test_read_gradient(width, terminal):
    torch.manual_seed(93)
    compare(width, terminal)


@pytest.mark.parametrize("terminal", [False, True])
def test_one_normalization(terminal):
    # A very small input distinguishes the two paths even after BF16 rounding.
    site = SingleNormSite(1536, terminal).cuda()
    parent = GroupSite(1536, terminal).cuda()
    parent.load_state_dict(site.state_dict(), strict=True)
    h = torch.full((3, 1536), 1.e-8, device="cuda", dtype=torch.bfloat16)
    h[0].zero_()
    h[2].normal_()
    m = torch.zeros_like(h)
    single, gates = site(h, m)
    double, original = parent(h, m)
    assert torch.equal(gates, original)
    assert not single[0].count_nonzero()
    assert single[1].float().mean() < .011 and double[1].float().mean() > .9
    expected = site.double()(h.double(), m.double())[0]
    torch.testing.assert_close(single.float(), expected.float(), atol=1.e-6, rtol=.005)
