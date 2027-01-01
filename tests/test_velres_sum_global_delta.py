"""Full-width and grouped Delta corrections after G16 decay, including the terminal FFN."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.velres_simple_g16 import reference_write
from nexttransformer.methods.velres_sum_global_delta import GlobalDeltaSite


def test_global_read_and_write():
    torch.manual_seed(29)
    site = GlobalDeltaSite(96, scalar_step=True).double()
    head = GlobalDeltaSite(96, readout=True).double()
    h, v, f = torch.randn(3, 5, 96, dtype=torch.double)
    _, gates = site(h, v)
    assert gates.shape == (5, 34) and head.token_weight.shape == (16, 96)
    assert not gates[:, :16].count_nonzero() and torch.all(gates[:, 16:33] == .5)
    torch.testing.assert_close(gates[:, 33], torch.full_like(gates[:, 33], .05))
    with torch.no_grad():
        site.token_weight.normal_()
        site.mix_scales.uniform_(-.4, .4)
    q, gates = site(h, v)
    x = F.rms_norm(h, (96,), eps=1.e-6)
    m = F.rms_norm(v, (96,), eps=.05**2)
    scale = site.mix_scales.repeat_interleave(torch.tensor([16, 16, 1, 1]))
    z = F.linear(x + m, site.token_weight) * scale + site.bias
    mu = 2 * (z[:, :16] / 2).tanh()
    g = torch.cat((mu, z[:, 16:-1].sigmoid(), 2 * z[:, -1:].sigmoid()), -1)
    torch.testing.assert_close(gates, g)
    torch.testing.assert_close(q, F.rms_norm(F.rms_norm(h, (96,), eps=0.) + mu.repeat_interleave(6, 1) * m,
                                             (96,), eps=0.))
    step = g[:, 33:] * f
    prior = v * g[:, 16:32].repeat_interleave(6, 1)
    # Equivalent rank-one form using a single key across all 16 groups.
    key = step / torch.sqrt(step.square().sum(-1, True) + 1.e-6)
    expected = prior + g[:, 32:33] * (step - key * (key * prior).sum(-1, True))
    torch.testing.assert_close(reference_write(h, v, f, gates), (h + step, expected))
    torch.testing.assert_close(reference_write(h, v, f * 0, gates), (h, prior))


def test_group_delta_preserves_gate_layout_and_corrects_locally():
    from nexttransformer.methods.velres_sum_group_delta import GroupDeltaSite
    from nexttransformer.methods.velres_simple_g16_alpha_sum import SumSite

    site = GroupDeltaSite(96, scalar_step=True).double()
    ref = SumSite(96, scalar_step=True).double()
    torch.testing.assert_close(site.state_dict(), ref.state_dict())
    h, v = torch.zeros(2, 1, 96, dtype=torch.double)
    v[:, :6] = .2
    u = torch.zeros_like(h)
    u[:, :12] = 1.
    _, gates = site(h, v)
    # The first two groups have projections 2 and 0. A global average
    # would cancel their errors. The grouped write must erase and add.
    y, m = site.write(h, v, u, gates)
    prior = .5 * v
    step = .05 * u
    a = step.unflatten(-1, (16, 6))
    key = a / (a.square().sum(-1, True) + 1.e-6).sqrt()
    proj = (key * prior.unflatten(-1, (16, 6))).sum(-1, True)
    expected = prior + .5 * (step - (proj * key).flatten(-2))
    torch.testing.assert_close((y, m), (h + step, expected))
    assert (m[:, :6] < prior[:, :6]).all() and (m[:, 6:12] > 0).all()
    torch.testing.assert_close(site.write(h, v, u * 0, gates), (h, prior))


def delta_errors(rows, kind, grouped=False):
    from nexttransformer.methods.velres_simple_g16_alpha_sum.kernels import SumBoundary

    torch.manual_seed(923 + torch.cuda.current_device())
    h, v, f = torch.randn(3, rows, 1536, device="cuda", dtype=torch.bfloat16)
    width = 49 if grouped else 34
    prev = torch.rand(rows, width, device="cuda")
    prev[:, -1] *= 2
    v[:10] *= 1.e-5
    f[0].zero_()
    f[1:8] *= 1.e-4
    if grouped:
        f[10:14, :96] = 0
    if kind == "initial":
        f = prev = None
        v.zero_()
    k = 16 if kind == "head" else width
    w = torch.randn(k, 1536, device="cuda") * .05
    b = torch.randn(k, device="cuda") * .3
    s = torch.tensor([.03, -.2, .5, -.02], device="cuda")[:1 if k == 16 else 4]
    args = [t.requires_grad_() if t is not None else None for t in (h, v, f, prev, w, b, s)]
    actual = SumBoundary.apply(*args, None, grouped)
    ref = [t.detach().double().requires_grad_() if t is not None else None for t in args]
    x, m, force, c, weight, bias, scales = ref
    if force is not None:
        prior = c[:, 16:32].repeat_interleave(96, 1) * m
        step = c[:, -1:] * force
        groups = 16 if grouped else 1
        z = step.view(rows, groups, -1)
        pred = (prior.view_as(z) * z).sum(-1) / (z.square().sum(-1) + 1.e-6)
        gain = c[:, 32:-1] * (1 - pred)
        x = (x + step).bfloat16().double()
        m = (prior + (gain[..., None] * z).flatten(1)).bfloat16().double()
    soft = F.rms_norm(m, (1536,), eps=.05**2)
    gate_in = F.rms_norm(x, (1536,), eps=1.e-6) + soft
    copies = torch.tensor([16] if k == 16 else [16, 16, k - 33, 1], device="cuda")
    z = F.linear(gate_in, weight) * scales.repeat_interleave(copies) + bias
    mu = 2 * (z[:, :16] * .5).tanh()
    gates = mu if k == 16 else torch.cat((mu, z[:, 16:-1].sigmoid(), 2 * z[:, -1:].sigmoid()), -1)
    q = F.rms_norm(F.rms_norm(x, (1536,), eps=0.) + mu.repeat_interleave(96, 1) * soft, (1536,), eps=0.)
    expected = (x.bfloat16(), m.bfloat16(), q.bfloat16(), gates)
    use = (2,) if k == 16 else (0, 1, 2, 3)
    seeds = [torch.randn_like(t) for t in actual]

    def gradients(out, params):
        return torch.autograd.grad([out[i] for i in use], [p for p in params if p is not None],
                                   [seeds[i].to(out[i]) for i in use])

    labels = ["h", "v", "q", "gates", "dh", "dv"]
    if f is not None:
        labels.extend(["dforce", "dprev"])
    labels.extend(["dw", "dbias", "dscales"])
    result = {}
    for label, a, b in zip(labels, (*actual, *gradients(actual, args)),
                          (*expected, *gradients(expected, ref)), strict=True):
        a, b = a.detach().double().flatten(), b.detach().double().flatten()
        rel = (a - b).norm() / b.norm().clamp_min(1.e-30)
        cos = F.cosine_similarity(a, b, dim=0) if b.count_nonzero() else a.new_tensor(1.)
        result[label] = (rel.item(), cos.item())
        assert rel < .01 and cos > .9999, (label, rel.item(), cos.item())
    return result


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 Triton")
@pytest.mark.parametrize("kind", ["initial", "middle", "head"])
@pytest.mark.parametrize("grouped", [False, True])
def test_delta_boundary(kind, grouped):
    delta_errors(257, kind, grouped)
