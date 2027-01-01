"""One full-width correction after G16 decay, including the terminal FFN."""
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
    g = torch.cat((mu, z[:, 16:33].sigmoid(), 2 * z[:, 33:].sigmoid()), -1)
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


def delta_errors(rows, kind):
    from nexttransformer.methods.velres_simple_g16_alpha_sum.kernels import SumBoundary

    torch.manual_seed(923 + torch.cuda.current_device())
    h, v, f = torch.randn(3, rows, 1536, device="cuda", dtype=torch.bfloat16)
    prev = torch.rand(rows, 34, device="cuda")
    prev[:, -1] *= 2
    v[:10] *= 1.e-5
    f[0].zero_()
    f[1:8] *= 1.e-4
    if kind == "initial":
        f = prev = None
        v.zero_()
    k = 16 if kind == "head" else 34
    w = torch.randn(k, 1536, device="cuda") * .05
    b = torch.randn(k, device="cuda") * .3
    s = torch.tensor([.03, -.2, .5, -.02], device="cuda")[:1 if k == 16 else 4]
    args = [t.requires_grad_() if t is not None else None for t in (h, v, f, prev, w, b, s)]
    actual = SumBoundary.apply(*args)
    ref = [t.detach().double().requires_grad_() if t is not None else None for t in args]
    x, m, force, c, weight, bias, scales = ref
    if force is not None:
        prior = c[:, 16:32].repeat_interleave(96, 1) * m
        step = c[:, 33:] * force
        pred = (prior * step).sum(1, True) / (step.square().sum(1, True) + 1.e-6)
        x = (x + step).bfloat16().double()
        m = (prior + c[:, 32:33] * (1 - pred) * step).bfloat16().double()
    soft = F.rms_norm(m, (1536,), eps=.05**2)
    gate_in = F.rms_norm(x, (1536,), eps=1.e-6) + soft
    copies = torch.tensor([16, 16, 1, 1] if k == 34 else [16], device="cuda")
    z = F.linear(gate_in, weight) * scales.repeat_interleave(copies) + bias
    mu = 2 * (z[:, :16] * .5).tanh()
    gates = mu if k == 16 else torch.cat((mu, z[:, 16:33].sigmoid(), 2 * z[:, 33:].sigmoid()), -1)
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
def test_global_delta_boundary(kind):
    delta_errors(257, kind)
