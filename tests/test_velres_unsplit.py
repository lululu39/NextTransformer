"""One learned gain per token, keeping the signed read and the original write rate."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.memres_g16_momentum import FOUR_BAND, MomentumSite, reference_write


def make_site(kind):
    return MomentumSite(1536, FOUR_BAND if kind == 'g16' else (), fixed_beta=1 if kind == 'beta1' else None,
                        unsplit=True, readout=kind == 'last', signed_read=True, velocity_tau=.05, bounded_steps=True)


def oracle(h, v, f, c, kind):
    u = c[:, 1:2] * f
    if kind == 'last':
        return (h + u,)
    if kind == 'beta1':
        return h + u, v + c[:, 2:3] * u
    beta = torch.cat((c[:, 2:3], c[:, 4:].sigmoid()), -1).repeat_interleave(96, -1)
    return h + u, beta * v + c[:, 3:4].sigmoid() * u


@pytest.mark.parametrize("kind", ["beta1", "g16", "last"])
def test_single_gain(kind):
    layer = make_site(kind).double()
    assert layer.steps.shape == (1,) and layer.write_start == 2
    h, v, f = torch.randn(3, 15, 1536, dtype=torch.float64)
    with torch.no_grad():
        layer.token_weight[1].normal_(std=.3)
    _, c = layer(h, v)
    assert c[:, 1].std() > 0
    torch.testing.assert_close(layer(h, -v)[1], c)
    actual = layer.step(h, v, lambda q: f)
    expected = oracle(h, v, f, c, kind)
    if kind == 'last':
        torch.testing.assert_close(actual[0], layer.terminal_read(expected[0], v))
        assert actual[1] is None
    else:
        torch.testing.assert_close(actual, expected)


def write_errors(kind, rows):
    from nexttransformer.methods.memres_g16_momentum.kernels import Write
    torch.manual_seed(42)
    h, v, f = torch.randn(3, rows, 1536, device='cuda', dtype=torch.bfloat16)
    v[0].zero_()
    k = {'beta1': 3, 'g16': 19, 'last': 2}[kind]
    c = torch.randn(rows, k, device='cuda')
    c[:, 1] = 2 * c[:, 1].sigmoid()
    if k > 2:
        c[:, 2] = c[:, 2].sigmoid()
    inputs = [a.requires_grad_() for a in (h, v, f, c)]
    ref = [a.detach().double().requires_grad_() for a in inputs]
    expected = oracle(*ref, kind)
    args = kind != 'g16', 1 if kind == 'beta1' else None, 1., 2
    actual = Write.apply(*inputs, *args)[:len(expected)]
    seeds = [torch.randn_like(a) for a in actual]
    grad = torch.autograd.grad(actual, inputs, seeds)
    target = torch.autograd.grad(expected, ref, [g.double() for g in seeds], allow_unused=True)
    control = reference_write(*ref, *args)
    torch.testing.assert_close(control[:len(expected)], expected)
    for x, y in zip((*actual, *grad), (*expected, *target), strict=True):
        if y is None:
            assert not x.count_nonzero()
            continue
        x, y = x.double().flatten(), y.flatten()
        yield (x - y).norm() / y.norm(), F.cosine_similarity(x, y, dim=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton BF16")
@pytest.mark.parametrize('kind', ['beta1', 'g16', 'last'])
def test_unsplit_kernel(kind, rows=257):
    from nexttransformer.methods.memres_g16_momentum.kernels import Write
    for err, cosine in write_errors(kind, rows):
        assert err < .01 and cosine > .9999
    s = make_site(kind).cuda()
    with torch.no_grad():
        s.token_weight.normal_(std=.7)
    h, v, f = [x.requires_grad_() for x in torch.randn(3, rows, 1536, dtype=torch.bfloat16, device='cuda')]
    actual = s.step(h, v, torch.mul, f)
    q, controls = s(h, v)
    raw = F.linear(h.double() * (h.double().square().mean(-1, True) + 1e-6).rsqrt(),
                   s.token_weight[:controls.size(-1)].double())
    torch.testing.assert_close(controls[:, 1].double(),
                               2 * torch.sigmoid(raw[:, 1] * s.mix_scales[1] + s.steps[0]), atol=2e-6, rtol=1e-5)
    y, m = Write.apply(h, v, q * f, controls, s.eta_first, s.fixed_beta, 1., 2)
    if kind == 'last':
        expected = (s.terminal_read(y, v),)
        actual = actual[:1]
    else:
        expected = y, m
        z = raw[:, 2:] * s.mix_scales[-1] + s.write_bias
        torch.testing.assert_close(controls[:, 2].double(), z[:, 0].sigmoid(), atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(controls[:, 3:].double(), z[:, 1:], atol=2e-6, rtol=1e-5)
    inputs = (h, v, f, *s.parameters())
    seeds = [torch.randn_like(a) for a in actual]
    for a, b in zip((*actual, *torch.autograd.grad(actual, inputs, seeds)),
                    (*expected, *torch.autograd.grad(expected, inputs, seeds)), strict=True):
        assert a.isfinite().all() and torch.equal(a, b)
