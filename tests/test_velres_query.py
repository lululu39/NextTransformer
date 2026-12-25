"""Compare the shared-query read to literal two-way attention and check the write anchor."""
import torch
import pytest

from nexttransformer.methods.memres_g16_momentum import FOUR_BAND, MomentumSite, reference_read


def unit(x, tau=0.):
    return x * (x.square().mean(-1, keepdim=True) + tau**2).clamp_min(1e-12).rsqrt()


def oracle(h, v, w, b):
    x, y = unit(h), unit(v, .05)
    scores = torch.stack(((x * w[0]).sum(-1), (y * w[0]).sum(-1) + b[0]), -1)
    p = scores.softmax(-1)
    out = unit(p[..., :1] * x + p[..., 1:] * y)
    z = (h @ w.T) * (h.square().mean(-1, True) + 1.e-6).rsqrt() + b
    controls = torch.cat((p[..., 1:], 2 * z[..., 1:3].sigmoid(), z[..., 3:4].sigmoid(), z[..., 4:]), -1)
    return out, controls


@pytest.mark.parametrize("k", [1, 3, 20])
@pytest.mark.parametrize("cuda", [False, True])
def test_two_scores(k, cuda, rows=257, width=1536):
    if cuda and not torch.cuda.is_available():
        pytest.skip("CUDA BF16")
    torch.manual_seed(37)
    device, dtype = ("cuda", torch.bfloat16) if cuda else ("cpu", torch.float64)
    h, v = torch.randn(2, rows, width, device=device, dtype=dtype)
    v[0].zero_()
    v[1:5] *= 1.e-4
    v[5:10] *= 15
    w = torch.randn(k, width, device=device) * .014
    b = torch.randn(k, device=device) * .3
    b[0] = -2.1972246
    if not cuda:
        w, b = w.double(), b.double()
    args = [a.requires_grad_() for a in (h, v, w, b)]
    ref = [a.detach().double().requires_grad_() for a in args]
    expected = oracle(*ref)
    read = reference_read
    if cuda:
        from nexttransformer.methods.memres_g16_momentum.fused_backward import ReadForWrite
        read = ReadForWrite.apply
    output = read(*args, k < 20, False, True, .05, True, True)[:2]
    seeds = [torch.randn_like(a) for a in output]
    deriv = torch.autograd.grad(output, args, seeds)
    target = torch.autograd.grad(expected, ref, tuple(a.double() for a in seeds))
    for actual, truth in zip((*output, *deriv, deriv[2][0]), (*expected, *target, target[2][0]), strict=True):
        if cuda:
            x, y = actual.double().flatten(), truth.flatten()
            assert (x - y).norm() / y.norm() < .01
            assert torch.nn.functional.cosine_similarity(x, y, dim=0) > .9999
        else:
            torch.testing.assert_close(actual, truth)


def test_only_query_changes():
    from nexttransformer.models.config import debug_config
    from nexttransformer.models.lm import build_model
    model = build_model(debug_config("velres_query", width=64), seed=42)
    old = build_model(debug_config("velres_h90", width=64), seed=42)
    h, v = torch.randn(2, 13, 64)
    for site, control in zip(model.residual_maps, old.residual_maps, strict=True):
        assert site.query_read and not control.query_read
        assert not site.token_weight[0].count_nonzero()
        torch.testing.assert_close(site(h, v), control(h, v))
        with torch.no_grad():
            site.token_weight[0].normal_(std=.1)
        q, c = site(h, v)
        want, coeff = oracle(h, v, site.token_weight[:1], site.mu)
        torch.testing.assert_close(q, want)
        torch.testing.assert_close(c[..., :1], coeff)
        _, other = site(h, -v)
        assert not torch.allclose(c[..., 0], other[..., 0])
        torch.testing.assert_close(c[..., 1:], other[..., 1:])
        if site.rates:
            position, _ = site.step(h, v, torch.zeros_like)
            assert torch.equal(position, h)
    with torch.no_grad():
        site.token_weight[3].normal_(std=.1)
    f = torch.randn_like(h)
    position = h + .05 * f
    want, _ = oracle(position, v, site.token_weight[3:], site.gamma_bias)
    torch.testing.assert_close(site.step(h, v, lambda _: f)[0], want)
