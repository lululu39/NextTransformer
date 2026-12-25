"""Signed velocity reads in sublayers and after the final position update."""
import pytest
import torch
import torch.nn.functional as F

from nexttransformer.methods.memres_g16_momentum import FOUR_BAND, MomentumSite, reference_read


def unit(x):
    return x * x.square().mean(-1, keepdim=True).clamp_min(1e-12).rsqrt()


def oracle(h, v, w, b):
    normalized = h / (h.square().mean(-1, True) + 1e-6).sqrt()
    z = F.linear(normalized, w, b)
    mu = 2 * torch.tanh(.5 * z[..., :1])
    value = v / (v.square().mean(-1, True) + .05**2).sqrt()
    c = torch.cat((mu, 2 * z[..., 1:3].sigmoid(), z[..., 3:4].sigmoid(), z[..., 4:]), -1)
    return unit(unit(h) + mu * value), c


@pytest.mark.parametrize("k", [1, 3, 20])
@pytest.mark.parametrize("cuda", [False, True])
def test_signed_gradients(k, cuda, rows=257):
    if cuda and not torch.cuda.is_available():
        pytest.skip("Triton BF16")
    dev, dtype = ("cuda", torch.bfloat16) if cuda else ("cpu", torch.float64)
    torch.manual_seed(42)
    h, v = torch.randn(2, rows, 1536, device=dev, dtype=dtype)
    v[0].zero_()
    v[1:8] *= 1e-4
    v[8:15] *= 30.
    w = torch.randn(k, 1536, device=dev) * .02
    b = torch.randn(k, device=dev) * .2
    if not cuda:
        w, b = w.double(), b.double()
    args = [a.requires_grad_() for a in (h, v, w, b)]
    ref = [a.detach().double().requires_grad_() for a in args]
    expected = oracle(*ref)
    read = reference_read
    if cuda:
        from nexttransformer.methods.memres_g16_momentum.kernels import Read
        read = Read.apply
    out = read(*args, k < 20, False, False, .05, True, False, True)
    assert out[1][:, 0].min() < 0 < out[1][:, 0].max() <= 2
    seeds = [torch.randn_like(x) for x in out]
    grads = torch.autograd.grad(out, args, seeds)
    goal = torch.autograd.grad(expected, ref, [a.double() for a in seeds])
    for x, y in zip((*out, *grads, grads[2][0]), (*expected, *goal, goal[2][0]), strict=True):
        if cuda:
            x, y = x.double().flatten(), y.flatten()
            assert (x - y).norm() / y.norm() < .01
            assert F.cosine_similarity(x, y, dim=0) > .9999
        else:
            torch.testing.assert_close(x, y)


def test_signed_initialization_and_post_write_read():
    from nexttransformer.models.config import debug_config
    from nexttransformer.models.lm import build_model

    torch.manual_seed(37)
    h, v, f = torch.randn(3, 11, 64)
    model = build_model(debug_config("velres_signed", width=64), seed=42)
    for s in model.residual_maps:
        assert s.signed_read and not s.softmax_read and not s.query_read
        q, c = s(h, v)
        torch.testing.assert_close(q, unit(h))
        assert not c[:, 0].count_nonzero()
        torch.testing.assert_close(c[:, 1:3], torch.full_like(c[:, 1:3], .05))
        slope, = torch.autograd.grad(c[:, 0].mean(), s.mu)
        torch.testing.assert_close(slope, torch.ones_like(slope))
        with torch.no_grad():
            s.mu.fill_(-100.)
        torch.testing.assert_close(s(h, v)[1][:, 0], torch.full_like(c[:, 0], -2.))
    last = model.residual_maps[-1]
    torch.testing.assert_close(last.terminal_read(h, v), unit(h))
    with torch.no_grad():
        last.token_weight[3].normal_()
        last.gamma_bias.fill_(.7)
    post = h + .05 * f
    expected, _ = oracle(post, v, last.token_weight[3:] * last.mix_scales[2:], last.gamma_bias)
    actual, _ = last.step(h, v, lambda x: f)
    torch.testing.assert_close(actual, expected)
    assert not torch.allclose(actual, last.terminal_read(h, v))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton BF16")
@pytest.mark.parametrize("last", [False, True])
def test_signed_fused_step(last, rows=257):
    from nexttransformer.methods.memres_g16_momentum.kernels import Write
    torch.manual_seed(37)
    site = MomentumSite(1536, () if last else FOUR_BAND, readout=last, velocity_tau=.05,
                        bounded_steps=True, signed_read=True).cuda()
    h, v, f = [torch.randn(rows, 1536, device="cuda", dtype=torch.bfloat16,
                           requires_grad=True) for _ in range(3)]
    with torch.no_grad():
        site.token_weight.normal_(std=.7)
        site.mu.fill_(-.35)
        site.steps[1].add_(.5)
        v[0].zero_()
    seeds = torch.randn_like(h), torch.randn_like(v)

    def run(fused):
        if fused:
            y, m = site.step(h, v, torch.mul, f)
        else:
            q, c = site(h, v)
            y, m = Write.apply(h, v, q * f, c, site.eta_first)
            if last:
                y = site.terminal_read(y, v)
        outputs = (y,) if last else (y, m)
        grads = torch.autograd.grad(outputs, (h, v, f, *site.parameters()), seeds[:len(outputs)])
        return (*outputs, *grads)

    for a, b in zip(run(True), run(False), strict=True):
        assert a.isfinite().all() and torch.equal(a, b)
