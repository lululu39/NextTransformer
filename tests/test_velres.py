"""Unified velocity reads, compared with an explicit two-source softmax."""
import pytest
import torch
import torch.nn.functional as F

from nexttransformer.methods.memres_g16_momentum import FOUR_BAND, MomentumSite, reference_read


def unit(x):
    return x * x.square().mean(-1, keepdim=True).clamp_min(1e-12).rsqrt()


def oracle(h, v, w, b):
    z = F.linear(h / (h.square().mean(-1, True) + 1e-6).sqrt(), w, b)
    logit = z[..., :1]
    p = torch.cat((torch.zeros_like(logit), logit), -1).softmax(-1)
    value = p[..., :1] * unit(h) + p[..., 1:] * unit(v)
    q = unit(torch.where(v.square().sum(-1, True) > 0, value, unit(h)))
    c = torch.cat((p[..., 1:], F.softplus(z[..., 1:3]), z[..., 3:4].sigmoid(), z[..., 4:]), -1)
    return q, c


def test_post_write_read_and_initialization():
    torch.manual_seed(19)
    site = MomentumSite(64, readout=True, softmax_read=True).double()
    h, v, f = torch.randn(3, 2, 11, 64, dtype=torch.double)
    q, c = site(h, v)
    assert c.shape[-1] == 3 and torch.all(c[..., 0] == .5)
    torch.testing.assert_close(q, unit(unit(h) + unit(v)))
    torch.testing.assert_close(site.terminal_read(h, v), q)
    torch.testing.assert_close(site.terminal_read(h, torch.zeros_like(v)), unit(h))
    with torch.no_grad():
        site.token_weight[3].normal_(std=2.)
        site.gamma_bias.fill_(-.4)
    position = h + .05 * f
    w = site.token_weight[3:] * site.mix_scales[2:]
    expected, _ = oracle(position, v, w, site.gamma_bias)
    y, state = site.step(h, v, lambda _: f)
    assert state is None and not torch.allclose(expected, site.terminal_read(h, v))
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close(y, site.terminal_read(position, 8 * v))


@pytest.mark.parametrize("k", [1, 3, 20])
@pytest.mark.parametrize("cuda", [False, True])
def test_softmax_read(k, cuda, rows=257, width=1536):
    if cuda and not torch.cuda.is_available():
        pytest.skip("Triton read needs CUDA")
    torch.manual_seed(42)
    device, dtype = ("cuda", torch.bfloat16) if cuda else ("cpu", torch.float64)
    h, v = torch.randn(2, rows, width, device=device, dtype=dtype)
    v[0].zero_()
    v[1:4] *= 1e-4
    v[4:9] *= 32.
    w = torch.randn(k, width, device=device) * .012
    b = torch.randn(k, device=device) * .5
    if not cuda:
        w, b = w.double(), b.double()
    args = [x.requires_grad_() for x in (h, v, w, b)]
    ref = [a.detach().double().requires_grad_() for a in args]
    expected = oracle(*ref)
    read = reference_read
    if cuda:
        from nexttransformer.methods.memres_g16_momentum.kernels import Read
        read = Read.apply
    actual = read(*args, False, False, True)
    seeds = tuple(torch.randn_like(out) for out in actual)
    deriv = torch.autograd.grad(actual, args, seeds)
    target = torch.autograd.grad(expected, ref, tuple(g.double() for g in seeds))
    assert not deriv[1][0].count_nonzero()
    for a, b in zip((*actual, *deriv), (*expected, *target), strict=True):
        if cuda:
            x, y = a.double().flatten(), b.flatten()
            assert (x - y).norm() / y.norm() < .01
            assert F.cosine_similarity(x, y, dim=0) > .9999
        else:
            torch.testing.assert_close(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton velocity read and write")
@pytest.mark.parametrize("last", [False, True])
def test_softmax_fused_step(last, rows=257):
    from nexttransformer.methods.memres_g16_momentum.kernels import Write
    torch.manual_seed(37)
    site = MomentumSite(1536, () if last else FOUR_BAND, readout=last, softmax_read=True).cuda()
    h, v, f = [torch.randn(rows, 1536, device="cuda", dtype=torch.bfloat16,
                           requires_grad=True) for _ in range(3)]
    with torch.no_grad():
        site.token_weight.normal_(std=.3)
        site.mu.fill_(-.15)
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

    for fused, split in zip(run(True), run(False), strict=True):
        assert fused.isfinite().all() and torch.equal(fused, split)
