"""Unified velocity reads, compared with an explicit two-source softmax."""
import pytest
import torch
import torch.nn.functional as F

from nexttransformer.methods.memres_g16_momentum import FOUR_BAND, MomentumSite, reference_read


def unit(x):
    return x * x.square().mean(-1, keepdim=True).clamp_min(1e-12).rsqrt()


def oracle(h, v, w, b, tau=0., bounded=False):
    z = F.linear(h / (h.square().mean(-1, True) + 1e-6).sqrt(), w, b)
    logit = z[..., :1]
    p = torch.cat((torch.zeros_like(logit), logit), -1).softmax(-1)
    velocity = v / (v.square().mean(-1, True) + tau**2).sqrt() if tau else unit(v)
    value = p[..., :1] * unit(h) + p[..., 1:] * velocity
    q = unit(value if tau else torch.where(v.square().sum(-1, True) > 0, value, unit(h)))
    steps = 1 + torch.tanh(.5 * z[..., 1:3]) if bounded else F.softplus(z[..., 1:3])
    c = torch.cat((p[..., 1:], steps, z[..., 3:4].sigmoid(), z[..., 4:]), -1)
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
@pytest.mark.parametrize("tau,bounded", [(0., False), (.05, False), (.05, True)])
def test_softmax_read(k, cuda, tau, bounded, rows=257, width=1536):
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
    expected = oracle(*ref, tau=tau, bounded=bounded)
    read = reference_read
    if cuda:
        from nexttransformer.methods.memres_g16_momentum.kernels import Read
        read = Read.apply
    actual = read(*args, False, False, True, tau, bounded)
    seeds = tuple(torch.randn_like(out) for out in actual)
    deriv = torch.autograd.grad(actual, args, seeds)
    target = torch.autograd.grad(expected, ref, tuple(g.double() for g in seeds))
    assert bool(deriv[1][0].count_nonzero()) == bool(tau)
    if tau:
        torch.testing.assert_close(deriv[1][0].double(), target[1][0], rtol=.005, atol=1.e-5)
    for a, b in zip((*actual, *deriv), (*expected, *target), strict=True):
        if cuda:
            x, y = a.double().flatten(), b.flatten()
            assert (x - y).norm() / y.norm() < .01
            assert F.cosine_similarity(x, y, dim=0) > .9999
        else:
            torch.testing.assert_close(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton velocity read and write")
@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("tau,bounded", [(0., False), (.05, False), (.05, True)])
def test_softmax_fused_step(last, tau, bounded, rows=257):
    from nexttransformer.methods.memres_g16_momentum.kernels import Write
    torch.manual_seed(37)
    site = MomentumSite(1536, () if last else FOUR_BAND, readout=last, softmax_read=True,
                        velocity_tau=tau, bounded_steps=bounded).cuda()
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

def test_soft_velocity_limits_empty_state_gradients():
    from nexttransformer.methods.velres_soft_v import SoftVelocityVelRes
    from nexttransformer.methods.chordres_update_soft_force import FORCE_TAU

    assert SoftVelocityVelRes.velocity_tau == FORCE_TAU == .05
    site = MomentumSite(64, readout=True, softmax_read=True, velocity_tau=FORCE_TAU).double()
    h = torch.ones(4, 64, dtype=torch.double)
    v = torch.zeros_like(h, requires_grad=True)
    direction = torch.tensor([1., -1.] * 32, dtype=h.dtype).expand_as(h)
    for q in (site(h, v)[0], site.terminal_read(h, v)):
        torch.testing.assert_close(q, h)
        (dv,) = torch.autograd.grad(q, v, direction)
        torch.testing.assert_close(dv, direction / FORCE_TAU)
    small = direction * 1e-4
    expected = unit(h + small / (small.square().mean(-1, True) + FORCE_TAU**2).sqrt())
    torch.testing.assert_close(site(h, small)[0], expected)
    torch.testing.assert_close(site.terminal_read(h, small), expected)


def test_bounded_displacement():
    from nexttransformer.methods.memres_g16_momentum import reference_write
    from nexttransformer.models.config import debug_config
    from nexttransformer.models.lm import build_model

    model = build_model(debug_config("velres_bounded", width=64), seed=42)
    h, v, f = torch.randn(3, 19, 64)
    v[0].zero_()
    for site in model.residual_maps:
        assert site.bounded_steps and site.velocity_tau == .05 and site.softmax_read
        _, c = site(h, v)
        torch.testing.assert_close(c[:, 1:3], torch.full_like(c[:, 1:3], .05))
        deriv, = torch.autograd.grad(c[:, 1:3].mean(0).sum(), site.steps)
        torch.testing.assert_close(deriv, torch.full_like(deriv, .04875))
        with torch.no_grad():
            site.steps.copy_(torch.tensor([-100., 100.]))
            site.token_weight[1:3].normal_(std=1.)
        _, c = site(h, v)
        assert torch.isfinite(c).all() and (c[:, 1:3] >= 0).all() and (c[:, 1:3] <= 2).all()
        position, _ = reference_write(h, v, f, c, site.eta_first)
        assert ((position - h).norm(dim=-1) <= 2 * f.norm(dim=-1) + 1e-5).all()
