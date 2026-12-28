"""Independent checks of the read, both paths of the update, and their gradients."""
import pytest
import torch
import torch.nn.functional as F

from nexttransformer.methods.memres_g16_momentum import FOUR_BAND
from nexttransformer.methods.velres_dual_g16 import DualSite


def site(width=1536):
    return DualSite(width, FOUR_BAND, velocity_tau=.05, bounded_steps=True, signed_read=True)


def test_independent_gates():
    m = site(96)
    h, v = torch.randn(2, 5, 96), torch.randn(2, 5, 96)
    _, c = m(h, v)
    beta, alpha = c[..., 3:].chunk(2, -1)
    target = torch.tensor(FOUR_BAND).expand_as(beta)
    torch.testing.assert_close(beta, target)
    torch.testing.assert_close(alpha, (1 - target.square()).sqrt())
    assert not m.token_weight.count_nonzero()
    with torch.no_grad():
        m.token_weight[19, -1] = 40.
        _, changed = m(h, v)
    assert torch.equal(c[..., :19], changed[..., :19])
    assert not torch.equal(alpha[..., 0], changed[..., 19])
    assert torch.equal(alpha[..., 1:], changed[..., 20:])


def oracle(h, v, f, mu, steps, w, scale, bias):
    def unit(a, eps=0.):
        return a * (a.square().mean(-1, True) + eps).clamp_min(1e-12).rsqrt()

    z = F.linear(unit(h, 1.e-6), w)
    read = 2 * torch.tanh((z[..., :1] * scale[0] + mu) / 2)
    q = unit(unit(h) + read * unit(v, .05**2)).bfloat16()
    gains = 2 * (z[..., 1:3] * scale[1] + steps).sigmoid()
    beta = (z[..., 3:19] * scale[2] + bias[:16]).sigmoid()
    alpha = (z[..., 19:] * scale[3] + bias[16:]).sigmoid()
    force = (q * f.bfloat16()).double()
    along = v * ((force * v).mean(-1, True) / v.square().mean(-1, True).clamp_min(1.e-12))
    u = gains[..., :1] * (force - along) + gains[..., 1:] * along
    velocity = beta.repeat_interleave(96, -1) * v + alpha.repeat_interleave(96, -1) * u
    return (h + u).bfloat16(), velocity.bfloat16()


def _cuda_errors(rows):
    torch.manual_seed(421 + torch.cuda.current_device())
    m = site().cuda()
    x = torch.randn(3, rows, 1536, device="cuda", dtype=torch.bfloat16)
    x[1, 0].zero_()
    x[1, 1:17] *= 1.e-4
    x[1, 17:32] *= 8.
    with torch.no_grad():
        m.mu.fill_(-.4)
        m.steps[1].add_(1.1)
        m.mix_scales.copy_(torch.tensor([.03, .02, .04, -.017], device="cuda"))
        m.token_weight.normal_(std=.42)
    h, v, f = (a.requires_grad_() for a in x.unbind())
    inputs = (h, v, f, *m.parameters())
    ref = [a.detach().double().requires_grad_() for a in inputs]
    expected = oracle(*ref)
    actual = m.step(h, v, torch.mul, f)
    seeds = tuple(torch.randn_like(t) for t in actual)
    gradients = torch.autograd.grad(actual, inputs, seeds)
    baseline = torch.autograd.grad(expected, ref, seeds)
    stats = {}
    names = ("h_next", "v_next", "h", "v", "branch", *dict(m.named_parameters()))
    for name, y, z in zip(names, actual + gradients, expected + baseline, strict=True):
        a, b = y.float().flatten(), z.float().flatten()
        err = ((a - b).norm() / b.norm()).item()
        cosine = F.cosine_similarity(a, b, dim=0).item()
        stats[name] = (err, cosine)
        assert err < .01 and cosine > .9999, (name, stats)
    return stats


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 Triton")
def test_cuda():
    _cuda_errors(257)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 Triton")
def test_cross_layer_fusion(rows=257):
    torch.manual_seed(710 + torch.cuda.current_device())
    sites = [site().cuda() for _ in range(3)]
    with torch.no_grad():
        for m in sites:
            m.mu.fill_(-.35)
            m.token_weight.normal_(std=.3)
            m.steps[1].add_(.4)
    h, v, f = [torch.randn(rows, 1536, device="cuda", dtype=torch.bfloat16,
                          requires_grad=True) for _ in range(3)]
    seeds = torch.randn_like(h), torch.randn_like(v)

    def run(fuse):
        y, u = h, v
        for i, m in enumerate(sites):
            following = sites[i+1] if fuse and i+1 < len(sites) else None
            y, u = m.step(y, u, torch.mul, f, next_site=following)
        args = h, v, f, *(p for m in sites for p in m.parameters())
        return y, u, *torch.autograd.grad((y, u), args, seeds)

    for actual, separate in zip(run(True), run(False), strict=True):
        assert torch.isfinite(actual).all() and torch.equal(actual, separate)
