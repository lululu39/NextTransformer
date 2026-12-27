"""Fixed VelRes retention removes only the direct carry and its learned gates."""
import pytest
import torch
import torch.nn.functional as F

from nexttransformer.methods.memres_g16_momentum import MomentumSite, reference_write


@pytest.mark.parametrize("beta", [1, 0])
@pytest.mark.parametrize("cuda", [False, True])
def test_fixed_write(beta, cuda, rows=257):
    if cuda and not torch.cuda.is_available():
        pytest.skip("Triton BF16")
    device = "cuda" if cuda else "cpu"
    dtype = torch.bfloat16 if cuda else torch.float64
    torch.manual_seed(42)
    h, v, f = torch.randn(3, rows, 1536, device=device, dtype=dtype)
    v[0].zero_()
    c = torch.rand(rows, 4, device=device, dtype=torch.float32 if cuda else dtype)
    args = [a.requires_grad_() for a in (h, v, f, c)]
    ref = [a.detach().double().requires_grad_() for a in args]
    x, m, force, controls = ref
    proj = (force * m).sum(-1, True) / m.square().sum(-1, True).clamp_min(1e-12 * m.size(-1))
    parallel = proj * m
    delta = controls[:, 1:2] * (force - parallel) + controls[:, 2:3] * parallel
    expected = x + delta, beta * m + controls[:, 3:] * delta
    write = reference_write
    if cuda:
        from nexttransformer.methods.memres_g16_momentum.kernels import Write
        write = Write.apply
    out = write(*args, True, beta)
    seeds = [torch.randn_like(a) for a in out]
    grads = torch.autograd.grad(out, args, seeds)
    reference_grads = torch.autograd.grad(expected, ref, [a.double() for a in seeds])
    for a, b in zip((*out, *grads), (*expected, *reference_grads), strict=True):
        if cuda:
            a, b = a.double().flatten(), b.flatten()
            assert (a - b).norm() < .01 * b.norm()
            assert F.cosine_similarity(a, b, dim=0) > .9999
        else:
            torch.testing.assert_close(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton BF16")
@pytest.mark.parametrize("beta", [1, 0])
def test_fixed_step(beta, rows=257):
    from nexttransformer.methods.memres_g16_momentum.kernels import Write
    torch.manual_seed(42)
    site = MomentumSite(1536, fixed_beta=beta, velocity_tau=.05, bounded_steps=True, signed_read=True).cuda()
    h, v, f = [torch.randn(rows, 1536, device="cuda", dtype=torch.bfloat16,
                           requires_grad=True) for _ in range(3)]
    with torch.no_grad():
        site.token_weight.normal_(std=.7)
        site.steps[1].add_(.5)
        v[0].zero_()
    seeds = torch.randn_like(h), torch.randn_like(v)
    inputs = (h, v, f, *site.parameters())
    y = site.step(h, v, torch.mul, f)
    q, c = site(h, v)
    assert c.size(-1) == 4 and c[:, 3].std() > 0
    expected = Write.apply(h, v, q * f, c, True, beta)
    for a, b in zip((*y, *torch.autograd.grad(y, inputs, seeds)),
                    (*expected, *torch.autograd.grad(expected, inputs, seeds)), strict=True):
        assert torch.isfinite(a).all() and torch.equal(a, b)
