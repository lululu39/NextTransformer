"""Check the scalar delta update against normalized keys and a direct solve."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat.kernels import Write
from nexttransformer.methods.chordres_flat_aligned import AlignedSite
from nexttransformer.methods.chordres_flat_complement_delta import delta_write
from nexttransformer.methods.chordres_flat_complement_delta.kernels import DeltaWrite

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def oracle(h, m, force, controls):
    _, perp, par, beta, logit = controls.split(1, dim=-1)
    f = F.rms_norm(force, (h.size(-1),), eps=.05**2)
    length = m.square().sum(-1, True).clamp_min(1.e-12 * m.size(-1))
    parallel = m * ((m * f).sum(-1, True) / length)
    step = par * parallel + perp * (f - parallel)
    axis = F.normalize(h + step, dim=-1)
    u = step - axis * (axis * step).sum(-1, True)
    target = u.norm(dim=-1, keepdim=True)
    valid = target > 1.e-6 * step.norm(dim=-1, keepdim=True)
    key = torch.where(valid, F.normalize(u, dim=-1), 0.)
    prior = beta * m
    error = target - (prior * key).sum(-1, True)
    return h + step, prior + logit.sigmoid() * error * key


def test_optimum():
    torch.manual_seed(42)
    h, m, force = torch.randn(3, 17, 64, device="cuda", dtype=torch.float64).unbind()
    c = torch.randn(17, 5, device="cuda", dtype=torch.float64)
    c[:, 3].sigmoid_()
    hn, mn = delta_write(h, m, force, c)
    step, prior = hn - h, c[:, 3:4] * m
    unit = F.normalize(hn, dim=-1)
    u = step - unit * (unit * step).sum(-1, True)
    key = F.normalize(u, dim=-1)
    rho = c[:, 4:].exp()
    matrix = torch.eye(64, device=h.device, dtype=h.dtype) + (rho * key).unsqueeze(-1) * key.unsqueeze(-2)
    expected = torch.linalg.solve(matrix, (prior + rho * u).unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(mn, expected)
    torch.testing.assert_close(((mn - prior) * hn).sum(-1), torch.zeros_like(hn[:, 0]))


def test_prediction():
    # U alternates +/-1, h_next is all ones, and the retained memory
    # has an independent constant component of 0.5 that must be preserved.
    z = torch.ones(7, 1536, device="cuda", dtype=torch.bfloat16)
    z[:, ::2] = -1
    h = 1 - z
    prediction = z.new_tensor([1., 2., -1., 0., 0., 0., 0.])[:, None]
    m = 2 * prediction * z + 1
    c = torch.tensor([0., 1., 1., .5, 0.], device="cuda").repeat(len(z), 1)
    c[:, 1:3] *= (1. + .05**2)**.5
    c[3:5, 4] = c.new_tensor([-torch.inf, torch.inf])
    expected = .5 + z * z.new_tensor([1., 1.5, 0., 0., 1., 0., 0.])[:, None]
    z[5].zero_()
    h[6] = 2 * z[6]
    for write in (delta_write, DeltaWrite.apply):
        _, mn = write(h, m, z, c)
        assert torch.equal(mn, expected)


@pytest.mark.parametrize("width", [128, 1536])
def test_forward_backward(width):
    torch.manual_seed(109)
    h, m, z = [torch.randn(2, width, 69, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
               for _ in range(3)]
    m[:, :8].zero_()
    z[:, 4:16].zero_()
    h[:, 12:20].zero_()
    z[:, 20:24] *= 1.e-4
    c = torch.rand(2, 69, 5, device="cuda")
    c[:, 24:28, 4] = -30.
    c[:, 28:32, 4] = 30.
    inputs = tuple(x.requires_grad_() for x in (h, m, z, c))
    ref = tuple(x.detach().double().requires_grad_() for x in inputs)
    expected = oracle(*ref)
    seed = torch.randn_like(h), torch.randn_like(m)
    exact = torch.autograd.grad(expected, ref, tuple(v.double() for v in seed))
    for write in (delta_write, DeltaWrite.apply):
        got = write(*inputs)
        grads = torch.autograd.grad(got, inputs, seed)
        for a, b in zip(got + grads, expected + exact, strict=True):
            assert torch.isfinite(a).all()
            assert (a.double() - b).norm() < .01 * b.norm() + 1.e-6
        assert torch.equal(got[1][:, 4:20], (c[:, 4:20, 3:4] * m[:, 4:20]).bfloat16())
    base, _ = Write.apply(h, m, z, c[..., :3].contiguous())
    assert torch.equal(base, got[0])


def test_gate_gradients():
    torch.manual_seed(41)
    site = AlignedSite(1536, False).cuda()
    h, m, z = [torch.randn(2, 65, 1536, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    _, controls = site(h, m)
    assert torch.all(controls[..., 3] == .5) and torch.all(controls[..., 4] == 0.)
    with torch.no_grad():
        site.token_weight.normal_(std=.016)
        site.mix_scales.fill_(.09)
    _, c = site(h, m)
    _, mn = DeltaWrite.apply(h, m, z, c)
    params = site.token_weight, site.write_bias, site.mix_scales
    seed = torch.randn_like(mn)
    grads = torch.autograd.grad(mn, params, seed)
    x = F.rms_norm(h.float(), (1536,), eps=1.e-6)
    raw = F.linear(x, site.token_weight) * site.mix_scales[[0, 1, 1, 2, 2]]
    bias = raw[..., 3:] + site.write_bias
    gates = torch.cat((raw[..., :1], F.softplus(raw[..., 1:3] + site.steps),
                       bias[..., :1].sigmoid(), bias[..., 1:]), -1)
    _, ref = oracle(h.float(), m.float(), z.float(), gates)
    exact = torch.autograd.grad(ref, params, seed.float())
    assert torch.all(grads[0][3:].norm(dim=-1) > 0)
    for a, b in zip(grads, exact, strict=True):
        assert (a - b).norm() < .01 * b.norm() + 1.e-5
