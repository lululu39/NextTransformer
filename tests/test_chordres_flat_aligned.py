"""Flat-Aligned checks for the local optimum and the end-to-end gradient."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat.kernels import Write
from nexttransformer.methods.chordres_flat_aligned import AlignedSite, aligned_write
from nexttransformer.methods.chordres_flat_aligned.kernels import AlignedWrite

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def oracle(h, m, force, controls, q):
    """Combine the two components of the local optimum independently."""
    _, perp, par, beta, logit = controls.split(1, dim=-1)
    f = F.rms_norm(force, (h.size(-1),), eps=.05**2)
    length = m.square().sum(-1, True).clamp_min(1.e-12 * m.size(-1))
    parallel = m * ((m * f).sum(-1, True) / length)
    step = par * parallel + perp * (f - parallel)
    axis = F.normalize(q, dim=-1)
    prior = beta * m
    aligned = axis * (axis * prior).sum(-1, True)
    available = step - axis * (axis * step).sum(-1, True)
    return h + step, aligned + torch.lerp(prior - aligned, available, logit.sigmoid())


def test_optimum():
    torch.manual_seed(42)
    h, m, force, q = torch.randn(4, 17, 64, device="cuda", dtype=torch.float64).unbind()
    c = torch.randn(17, 5, device="cuda", dtype=torch.float64)
    c[:, 3].sigmoid_()
    q[0].zero_()
    hn, mn = aligned_write(h, m, force, c, q)
    # Solve the full normal equations at a small width, including the zero read.
    unit = F.normalize(q, dim=-1)
    eye = torch.eye(64, device=q.device, dtype=q.dtype)
    projector = eye - unit.unsqueeze(-1) * unit.unsqueeze(-2)
    penalty = c[:, 4:].exp().unsqueeze(-1) * projector
    prior = c[:, 3:4] * m
    rhs = prior.unsqueeze(-1) + penalty @ (hn - h).unsqueeze(-1)
    expected = torch.linalg.solve(eye + penalty, rhs).squeeze(-1)
    torch.testing.assert_close(mn, expected)
    torch.testing.assert_close(((mn - prior) * q).sum(-1), q[:, 0] * 0.)


@pytest.mark.parametrize("width", [128, 1536])
def test_forward_backward(width):
    torch.manual_seed(109)
    h, m, z, q = [torch.randn(2, width, 69, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
                  for _ in range(4)]
    m[:, :8].zero_()
    z[:, 4:16].zero_()
    q[:, 10:13].zero_()
    q[:, 16:20] = m[:, 16:20]
    z[:, 16:20] = 2 * q[:, 16:20]
    q[:, 20:24] *= .03
    c = torch.rand(2, 69, 5, device="cuda")
    c[:, 24:28, 4] = -30.
    c[:, 28:32, 4] = 30.
    inputs = tuple(x.requires_grad_() for x in (h, m, z, c, q))
    ref = tuple(x.detach().double().requires_grad_() for x in inputs)
    expected = oracle(*ref)
    seed = torch.randn_like(h), torch.randn_like(m)
    exact = torch.autograd.grad(expected, ref, tuple(v.double() for v in seed))
    for write in (aligned_write, AlignedWrite.apply):
        got = write(*inputs)
        grads = torch.autograd.grad(got, inputs, seed)
        for a, b in zip(got + grads, expected + exact, strict=True):
            assert torch.isfinite(a).all()
            assert (a.double() - b).norm() < .01 * b.norm() + 1.e-6
        assert grads[-1].norm() > 0
    base, _ = Write.apply(h, m, z, c[..., :3].contiguous())
    assert torch.equal(base, got[0])


def test_read_gradient():
    torch.manual_seed(41)
    site = AlignedSite(1536, False).cuda()
    h, m, z = [torch.randn(2, 65, 1536, device="cuda", dtype=torch.bfloat16).requires_grad_()
               for _ in range(3)]
    _, controls = site(h, m)
    assert torch.all(controls[..., 3] == .5) and torch.all(controls[..., 4] == 0.)
    with torch.no_grad():
        site.token_weight.normal_(std=.016)
        site.mu.fill_(.7)
        site.mix_scales.fill_(.09)
    q, c = site(h, m)
    out = AlignedWrite.apply(h, m, z, c, q)
    # Compute the full read and write without the fused kernels.
    scales = site.mix_scales[[0, 1, 1, 2, 2]]
    raw = F.linear(F.rms_norm(h.float(), (1536,), eps=1.e-6), site.token_weight) * scales
    mu = raw[..., :1] + site.mu
    bias = raw[..., 3:] + site.write_bias
    gates = torch.cat((mu, F.softplus(raw[..., 1:3] + site.steps), bias[..., :1].sigmoid(), bias[..., 1:]), -1)
    read = F.rms_norm(h.float() + mu * m.float(), (1536,), eps=0.).bfloat16()
    read = F.rms_norm(read, (1536,))
    ref = oracle(h.float(), m.float(), z.float(), gates, read.float())
    params = (h, m, z, *site.parameters())
    seeds = torch.randn_like(h), torch.randn_like(m)
    grads = torch.autograd.grad(out, params, seeds)
    exact = torch.autograd.grad(ref, params, tuple(x.float() for x in seeds))
    for a, b in zip(out + grads, ref + exact, strict=True):
        assert (a.float() - b.float()).norm() < .02 * b.float().norm() + 1.e-5
    # The only path from mu to this objective goes through the projector axis.
    assert grads[3].abs().item() > 0
    assert AlignedSite(1536, True).cuda()(h, m)[1].size(-1) == 3
