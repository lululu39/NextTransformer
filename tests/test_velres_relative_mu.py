"""The relative lookahead rescales only the velocity read, with gradients through both RMS values."""
import pytest
import torch
import torch.nn.functional as F

from nexttransformer.methods.memres_g16_momentum import FOUR_BAND, MomentumSite, reference_read


def test_relative_read_invariance_and_zero():
    torch.manual_seed(42)
    h, v = (torch.randn(8, 64, dtype=torch.float64) for _ in range(2))
    v[0].zero_()
    w = torch.randn(20, 64, dtype=h.dtype) * .02
    bias = torch.zeros(20, dtype=h.dtype)
    bias[0] = -.75
    q, c = reference_read(h, v, w, bias, relative_mu=True)
    scale = torch.linspace(.125, 8., len(h), dtype=h.dtype)[:, None]
    scaled, cs = reference_read(h, v * scale, w, bias, relative_mu=True)
    old, co = reference_read(h, v, w, bias)
    torch.testing.assert_close(c, co, rtol=0, atol=0)
    torch.testing.assert_close(c, cs, rtol=0, atol=0)
    torch.testing.assert_close(q, scaled)
    torch.testing.assert_close(q[0], old[0])
    assert not torch.allclose(q[1:], old[1:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton BF16 read and backward")
@pytest.mark.parametrize("rows,width", [(257, 128), (256, 1536), (257, 1536)])
def test_relative_read_backward(rows, width):
    from nexttransformer.methods.memres_g16_momentum.kernels import Read

    torch.manual_seed(71)
    h, v = [torch.randn(rows, width, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    v[0].zero_()
    v[1:4] *= .0001
    v[4:9] *= 32.
    w = torch.randn(20, width, device="cuda") * .004
    b = torch.randn(20, device="cuda") * .1
    b[0] = -.6
    args = [x.requires_grad_() for x in (h, v, w, b)]
    H, V, W, B = ref = [a.detach().double().requires_grad_() for a in args]
    z = F.linear(H / (H.square().mean(-1, True) + 1e-6).sqrt(), W, B)
    coeff = torch.cat([z[:, :1], F.softplus(z[:, 1:3]), z[:, 3:4].sigmoid(), z[:, 4:]], 1)
    ratio = H.norm(dim=1, keepdim=True) / V.norm(dim=1, keepdim=True).clamp_min(1e-9)
    relative = torch.where(V.norm(dim=1, keepdim=True) > 0, ratio, 0.)
    expected = F.normalize(H + z[:, :1] * relative * V, dim=-1) * width**.5
    upstream = torch.randn_like(h), torch.randn_like(b.expand(rows, -1))
    ref_grad = torch.autograd.grad((expected, coeff), ref, tuple(a.double() for a in upstream))
    for read in (Read.apply, reference_read):
        q, c = read(*args, False, True)
        grads = torch.autograd.grad((q, c), args, upstream)
        assert not grads[1][0].count_nonzero()
        for test, target in zip((q, c, *grads), (expected, coeff, *ref_grad), strict=True):
            test = test.double().flatten()
            target = target.flatten()
            assert (test - target).norm() / target.norm() < .01
            assert F.cosine_similarity(test, target, dim=0) > .9999


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton BF16 read and backward")
@pytest.mark.parametrize("project,readout", [(False, False), (True, False), (False, True)])
def test_relative_fused_step(project, readout):
    from nexttransformer.methods.memres_g16_momentum.kernels import Write

    torch.manual_seed(37)
    site = MomentumSite(1536, () if readout else FOUR_BAND, relative_mu=True,
                        project=project, readout=readout).cuda()
    h, v, f = [torch.randn(257, 1536, device="cuda", dtype=torch.bfloat16,
                           requires_grad=True) for _ in range(3)]
    with torch.no_grad():
        site.token_weight.normal_(std=.03)
        site.mu.fill_(.25)
        site.steps[1].add_(.5)
        v[0].zero_()
    seeds = torch.randn_like(h), torch.randn_like(v)

    def run(fused):
        if fused:
            y, m = site.step(h, v, torch.mul, f)
        else:
            q, c = site(h, v)
            y, m = Write.apply(h, v, q * f, c, site.eta_first)
        outputs = (y,) if readout else (y, m)
        grads = torch.autograd.grad(outputs, (h, v, f, *site.parameters()), seeds[:len(outputs)])
        return (*outputs, *grads)

    for a, b in zip(run(True), run(False), strict=True):
        assert a.isfinite().all() and torch.equal(a, b)


@pytest.mark.parametrize("method,project", [("velres_ab", True), ("velres_b", False)])
def test_relative_control_keeps_writes_and_token_readout(method, project):
    from nexttransformer.models.config import debug_config
    from nexttransformer.models.lm import build_model

    control = build_model(debug_config(method, width=64), seed=42)
    candidate = build_model(debug_config(f"{method}_relative_mu", width=64), seed=42)
    assert candidate.project_velocity == control.project_velocity == project
    assert control.velocity_readout and candidate.velocity_readout
    assert all(site.relative_mu for site in candidate.residual_maps)
    assert not any(site.relative_mu for site in control.residual_maps)
    candidate.load_state_dict(control.state_dict(), strict=True)

    # A zero branch isolates the inputs passed to the velocity write and to gamma.
    h, v = torch.randn(2, 7, 64), torch.randn(2, 7, 64) * .125
    for i in (0, -1):
        a, b = control.residual_maps[i], candidate.residual_maps[i]
        with torch.no_grad():
            a.mu.fill_(.75)
            a.token_weight.normal_(std=.1)
            b.load_state_dict(a.state_dict())
        qa, ca = a(h, v)
        qb, cb = b(h, v)
        assert not torch.allclose(qa, qb)
        torch.testing.assert_close(ca, cb, rtol=0, atol=0)
        for old, new in zip(a.step(h, v, torch.zeros_like), b.step(h, v, torch.zeros_like), strict=True):
            torch.testing.assert_close(old, new, rtol=0, atol=0)
