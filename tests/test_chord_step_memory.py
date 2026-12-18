"""Equations and gradients of the two displacement controls and velocity-first Chord."""
import pytest
import torch

from nexttransformer.methods.chordres_step_memory import StepSite, reference_write
from nexttransformer.methods.chordres_step_memory.kernels import Write
from nexttransformer.methods.chordres_update_soft_force import unit_rms
from nexttransformer.methods.chordres_velocity_first import VelocityFirstSite


def _definition(h, v, force, controls, q, first):
    x, v, z = h.double(), v.double(), force.double()
    f = z / (z.square().mean(-1, True) + .05**2).sqrt()
    _, perpendicular, parallel, beta, gamma, _ = controls.double().unsqueeze(-1).unbind(-2)
    if first:
        velocity = beta * v + gamma * f
        nxt = unit_rms(x + perpendicular * velocity)
    else:
        proj = v * (v * f).mean(-1, True) / v.square().mean(-1, True).clamp_min(1e-12)
        origin = x if q is None else q.double()
        nxt = unit_rms(origin + parallel * proj + perpendicular * (f - proj))
        velocity = nxt - x
    tangent = velocity - nxt * (velocity * nxt).mean(-1, True)
    return nxt.to(h.dtype), tangent.to(h.dtype)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires BF16 Triton kernels")
@pytest.mark.parametrize("anchor, first", [(False, False), (True, False), (False, True)])
def test_write_and_vjp(anchor, first):
    site = (VelocityFirstSite if first else StepSite)(1536, True).cuda()
    assert site.token_weight.shape == (4 if first else 3, 1536)
    for at_rest in (True, False):
        def sample():
            return torch.randn(1, 263, 1536, device="cuda")

        h = unit_rms(sample()).bfloat16().requires_grad_()
        v, force = torch.zeros_like(h), torch.zeros_like(h)
        if not at_rest:
            x = sample()
            v = (x - h.float() * (x * h.float()).mean(-1, True)).bfloat16()
            force = sample().bfloat16()
            with torch.no_grad():
                site.mu.fill_(.3)
                site.token_weight.normal_(std=.01)
                if not first:
                    site.steps[1].add_(.5)
        v.requires_grad_()
        force.requires_grad_()
        q, c = site(h, v)
        args = (h, v, force, c, q if anchor else None, first)
        actual = Write.apply(*args)
        target = _definition(*args)
        expected = reference_write(*args)
        seeds = tuple(torch.randn_like(t) for t in actual)
        params = [h, v, force, c] + ([q] if anchor else [])
        for out in (actual, expected):
            got = torch.autograd.grad(out, params, seeds, retain_graph=True)
            want = torch.autograd.grad(target, params, seeds, retain_graph=True)
            for a, b in zip(out + got, target + want, strict=True):
                error = (a.float() - b.float()).norm()
                # At rest the projected displacement is zero up to FP32 roundoff.
                limit = .015 * b.float().norm() + 1e-7 * a.numel()**.5
                assert torch.isfinite(a).all() and error <= limit, (a.shape, error, limit)

        # Check the shared read/write graph, including any terminal beta and gamma.
        loss = (actual[0].float() * seeds[0].float()).mean() + q.float().mean()
        gradients = dict(zip(dict(site.named_parameters()), torch.autograd.grad(loss, list(site.parameters()))))
        assert all(torch.isfinite(g).all() for g in gradients.values())
        if not at_rest and first:
            assert gradients["beta"].abs().sum() > 0 and gradients["velocity_gains"].abs().sum() > 0
