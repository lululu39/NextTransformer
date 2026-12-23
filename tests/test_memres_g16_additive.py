"""Unit-vector oracle and paired tests for the two G16 additive writes."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.memres_d_beta75.kernels import Write as Delta
from nexttransformer.methods.memres_g16_momentum import reference_write
from nexttransformer.methods.memres_g16_momentum.kernels import Write

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def oracle(h, m, f, c, complement):
    axis = F.normalize(m, dim=-1)
    parallel = (axis * f).sum(-1, keepdim=True) * axis
    step = c[..., 1:2] * (f - parallel) + c[..., 2:3] * parallel
    x = h + step
    if c.size(-1) == 3:
        return (x,)
    beta = torch.cat((c[..., 3:4], c[..., 5:].sigmoid()), -1)
    b = beta.repeat_interleave(m.size(-1) // 16, -1) * m
    if complement:
        pos = F.normalize(x, dim=-1)
        u = step - pos * (pos * step).sum(-1, keepdim=True)
        valid = u.norm(dim=-1, keepdim=True) > 1e-6 * step.norm(dim=-1, keepdim=True)
        step = torch.where(valid, u, 0.)
    return x, b + c[..., 4:5].sigmoid() * step


@pytest.mark.parametrize("width", [128, 1536])
@pytest.mark.parametrize("complement,terminal", [(False, False), (True, False), (False, True), (True, True)])
def test_write(width, complement, terminal):
    torch.manual_seed(42)
    h, m, f = [torch.randn(2, width, 91, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
               for _ in range(3)]
    m[:, :7].zero_()
    f[:, 7:14].zero_()
    c = torch.randn(2, 91, 3 if terminal else 20, device=h.device)
    c[..., 1:3] = F.softplus(c[..., 1:3])
    if not terminal:
        c[..., 3].sigmoid_()
    inputs = tuple(t.requires_grad_() for t in (h, m, f, c))
    full = tuple(t.detach().double().requires_grad_() for t in inputs)
    exact = oracle(*full, complement)
    seeds = tuple(torch.randn_like(h) for _ in exact)
    grads = torch.autograd.grad(exact, full, tuple(s.double() for s in seeds))
    baseline = Delta.apply(*inputs)
    for write in (reference_write, Write.apply):
        x, memory = write(*inputs, complement)
        assert (memory is None) == terminal
        if write is not reference_write:
            assert torch.equal(x, baseline[0])
        out = (x,) if terminal else (x, memory)
        grad = torch.autograd.grad(out, inputs, seeds)
        for found, target in zip(out + grad, exact + grads, strict=True):
            a, b = found.detach().double().flatten(), target.detach().flatten()
            assert (a - b).norm() < .01 * b.norm()
            assert F.cosine_similarity(a, b, dim=0) > .9999


def test_writes_are_distinct():
    # U=(1,1), x=(1,0), u=(0,1), b=(0,1). Delta has zero prediction error.
    h = torch.zeros(2, 1536, device="cuda", dtype=torch.bfloat16)
    f, m = torch.zeros_like(h), torch.zeros_like(h)
    h[:, 1], f[:, :2], m[:, 1] = -1., 1., 2.
    c = torch.zeros(2, 20, device=h.device)
    c[:, 1:3], c[:, 3] = 1., .5
    for write in (reference_write, Write.apply):
        x, full = write(h, m, f, c, False)
        y, add = write(h, m, f, c, True)
        z, delta = Delta.apply(h, m, f, c)
        assert torch.equal(x, y) and torch.equal(x, z)
        assert torch.equal(full, .5 * (m + f))
        assert torch.equal(add, .75 * m) and torch.equal(delta, .5 * m)
        # Collinearity suppresses only the complementary write.
        assert torch.equal(write(h, m, h, c, False)[1], .5 * (m + h))
        assert torch.equal(write(h, m, h, c, True)[1], .5 * m)
