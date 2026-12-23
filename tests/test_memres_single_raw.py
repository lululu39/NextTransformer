"""Full-step single-stream Delta checks, including the singular zero-force case."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.memres_single_raw import reference_write
from nexttransformer.methods.memres_single_raw.kernels import Write

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def oracle(h, u, eta):
    length = u.norm(dim=-1, keepdim=True)
    key = u / torch.where(length > 0, length, 1.)
    return h + eta * (u - (key * h).sum(-1, keepdim=True) * key)


@pytest.mark.parametrize("width", [128, 1536])
@pytest.mark.parametrize("scale", [1., 1.e-5])
def test_write(width, scale):
    torch.manual_seed(42)
    h, f, g = [torch.randn(2, width, 67, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
               for _ in range(3)]
    f.mul_(scale)
    eta = torch.randn(2, 67, 1, device=h.device).sigmoid()
    inputs = tuple(a.requires_grad_() for a in (h, f, eta))
    full = tuple(a.detach().double().requires_grad_() for a in inputs)
    y = oracle(*full)
    grads = torch.autograd.grad(y, full, g.double())
    for write in (reference_write, Write.apply):
        z = write(*inputs)
        found = torch.autograd.grad(z, inputs, g)
        for val, target in zip((z, *found), (y, *grads), strict=True):
            a, b = val.detach().double().flatten(), target.detach().flatten()
            assert (a - b).norm() < .01 * b.norm()
            assert F.cosine_similarity(a, b, dim=0) > .9999


def test_zero_and_parallel():
    h = torch.zeros(3, 1536, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.no_grad():
        h[:, 1] = 1.
    f = torch.zeros_like(h, requires_grad=True)
    eta = torch.full((3, 1), .5, device=h.device, requires_grad=True)
    g = torch.randn_like(h)
    for write in (reference_write, Write.apply):
        z = write(h, f, eta)
        dh, df, de = torch.autograd.grad(z, (h, f, eta), g)
        assert torch.equal(z, h) and torch.equal(dh, g)
        assert torch.equal(df, .5 * g) and not de.count_nonzero()
        # A parallel observation can grow h. The earlier complementary write discarded it.
        assert torch.equal(write(h, 3. * h, eta), 2. * h)
        assert torch.equal(write(h, h, eta), h)
        assert torch.equal(write(h, -h, eta), torch.zeros_like(h))
