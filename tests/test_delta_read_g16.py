"""Verify the memory-of-inputs update, including the direct gradient into the previous query."""

import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.delta_read_g16 import DeltaReadSite, reference_read, reference_write
from nexttransformer.methods.velres_simple_g16 import reference_read as signed_read


def test_delta_read():
    site = DeltaReadSite(64).double()
    h, m = torch.randn(2, 8, 64, dtype=torch.double)
    m[:, :4] = 0.
    q, g = site(h, m)
    assert g.shape == (8, 33) and torch.all(g[:, :32] == .5)
    torch.testing.assert_close(g[:, -1], torch.full_like(g[:, -1], .05))
    torch.testing.assert_close(q.square().mean(-1), torch.ones(8, dtype=q.dtype))
    torch.testing.assert_close((q * m).view(8, 16, 4).sum(-1), torch.zeros(8, 16, dtype=q.dtype))
    q.requires_grad_()
    _, new = reference_write(h, m, torch.zeros_like(h), q, g)
    torch.testing.assert_close(new, .5 * (m + q))
    torch.testing.assert_close(torch.autograd.grad(new.sum(), q)[0], .5 * torch.ones_like(q))


def boundary_errors(rows, kind):
    from nexttransformer.methods.delta_read_g16.kernels import DeltaBoundary

    torch.manual_seed(107 + torch.cuda.current_device())
    h, m, f, q0 = torch.randn(4, rows, 1536, device="cuda", dtype=torch.bfloat16)
    prev = torch.rand(rows, 33, device="cuda")
    prev[:, -1] *= 2
    if kind == "initial":
        m.zero_()
        f = q0 = prev = None
    else:
        m[0:4, :96] = 0
        q0[0:4, :96] = 0
        m[4:10] *= 1.e-4
        q0[4:10] *= 1.e-4
    k = 16 if kind == "head" else 33
    w = torch.randn(k, 1536, device="cuda") * .03
    b = torch.randn(k, device="cuda") * .2
    scales = torch.tensor([.07, -.2, .3], device="cuda")[:1 if k == 16 else 3]
    args = [t.requires_grad_() if t is not None else None for t in (h, m, f, q0, prev, w, b, scales)]
    actual = DeltaBoundary.apply(*args)
    ref = [t.detach().double().requires_grad_() if t is not None else None for t in args]
    x, v, force, read, c, weight, bias, s = ref
    if force is not None:
        x = (x + c[:, 32:] * force).bfloat16().double()
        v = (c[:, :16].repeat_interleave(96, 1) * v + c[:, 16:32].repeat_interleave(96, 1) * read).bfloat16().double()
    if k == 16:
        q, gates = signed_read(x, v, weight, bias, s, summed=True)
    else:
        q, gates = reference_read(x, v, weight, bias, s)
    expected = (x.bfloat16(), v.bfloat16(), q.bfloat16(), gates)
    seeds = [torch.randn_like(t) for t in actual]
    use = (2,) if k == 16 else range(4)

    def gradients(outputs, params):
        return torch.autograd.grad([outputs[i] for i in use], [p for p in params if p is not None],
                                   [seeds[i].to(outputs[i]) for i in use])

    labels = ["h", "m", "q", "gates", "dh", "dm"]
    if f is not None:
        labels.extend(["dforce", "dprevious_q", "dprev"])
    labels.extend(["dw", "dbias", "dscales"])
    result = {}
    for label, a, b in zip(labels, (*actual, *gradients(actual, args)),
                          (*expected, *gradients(expected, ref)), strict=True):
        a, b = a.detach().double().flatten(), b.detach().double().flatten()
        rel = (a - b).norm() / b.norm().clamp_min(1.e-30)
        cos = F.cosine_similarity(a, b, dim=0) if b.count_nonzero() else a.new_tensor(1.)
        result[label] = (rel.item(), cos.item())
        assert rel < .01 and cos > .9999, (label, rel.item(), cos.item())
    return result


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 Triton")
@pytest.mark.parametrize("kind", ["initial", "middle", "head"])
def test_boundary(kind):
    boundary_errors(257, kind)
