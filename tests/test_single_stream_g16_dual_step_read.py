"""Check the shared 49-row projection and the unnormalized grouped read."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.single_stream_g16_dual_step_read import ReadStepGate
from nexttransformer.models.backbone import norm


def oracle(x, w, b, s):
    z = F.linear(x, w)
    beta, eta, mu, a = z.split((16, 16, 16, 1), -1)
    beta = (beta + b[:16]).sigmoid()
    eta = 2 * (eta + b[16:32]).sigmoid()
    mu = 2 * (mu + b[32:48]).sigmoid()
    alpha = 2 * (s * a + b[48]).sigmoid()
    return beta, eta, mu, alpha


def test_sources_and_full_width_norm():
    torch.manual_seed(42)
    site = ReadStepGate(96, 0).double()
    assert site.direct_bf16 and site.fuse_boundaries and not site.tensor_cores
    assert site.weight.shape == (49, 96) and not site.weight.count_nonzero()
    h = torch.randn(2, 13, 96, dtype=torch.float64)
    x = norm(h)
    q, gates = site(x)
    assert torch.equal(q, x)
    for v, expected in zip(gates.split((16, 16, 16, 1), -1), (.99, 1., 1., .05), strict=True):
        torch.testing.assert_close(v, torch.full_like(v, expected))
    with torch.no_grad():
        site.weight.normal_(std=.2)
        site.bias[32:48].fill_(-1.)
    seen = []
    output = site.apply_branch(h, lambda t: seen.append(t) or t.square())
    beta, eta, mu, alpha = oracle(x, site.weight, site.bias, site.scale)
    query = mu.repeat_interleave(6, -1) * x
    torch.testing.assert_close(seen[0], query)
    assert not torch.allclose(seen[0], norm(query))
    expected = beta.repeat_interleave(6, -1) * h + eta.repeat_interleave(6, -1) * alpha * query.square()
    torch.testing.assert_close(output, expected)


def cuda_errors(rows, init, tensor_cores=False):
    from nexttransformer.methods.single_stream_g16_dual_step_read.kernels import Write
    torch.manual_seed(947 + torch.cuda.current_device())
    site = ReadStepGate(1536, 0).cuda()
    site.direct_bf16 = site.fuse_boundaries = False
    site.tensor_cores = tensor_cores
    h, x, branch = torch.randn(3, rows, 1536, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        if not init:
            site.weight.normal_(std=.015)
            site.weight[48].normal_(std=.3)
            site.bias.uniform_(-.5, .5)
            site.scale.fill_(.04)
    inputs = h.requires_grad_(), x.requires_grad_(), branch.requires_grad_(), *site.parameters()
    gold = [v.detach().double().requires_grad_() for v in inputs]
    h0, x0, f, w, b, s = gold
    beta, eta, mu, alpha = oracle(x0, w, b, s)
    ref = torch.cat((beta, eta, mu, alpha), -1)
    query = mu.repeat_interleave(96, -1) * x0
    y0 = beta.repeat_interleave(96, -1) * h0 + eta.repeat_interleave(96, -1) * alpha * f
    q, gates = site(x)
    if init:
        assert torch.equal(q, x)
    y = Write.apply(h, branch, gates)
    seeds = torch.randn_like(q), torch.randn_like(y)
    grad = torch.autograd.grad((q, y), inputs, seeds)
    target = torch.autograd.grad((query, y0), gold, tuple(v.double() for v in seeds))
    stats = {}
    names = ("q", "gates", "y", "h", "x", "branch", "w", "b", "scale")
    pairs = list(zip(names, (q, gates, y, *grad), (query, ref, y0, *target), strict=True))
    for i, family in enumerate(("beta", "eta", "mu", "alpha")):
        for k in (-3, -2):
            subset = slice(16 * i, 16 * (i + 1))
            pairs.append((f"{family}_{names[k]}", grad[k][subset], target[k][subset]))
    for key, actual, expected in pairs:
        p, r = actual.double().flatten(), expected.double().flatten()
        if not r.count_nonzero():
            assert not p.count_nonzero()
            continue
        err, cos = ((p - r).norm() / r.norm()).item(), F.cosine_similarity(p, r, dim=0).item()
        assert err < .01 and cos > .9999, (key, err, cos)
        if key == "gates":
            assert err < 1.e-6
        stats[key] = err, cos
    return stats


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 Triton")
@pytest.mark.parametrize("init", [True, False])
@pytest.mark.parametrize("tensor_cores", [False, True])
def test_read_backward(init, tensor_cores):
    cuda_errors(257, init, tensor_cores)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 Triton")
@pytest.mark.parametrize("tensor_cores", [None, False, True])
def test_write_norm_replay(tensor_cores):
    """Fusing a boundary and reconstructing the read must preserve both adjoints."""
    from nexttransformer.methods.single_stream_g16_dual_step_read.kernels import Write
    from nexttransformer.methods.single_stream_g16_dual_step_read.replay import _BranchInput

    torch.manual_seed(803)
    h, f = torch.randn(2, 1, 257, 1536, device="cuda", dtype=torch.bfloat16)
    c = torch.rand(1, 257, 49, device="cuda")
    gate = ReadStepGate(1536, 0).cuda()
    if tensor_cores is not None:
        gate.direct_bf16 = gate.fuse_boundaries = False
        gate.tensor_cores = tensor_cores
    with torch.no_grad():
        gate.weight.normal_(std=.02)
        gate.bias.normal_(std=.25)
    args = h.requires_grad_(), f.requires_grad_(), c.requires_grad_(), *gate.parameters()
    seeds = torch.randn_like(h), torch.randn_like(h), torch.randn_like(c)

    def evaluate(fused):
        if fused:
            y, x, inv = Write.apply(h, f, c, True)
            q, gates = gate(x, y, inv)
            storage = _BranchInput(q, y, inv, gates)
            for view in (q.reshape(-1, 1536), q[..., :12]):
                packed = storage.pack(view)
                assert not isinstance(packed, torch.Tensor)
                assert torch.equal(storage.unpack(packed), view)
        else:
            y = Write.apply(h, f, c)
            x = norm(y)
            q, gates = gate(x)
        return y, x, q, gates, *torch.autograd.grad((y, q, gates), args, seeds)

    for a, b in zip(evaluate(True), evaluate(False), strict=True):
        assert a.isfinite().all() and torch.equal(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 Triton")
def test_squared_projection():
    from nexttransformer.methods.single_stream_g16_dual_step_read.replay import SquaredProjection

    torch.manual_seed(51)
    x = torch.randn(2, 128, 6144, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(1536, 6144, device="cuda", requires_grad=True)
    y = SquaredProjection.apply(x, w)
    dy = torch.randn_like(y)
    ref = F.linear(F.relu(x).square(), w.bfloat16())
    assert torch.equal(y, ref)
    for a, b in zip(torch.autograd.grad(y, (x, w), dy), torch.autograd.grad(ref, (x, w), dy), strict=True):
        assert torch.equal(a, b)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                    reason="Hopper boundary")
@pytest.mark.parametrize("rows", [1024, 2048, 4096, 8192, 16384])
def test_bf16_boundary(rows):
    """Compare the same direct BF16 products with and without cross-sublayer fusion."""
    from nexttransformer.methods.single_stream_g16_dual_step_read.kernels import Boundary, Write

    torch.manual_seed(134 + torch.cuda.current_device())
    site = ReadStepGate(1536, 0).cuda()
    assert site.direct_bf16 and site.fuse_boundaries
    with torch.no_grad():
        site.weight.normal_(std=.015)
        site.bias.normal_(std=.25)
    h, f = torch.randn(2, 1, rows, 1536, device="cuda", dtype=torch.bfloat16)
    prev = torch.rand(1, rows, 49, device="cuda")
    args = (h.requires_grad_(), f.requires_grad_(), prev.requires_grad_(), *site.parameters())
    seeds = torch.randn_like(h), torch.randn_like(prev), torch.randn_like(h)
    y, x, inv = Write.apply(h, f, prev, True)
    q, gates = site(x, y, inv)
    grad = torch.autograd.grad((q, gates, y), args, seeds)
    fused = Boundary.apply(*args)
    for actual, expected in zip(fused, (q, gates, y, inv), strict=True):
        assert torch.equal(actual, expected)
    joint = torch.autograd.grad(fused[:3], args, seeds)
    for actual, expected in zip(joint[:3], grad[:3], strict=True):
        assert torch.equal(actual, expected)
    # FP32 parameter reductions use a different summation tree. For the
    # scalar scale gradient, normalize by the magnitude of its dot product.
    for actual, expected in zip(joint[3:5], grad[3:5], strict=True):
        assert (actual - expected).norm() <= 2e-6 * expected.norm()
    magnitude = (grad[3][48] * site.weight[48]).abs().sum() / site.scale.abs()
    assert (joint[-1] - grad[-1]).abs() <= 2e-6 * magnitude
