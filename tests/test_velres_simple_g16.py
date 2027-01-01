"""Check the grouped reads, both full state updates and the independent terminal read."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.velres_simple_g16 import GroupedSite


def test_zero_init_and_last_write():
    site, head = GroupedSite(96), GroupedSite(96, readout=True)
    h, v, u = torch.randn(3, 5, 96)
    for m, k in ((site, 48), (head, 16)):
        assert m.token_weight.shape == (k, 96) and m.bias.shape == (k,)
        assert not m.token_weight.count_nonzero() and not m.bias.count_nonzero()
        assert (m.mix_scales == .01).all()
    _, gates = site(h, v)
    assert (gates[..., :16] == 0).all() and (gates[..., 16:] == .5).all()
    y, m = site.step(h, v, lambda q: u, next_site=head)
    torch.testing.assert_close(y, h + u)
    torch.testing.assert_close(m, .5 * (v + u))
    with torch.no_grad():
        head.token_weight[0, -1] = 12.
    q, signed = head(y, m)
    assert not torch.equal(q, head(y, v)[0])
    assert signed[:, 0].std() > 0 and not signed[:, 1:].count_nonzero()
    assert not site.token_weight.count_nonzero()


def oracle(h, v, u, prev, w, b, scales, a=None, wv=None):
    def unit(x, eps=0.):
        return x * (x.square().mean(-1, True) + eps).clamp_min(1.e-12).rsqrt()

    if u is not None:
        if prev.size(-1) == 49:
            u = prev[..., 48:] * u
        h = (h + u).bfloat16().double()
        beta, eta = prev[..., 16:48].chunk(2, -1)
        kept = beta.repeat_interleave(96, -1) * v
        if a is not None:
            skew = a - a.T
            eye = torch.eye(16, device=a.device, dtype=a.dtype)
            q = torch.linalg.solve(eye - skew, eye + skew)
            # BF16 operands with FP32 adjoints, matching the tensor-core correction.
            def round_bf16(x):
                return x + (x.bfloat16().double() - x).detach()
            diff = round_bf16(q - eye) @ round_bf16(kept.view(-1, 16, 96))
            kept = kept + diff.flatten(1)
        v = (kept + eta.repeat_interleave(96, -1) * u).bfloat16().double()
    z = F.linear(unit(h, 1.e-6), w)
    if wv is not None:
        z = z + F.linear(unit(v, .05**2), wv)
    z = z * scales.repeat_interleave(16)[:w.size(0)] + b
    mu = 2 * (.5 * z[..., :16]).tanh()
    gates = torch.cat((mu, z[..., 16:48].sigmoid()), -1)
    if w.size(0) == 49:
        gates = torch.cat((gates, 2 * z[..., 48:].sigmoid()), -1)
    q = unit(unit(h) + mu.repeat_interleave(96, -1) * unit(v, .05**2))
    return h.bfloat16(), v.bfloat16(), q.bfloat16(), gates


def cuda_errors(rows, kind, scalar_step=False, rotation=False):
    from nexttransformer.methods.velres_simple_g16.kernels import Boundary
    torch.manual_seed(437 + torch.cuda.current_device())
    h, v, u = torch.randn(3, rows, 1536, device="cuda", dtype=torch.bfloat16)
    v[0].zero_()
    v[1:20] *= .0001
    v[20:31] *= 10.
    u[0].zero_()
    k = 49 if scalar_step else 48
    prev = torch.rand(rows, k, device="cuda")
    if scalar_step:
        prev[:, 48].mul_(2.)
    if kind == "input":
        u = prev = None
        v.zero_()
    k = 16 if kind == "head" else k
    w = .38 * torch.randn(k, 1536, device="cuda")
    b = torch.randn(k, device="cuda")
    scales = torch.tensor([.027, -.018, .031, .013], device="cuda")[:(k + 15)//16]
    inputs = [a.requires_grad_() if a is not None else None for a in (h, v, u, prev, w, b, scales)]
    original = Boundary.apply(*inputs)
    if rotation:
        from nexttransformer.methods.velres_simple_g16_alpha_orthogonal import VelocityMaps
        maps = VelocityMaps([GroupedSite(96), GroupedSite(96, readout=True)]).cuda()
        assert not maps.A.count_nonzero()
        identity = Boundary.apply(*inputs, maps.deltas()[0])
        for lhs, rhs in zip(original, identity, strict=True):
            assert torch.equal(lhs, rhs)
        with torch.no_grad():
            maps.A.normal_(std=.04)
        inputs.append(maps.A)
    ref = [a.detach().double().requires_grad_() if a is not None else None for a in inputs]
    if rotation:
        expected = oracle(*ref[:-1], ref[-1][0])
        actual = Boundary.apply(*inputs[:-1], maps.deltas()[0])
        assert torch.equal(original[0], actual[0])
        assert not torch.equal(original[1], actual[1])
    else:
        expected = oracle(*ref)
        actual = original
    seeds = [torch.randn_like(t) for t in actual]
    # The LM head consumes only q. The two returned states have no direct gradient there.
    outputs = (2,) if kind == "head" else (0, 1, 2, 3)

    def grad(ys, args):
        return torch.autograd.grad([ys[i] for i in outputs], [x for x in args if x is not None],
                                   [seeds[i].to(ys[i]) for i in outputs])

    if rotation:
        for i, (lhs, rhs) in enumerate(zip(grad(original, inputs[:-1]), grad(identity, inputs[:-1]), strict=True)):
            # The one-warp beta reduction may reorder FP32 sums.
            if i == 3:
                assert (lhs - rhs).norm() <= 1.e-6 * rhs.norm()
            else:
                assert torch.equal(lhs, rhs)
    names = [n for n, a in zip(("h", "v", "u", "prior", "weight", "bias", "scales", "A"), inputs) if a is not None]
    stats = {}
    for name, a, b0 in zip(["position", "velocity", "query", "controls", *names],
                           (*actual, *grad(actual, inputs)), (*expected, *grad(expected, ref)), strict=True):
        x, y = a.double().flatten(), b0.double().flatten()
        if y.count_nonzero() == 0:
            assert x.count_nonzero() == 0, name
            continue
        err, cosine = ((x - y).norm() / y.norm()).item(), F.cosine_similarity(x, y, dim=0).item()
        stats[name] = err, cosine
        assert err < .01 and cosine > .9999, (kind, name, stats)
    return stats


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 Triton")
@pytest.mark.parametrize("kind", ["input", "middle", "head"])
@pytest.mark.parametrize("scalar_step", [False, True])
def test_boundary(kind, scalar_step):
    cuda_errors(257, kind, scalar_step)


def test_shared_step():
    site = GroupedSite(96, scalar_step=True).double()
    head = GroupedSite(96, readout=True, scalar_step=True)
    assert head.token_weight.shape == (16, 96)
    h, v, f = torch.randn(3, 5, 96, dtype=torch.float64)
    _, gates = site(h, v)
    assert gates.shape == (5, 49)
    torch.testing.assert_close(gates[:, 48], torch.full_like(gates[:, 48], .05))
    y, m = site.step(h, v, lambda _: f)
    torch.testing.assert_close(y, h + .05 * f)
    torch.testing.assert_close(m, .5 * v + .025 * f)
    (y.sum() + m.sum()).backward()
    expected = 1.5 * f.sum() * .05 * (1 - .05 / 2)
    torch.testing.assert_close(site.bias.grad[48], expected)
    with torch.no_grad():
        site.token_weight[48, -1] = 50.
    _, changed = site(h, v)
    assert torch.equal(gates[:, :48], changed[:, :48])
    assert changed[:, 48].std() > 0.


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 Triton")
@pytest.mark.parametrize("kind", ["middle", "head"])
def test_rotated_velocity(kind):
    cuda_errors(257, kind, scalar_step=True, rotation=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 Triton")
def test_orthogonal_ffn_and_capped_readout():
    """Only a training loss can consume the raw BF16 head projection."""
    from dataclasses import replace

    from nexttransformer.methods.single_stream_g16_dual_step_read import ReadMLP
    from nexttransformer.models.config import debug_config
    from nexttransformer.models.lm import build_model
    from nexttransformer.runtime.speedups.kernels import CappedCrossEntropy

    config = debug_config("velres_simple_g16_alpha_orthogonal", width=96)
    model = build_model(replace(config, vocab_size=32768), device="cuda")
    assert all(isinstance(block.mlp, ReadMLP) for block in model.transformer.h)
    x = torch.randn(2, 8, 96, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(32768, (2, 8), device="cuda")
    targets[0, 1] = -1
    capped = model._readout(x, None)
    reference = model._token_loss(capped, targets)
    model._fused_head = True
    raw = model._readout(x, None)
    assert raw.dtype == torch.bfloat16 and raw.awaiting_cap
    assert torch.equal(capped, 15 * torch.tanh(raw.float() / 15))
    actual = CappedCrossEntropy.apply(raw, targets)
    assert torch.equal(actual, reference)
    params = (x, model.lm_head.weight)
    a = torch.autograd.grad(actual.mean(), params)
    b = torch.autograd.grad(reference.mean(), params)
    assert all(torch.equal(u, v) for u, v in zip(a, b, strict=True))

@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 Triton")
@pytest.mark.parametrize("rows", [49, 16])
def test_joint_position_velocity_gates(rows):
    from nexttransformer.methods.velres_simple_g16.kernels import Boundary

    torch.manual_seed(317 + torch.cuda.current_device())
    h, v, f = torch.randn(3, 257, 1536, dtype=torch.bfloat16, device="cuda")
    v[:10] *= 1.e-5
    prev = torch.rand(257, 49, device="cuda")
    prev[:, -1] *= 2
    w = torch.randn(rows, 1536, device="cuda") * .05
    b = torch.randn(rows, device="cuda") * .3
    scales = torch.tensor([.03, -.2, .5, -.02], device="cuda")[:(rows + 15) // 16]
    wv = torch.zeros_like(w, requires_grad=True)
    args = tuple(x.requires_grad_() for x in (h, v, f, prev, w, b, scales))
    baseline = Boundary.apply(*args)
    seeds = [torch.randn_like(x) for x in baseline]
    used = (2,) if rows == 16 else (0, 1, 2, 3)

    def gradients(outputs, params):
        return torch.autograd.grad([outputs[i] for i in used], params,
                                   [seeds[i].to(outputs[i]) for i in used])

    zero = Boundary.apply(*args, None, wv)
    assert all(torch.equal(x, y) for x, y in zip(zero, baseline, strict=True))
    grads = gradients(zero, (*args, wv))
    assert all(torch.equal(x, y) for x, y in zip(grads[:-1], gradients(baseline, args), strict=True))
    assert grads[-1].norm() > 0

    with torch.no_grad():
        wv.normal_(std=.045)
    ref = tuple(x.detach().double().requires_grad_() for x in (*args, wv))
    expected = oracle(*ref[:-1], wv=ref[-1])
    actual = Boundary.apply(*args, None, wv)
    for x, y in zip((*actual, *gradients(actual, (*args, wv))),
                    (*expected, *gradients(expected, ref)), strict=True):
        a, b = x.double().flatten(), y.double().flatten()
        assert (a - b).norm() < .01 * b.norm()
        assert F.cosine_similarity(a, b, dim=0) > .9999


@pytest.mark.parametrize("readout", [False, True])
def test_summed_gate_reference(readout):
    from nexttransformer.methods.velres_simple_g16_alpha_sum import SumSite

    torch.manual_seed(704)
    site = SumSite(96, scalar_step=True, readout=readout).double()
    assert site.velocity_weight is None and not site.token_weight.count_nonzero()
    h, v = torch.randn(2, 11, 96, dtype=torch.double)
    with torch.no_grad():
        site.token_weight.normal_(std=.1)
        site.mix_scales.uniform_(-.1, .2)
    _, actual = site(h, v)
    x = F.rms_norm(h, (96,), eps=1.e-6)
    m = F.rms_norm(v, (96,), eps=.05**2)
    scale = site.mix_scales.repeat_interleave(16)[:site.bias.numel()]
    z = scale * (F.linear(x, site.token_weight) + F.linear(m, site.token_weight)) + site.bias
    mu = 2 * torch.tanh(z[:, :16] / 2)
    expected = mu if readout else torch.cat((mu, z[:, 16:48].sigmoid(), 2 * z[:, 48:].sigmoid()), 1)
    torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 Triton")
@pytest.mark.parametrize("rows", [49, 16])
@pytest.mark.parametrize("learned_mix", [False, True])
def test_summed_projection_boundary(rows, learned_mix):
    from nexttransformer.methods.velres_simple_g16_alpha_sum.kernels import SumBoundary

    torch.manual_seed(317 + torch.cuda.current_device())
    h, v, f = torch.randn(3, 257, 1536, dtype=torch.bfloat16, device="cuda")
    v[:10] *= 1.e-5
    prev = torch.rand(257, 49, device="cuda")
    prev[:, -1] *= 2
    w = torch.randn(rows, 1536, device="cuda") * .05
    b = torch.randn(rows, device="cuda") * .3
    s = torch.tensor([.03, -.2, .5, -.02], device="cuda")[:(rows + 15) // 16]
    inputs = tuple(x.requires_grad_() for x in (h, v, f, prev, w, b, s))
    if learned_mix:
        inputs += (torch.randn(1536, device="cuda", requires_grad=True),)
    ref = tuple(x.detach().double().requires_grad_() for x in inputs)
    # Sharing one leaf also checks the sum of the two weight gradients.
    expected = oracle(*ref[:7], wv=ref[4] * ref[7] if learned_mix else ref[4])
    actual = SumBoundary.apply(*inputs)
    used = (2,) if rows == 16 else (0, 1, 2, 3)
    seeds = [torch.randn_like(value) for value in actual]

    def gradients(outputs, params):
        return torch.autograd.grad([outputs[i] for i in used], params,
                                   [seeds[i].to(outputs[i]) for i in used])

    for x, y in zip((*actual, *gradients(actual, inputs)),
                    (*expected, *gradients(expected, ref)), strict=True):
        a, b = x.double().flatten(), y.double().flatten()
        assert (a - b).norm() < .01 * b.norm()
        assert F.cosine_similarity(a, b, dim=0) > .9999


@pytest.mark.parametrize("readout", [False, True])
def test_lambda_only_changes_gate_inputs(readout):
    from nexttransformer.methods.velres_simple_g16_alpha_sum_lambda import LambdaSite

    torch.manual_seed(704)
    site = LambdaSite(96, scalar_step=True, readout=readout).double()
    h, v = torch.randn(2, 11, 96, dtype=torch.double)
    assert (site.gate_lambda == 1).all() and not site.bias.count_nonzero()
    q0, init = site(h, v)
    assert not init[:, :16].count_nonzero()
    if not readout:
        assert (init[:, 16:48] == .5).all() and (init[:, 48] == 1).all()
    with torch.no_grad():
        site.gate_lambda.normal_()
        site.token_weight.normal_(std=.1)
        site.mix_scales.uniform_(-.3, .3)
    q, gates = site(h, v)
    x = F.rms_norm(h, (96,), eps=1.e-6)
    m = F.rms_norm(v, (96,), eps=.05**2)
    scale = site.mix_scales.repeat_interleave(16)[:site.bias.numel()]
    z = (F.linear(x, site.token_weight) + F.linear(m, site.token_weight * site.gate_lambda)) * scale
    mu = 2 * torch.tanh(z[:, :16] / 2)
    expected = mu if readout else torch.cat((mu, z[:, 16:48].sigmoid(), 2 * z[:, 48:].sigmoid()), 1)
    torch.testing.assert_close(gates, expected)
    torch.testing.assert_close(q, F.rms_norm(q0 + mu.repeat_interleave(6, -1) * m, (96,), eps=0.))


@pytest.mark.parametrize("power", [.5, 1.])
def test_depth_step_initialization(power):
    from dataclasses import replace

    from nexttransformer.models.config import debug_config
    from nexttransformer.models.lm import build_model

    cfg = debug_config("velres_simple_g16_alpha_sum_lambda_depth", width=96)
    cfg = replace(cfg, options={"alpha_power": power})
    model = build_model(cfg)
    h, v = torch.randn(2, 3, 96)
    for site in model.residual_maps[:-1]:
        _, gates = site(h, v)
        assert torch.all(site.gate_lambda == 1) and not site.token_weight.count_nonzero()
        assert not gates[:, :16].count_nonzero() and torch.all(gates[:, 16:48] == .5)
        torch.testing.assert_close(gates[:, 48], torch.full((3,), (2 * cfg.n_layer) ** -power))
    assert model.residual_maps[-1].bias.shape == (16,)
    assert not model.residual_maps[-1].bias.count_nonzero()


def test_lambda_small_step_matches_sum_at_initialization():
    from nexttransformer.methods.velres_simple_g16_alpha_sum import SumSite
    from nexttransformer.methods.velres_simple_g16_alpha_sum_lambda_005 import SmallStepSite

    h, v = torch.randn(2, 5, 96)
    for terminal in (False, True):
        ref = SumSite(96, readout=terminal, scalar_step=True)
        site = SmallStepSite(96, readout=terminal, scalar_step=True)
        assert torch.all(site.gate_lambda == 1.)
        for param, original in ref.named_parameters():
            torch.testing.assert_close(getattr(site, param), original, rtol=0., atol=0.)
        q, gates = site(h, v)
        torch.testing.assert_close((q, gates), ref(h, v))
        if not terminal:
            torch.testing.assert_close(gates[:, 48], torch.full((5,), .05))


def test_independent_velocity_projection_only_at_readout():
    from nexttransformer.models.config import debug_config
    from nexttransformer.models.lm import build_model

    cfg = debug_config("velres_simple_g16_alpha_sum_readout_wv", width=96)
    parent = build_model(debug_config("velres_simple_g16_alpha_sum", width=96))
    model = build_model(cfg)
    base, current = parent.state_dict(), model.state_dict()
    assert current.keys() - base.keys() == {f"residual_maps.{2 * cfg.n_layer}.velocity_weight"}
    for name, value in base.items():
        assert torch.equal(value, current[name]), name
    assert all(s.summed and s.velocity_weight is None for s in model.residual_maps[:-1])
    head = model.residual_maps[-1]
    assert not head.summed and not head.velocity_weight.count_nonzero()
    assert head.velocity_weight.shape == (16, 96)
    assert head.velocity_weight.data_ptr() != head.token_weight.data_ptr()
    h, v = torch.randn(2, 5, 96)
    with torch.no_grad():
        head.token_weight.normal_()
        head.velocity_weight.normal_()
    q, mu = head(h, v)
    x = F.rms_norm(h, (96,), eps=1.e-6)
    m = F.rms_norm(v, (96,), eps=.05**2)
    z = .01 * (F.linear(x, head.token_weight) + F.linear(m, head.velocity_weight))
    torch.testing.assert_close(mu, 2 * torch.tanh(z / 2))
    torch.testing.assert_close(q, F.rms_norm(F.rms_norm(h, (96,), eps=0.) + mu.repeat_interleave(6, -1) * m,
                                             (96,), eps=0.))
    q.sum().backward()
    assert head.token_weight.grad.norm() > 0 and head.velocity_weight.grad.norm() > 0
