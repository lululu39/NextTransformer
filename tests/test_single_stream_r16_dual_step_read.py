"""An independent full-channel oracle and tests of the function-preserving lift."""
import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.single_stream_g16_dual_step_read import ReadStepGate
from nexttransformer.methods.single_stream_r16_dual_step_read import ChannelGate


def copy_gate(parent, gate):
    with torch.no_grad():
        gate.weight.copy_(parent.weight)
        gate.scale.copy_(parent.scale)
        gate.alpha_bias.copy_(parent.bias[48:])
        for i, bias in enumerate((gate.bias_beta, gate.bias_eta, gate.bias_mu)):
            bias.copy_(parent.bias[16*i:16*i+16].repeat_interleave(parent.weight.shape[1] // 16))


def test_independent_channel_bias_and_up():
    gate = ChannelGate(96, 0).double()
    expected = torch.eye(16, dtype=torch.float64).repeat_interleave(6, 0)
    ups = (gate.up_beta, gate.up_eta, gate.up_mu)
    assert len({u.data_ptr() for u in ups}) == 3 and all(torch.equal(u, expected) for u in ups)
    with torch.no_grad():
        gate.bias_mu.normal_()
        gate.up_mu.normal_()
        x = torch.randn(2, 96, dtype=torch.float64)
        q, _ = gate(x)
        torch.testing.assert_close(q, x * (2 * gate.bias_mu.sigmoid()))


def check_gate(n, shifted):
    from nexttransformer.methods.single_stream_g16_dual_step_read.kernels import Write as GroupWrite
    from nexttransformer.methods.single_stream_r16_dual_step_read.kernels import Write
    torch.manual_seed(519 + torch.cuda.current_device())
    parent = ReadStepGate(1536, 0).cuda()
    site = ChannelGate(1536, 0).cuda()
    with torch.no_grad():
        parent.weight.normal_(std=.023)
        parent.bias.normal_(std=.5)
        parent.scale.fill_(.09)
        copy_gate(parent, site)
        if shifted:
            for kind in ("beta", "eta", "mu"):
                getattr(site, "up_"+kind).add_(torch.randn_like(site.up_mu) * .04)
                getattr(site, "bias_"+kind).normal_(std=.7)
    h, x, f = torch.randn(3, n, 1536, device="cuda", dtype=torch.bfloat16)
    args = (h.requires_grad_(), x.requires_grad_(), f.requires_grad_(), *site.parameters())
    q, z = site(x)
    y = Write.apply(h, f, z, site.up_beta, site.up_eta, site.bias_beta, site.bias_eta, None)
    if not shifted:
        q0, g = parent(x)
        assert torch.equal(z[..., 48], g[..., 48])
        assert torch.equal(q, q0)
        assert torch.equal(y, GroupWrite.apply(h, f, g))
    seeds = (torch.randn_like(q), torch.randn_like(y))
    actual = torch.autograd.grad((q, y), args, seeds)
    names = ["h", "x", "f", *dict(site.named_parameters())]
    # Evaluate the mathematical adjoint in FP64 at the actual BF16 GEMM weights.
    variables = [(v.detach().bfloat16() if v.ndim == 2 and name not in ("h", "x", "f")
                  else v.detach()).double().requires_grad_() for name, v in zip(names, args, strict=True)]
    p = dict(zip(names, variables, strict=True))
    raw = F.linear(p["x"], p["weight"])
    def gate(offset, name):
        return F.linear(raw[:, offset:offset+16], p["up_"+name], p["bias_"+name]).sigmoid()
    alpha = 2 * (raw[:, 48:] * p["scale"] + p["alpha_bias"]).sigmoid()
    ref = (2 * gate(32, "mu") * p["x"], gate(0, "beta") * p["h"] + 2 * gate(16, "eta") * (alpha * p["f"]))
    target = torch.autograd.grad(ref, variables, tuple(v.double() for v in seeds))
    # The original scalar step uses the *unscaled* BF16 dW row and the
    # FP32 master weight. Check this separately from the real-valued oracle:
    # relative error on a scalar close to cancellation is ill-conditioned.
    dz = (seeds[1].double() * p["f"] * 2 * gate(16, "eta")).sum(1)
    dz = dz * alpha[:, 0] * (1 - .5 * alpha[:, 0])
    row = dz.bfloat16().double() @ p["x"]
    scale_terms = row * site.weight[48].double()
    actual_scale = actual[names.index("scale")].double()
    assert (scale_terms.sum() - actual_scale).abs() < 1e-4 * scale_terms.abs().sum()
    stats = {}
    for key, a, b in zip(["q", "y", *names], (q, y, *actual), (*ref, *target), strict=True):
        a, b = a.double().flatten(), b.flatten()
        err = float(((a-b).norm()/b.norm()).detach())
        cos = float(F.cosine_similarity(a, b, dim=0).detach())
        if key == "scale":
            norm = (dz.abs() * raw[:, 48].abs()).sum()
            stats["scale_relative_to_sum"] = (err, cos)
            err = float(((a-b).norm()/norm).detach())
        assert err < .01 and cos > .9999, (key, n, shifted, err, cos)
        stats[key] = (err, cos)
    return stats


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA BF16")
@pytest.mark.parametrize("shifted", [False, True])
def test_fused_gate(shifted):
    check_gate(257, shifted)


def test_packed_bias_migration_and_adam_identity():
    from launch.fork_g16_r16 import lift_optimizer, lift_weights
    w = {}
    for i in range(2):
        w[f"residual_maps.{i}.bias"] = torch.arange(49, dtype=torch.float32) + i
    lifted = lift_weights(w, 1, 1536)
    for i in range(2):
        name = f"residual_maps.{i}."
        old = w[name + "bias"]
        for j, family in enumerate(("beta", "eta", "mu")):
            assert torch.equal(lifted[name + "bias_" + family], old[j*16:j*16+16].repeat_interleave(96))
        assert torch.equal(lifted[name + "alpha_bias"], old[48:])
    prefix = "residual_maps.0."
    moments = torch.arange(49, dtype=torch.float32)
    inherited = dict(step=20000, exp_avg=moments, exp_avg_sq=moments.square())
    saved = dict(state={5: inherited, 9: {"step": 123}},
                 param_groups=[dict(kind="adamw", initial_lr=.1, params=[5, 9],
                                    parameter_names=[prefix+"bias", prefix+"scale"])])
    groups = [dict(kind="adamw", initial_lr=.1, params=[torch.empty(1), torch.empty(1536),
                   torch.empty(1536, 16), torch.empty(1)], parameter_names=[prefix + key for key in
                   ("alpha_bias", "bias_mu", "up_mu", "scale")])]
    result = lift_optimizer(saved, groups, 8)["state"]
    assert result[0]["step"] == 20000 and result[3] == saved["state"][9]
    assert torch.equal(result[0]["exp_avg"], moments[48:])
    assert torch.equal(result[0]["exp_avg_sq"], moments[48:].square())
    for j, shape in ((1, (192,)), (2, (192, 16))):
        assert result[j]["step"] == 0
        for key in ("exp_avg", "exp_avg_sq"):
            assert result[j][key].shape == shape and not result[j][key].count_nonzero()
