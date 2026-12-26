"""Signed VelRes on the MoE backbone, including the native learned normalization."""
import torch

from moe.model import build_model
from moe.optim import group_of
from moe.plugins import config_for
from nexttransformer.methods.memres_g16_momentum import FOUR_BAND


def build(name):
    torch.manual_seed(42)
    return build_model(config_for(name, "d1024-240tpp", debug=True))


def test_moe_velres_initialization_and_groups():
    native, model = build("baseline"), build("velres")
    original = dict(native.named_parameters())
    matrices = []
    for name, p in model.named_parameters():
        if ".attn_site." in name or ".ffn_site." in name:
            if name.endswith(".token_weight"):
                matrices.append(p.detach().flatten())
                assert group_of(name, p) == "muonh" and p.ndim == 2
            else:
                assert group_of(name, p) == "adam" and p.ndim == 1
        else:
            base = name.replace(".block.", ".")
            assert torch.equal(original[base], p) and group_of(name, p) == group_of(base, p)
    assert len(matrices) == 2 * len(model.blocks)
    assert model.config.option("init_std") == config_for("chord", "d1024-240tpp").option("init_std")
    assert abs(torch.cat(matrices).std().item() - .006) < .0005
    sites = [s for b in model.blocks for s in (b.attn_site, b.ffn_site)]
    for s in sites:
        assert s.signed_read and s.bounded_steps and s.defer_norm and s.velocity_tau == .05
        assert s.mu.item() == 0
        torch.testing.assert_close(2 * s.steps.sigmoid(), torch.full_like(s.steps, .05))
        torch.testing.assert_close(s.mix_scales, torch.full_like(s.mix_scales, .01))
    for s in sites[:-1]:
        torch.testing.assert_close(s.write_bias[[0, *range(2, 17)]].sigmoid(), s.write_bias.new_tensor(FOUR_BAND))
        assert s.write_bias[1].item() == 0
    assert sites[-1].post_write_read and sites[-1].gamma_bias.item() == 0


def test_moe_velres_single_norm_and_terminal():
    model = build("velres")
    h, v = torch.randn(2, 3, 7, 64)
    site = model.blocks[-1].ffn_site
    with torch.no_grad():
        site.mu.fill_(.8)
        site.gamma_bias.fill_(-.7)
        site.token_weight.zero_()
    pos = h * h.square().mean(-1, True).rsqrt()
    vel = v * (v.square().mean(-1, True) + .05**2).rsqrt()
    torch.testing.assert_close(site(h, v)[0], pos + 2 * torch.tanh(.5 * site.mu) * vel)
    torch.testing.assert_close(site.terminal_read(h, v), pos + 2 * torch.tanh(.5 * site.gamma_bias) * vel)

    ids = torch.arange(24).view(2, 12)
    obs = []
    norms = [n for b in model.blocks for n in (b.block.attn_norm, b.block.mlp_norm)] + [model.final_norm]
    hooks = [n.register_forward_pre_hook(lambda mod, args: obs.append(mod)) for n in norms]
    try:
        model(ids, ids.roll(-1, 1)).backward()
    finally:
        for handle in hooks:
            handle.remove()
    assert obs == norms
    assert site.token_weight.grad[3].abs().sum() > 0
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    with torch.no_grad():
        model.eval()
        torch.testing.assert_close(model.next_token_logits(ids), model(ids)[:, -1], rtol=0, atol=0)
