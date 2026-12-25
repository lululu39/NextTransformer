"""The position-biased start changes exactly one logit per read."""
import torch

from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model


def test_velres_h90_initialization():
    control = build_model(debug_config("velres_bounded", width=64), seed=42)
    candidate = build_model(debug_config("velres_h90", width=64), seed=42)
    old = dict(control.named_parameters())
    new = dict(candidate.named_parameters())
    assert old.keys() == new.keys()
    sites = candidate.residual_maps
    changed = {name for name in old if not torch.equal(new[name], old[name])}
    assert changed == {*(f"residual_maps.{i}.mu" for i in range(len(sites))),
                       f"residual_maps.{len(sites) - 1}.gamma_bias"}
    h, v = torch.randn(2, 5, 64)
    x = h / h.square().mean(-1, True).sqrt()
    y = v / (v.square().mean(-1, True) + .05**2).sqrt()
    expected = .9 * x + .1 * y
    expected /= expected.square().mean(-1, True).sqrt()
    for site in sites:
        q, c = site(h, v)
        torch.testing.assert_close(c[..., 0], torch.full_like(c[..., 0], .1))
        torch.testing.assert_close(q, expected)
    torch.testing.assert_close(sites[-1].terminal_read(h, v), expected)
    candidate.load_state_dict(control.state_dict(), strict=True)
    torch.testing.assert_close(sites[-1].terminal_read(h, v), control.residual_maps[-1].terminal_read(h, v))
