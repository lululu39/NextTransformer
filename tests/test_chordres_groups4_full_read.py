from dataclasses import replace

import pytest
import torch

from nexttransformer.methods.chordres_channel_groups4 import GroupedSite
from nexttransformer.methods.chordres_groups4_full_read import (
    FullReadSite,
    coefficients,
    reference_projection,
)
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model


def test_only_conditioning_weights_expand_and_zero_start_matches():
    cfg = debug_config("chordres_groups4_full_read", width=64)
    full = build_model(cfg, seed=42)
    local = build_model(
        replace(cfg, method="chordres_channel_groups4_beta_ladder"), seed=42
    )
    local_params = dict(local.named_parameters())
    assert set(dict(full.named_parameters())) == set(local_params)
    for name, param in full.named_parameters():
        p = local_params[name]
        if name.endswith(".token_weight"):
            assert param.shape == (*p.shape[:-1], 4 * p.size(-1))
            assert (param == 0).all() and (p == 0).all()
        else:
            assert torch.equal(param, p), name
    ids = torch.arange(cfg.sequence_len).unsqueeze(0)
    torch.testing.assert_close(full(ids), local(ids), rtol=0, atol=0)


def test_full_input_contains_the_local_controller_and_can_read_other_groups():
    gen = torch.Generator().manual_seed(187)
    h = torch.randn(3, 4, 16, generator=gen, dtype=torch.double)
    v = torch.randn(h.shape, generator=gen, dtype=torch.double)
    for terminal in (False, True):
        local, full = (
            GroupedSite(64, terminal).double(),
            FullReadSite(64, terminal).double(),
        )
        with torch.no_grad():
            local.token_weight.normal_(generator=gen)
            for i in range(4):
                full.token_weight[i, :, 16 * i : 16 * (i + 1)].copy_(
                    local.token_weight[i]
                )
        for a, b in zip(local(h, v), full(h, v), strict=True):
            torch.testing.assert_close(a, b)
        with torch.no_grad():
            full.token_weight[0, 0, 32:48].fill_(1.0)
        swapped = h.clone()
        swapped[:, 2] *= -1.0
        c = full(h, v)[1]
        other = full(swapped, v)[1]
        assert not torch.equal(c[:, 0, 0], other[:, 0, 0])
        torch.testing.assert_close(local(h, v)[1][:, 0], local(swapped, v)[1][:, 0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA BF16")
def test_full_read_cuda_vjp_and_variable_lengths():
    from nexttransformer.methods.chordres_groups4_full_read.kernels import (
        FullProjection,
        Preview,
        effective_controls,
    )

    dev = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=dev).manual_seed(3812 + dev.index)

    def draw(*shape):
        return torch.randn(shape, device=dev, generator=gen)

    def accurate(value, expected, tol):
        rel = (
            value.double() - expected.double()
        ).norm() / expected.double().norm().clamp_min(1e-10)
        assert torch.isfinite(value).all() and rel < tol, (value.shape, rel.item())

    for k in (3, 6):
        h = draw(2, 137, 4, 384).bfloat16()
        h[:, 0, 0] = 0
        w = draw(4, k, 1536) * 0.012
        h.requires_grad_()
        w.requires_grad_()
        z = FullProjection.apply(h, w)
        h64 = h.detach().double().requires_grad_()
        w64 = w.detach().double().requires_grad_()
        expected = reference_projection(h64, w64)
        probe = draw(*z.shape)
        g = torch.autograd.grad(z, (h, w), probe)
        ref = torch.autograd.grad(expected, (h64, w64), probe.double())
        accurate(z, expected, 1e-4)
        accurate(g[0], ref[0], 0.007)
        accurate(g[1], ref[1], 1e-4)
        args = tuple(
            x.detach().requires_grad_()
            for x in (z, draw(4, k) * 0.2, draw(4, 2 if k == 3 else 3) * 0.3)
        )
        refargs = tuple(x.detach().double().requires_grad_() for x in args)
        c = effective_controls(*args)
        c64 = coefficients(*refargs)
        up = draw(*c.shape)
        accurate(c, c64, 2e-5)
        for a, b in zip(
            torch.autograd.grad(c, args, up),
            torch.autograd.grad(c64, refargs, up.double()),
            strict=True,
        ):
            accurate(a, b, 2e-4)
        v = draw(*h.shape).bfloat16().requires_grad_()
        mu = draw(*h.shape[:-1]).requires_grad_()
        q = Preview.apply(h, v, mu)
        v64 = v.detach().double().requires_grad_()
        mu64 = mu.detach().double().requires_grad_()
        offset = mu64.unsqueeze(-1) * v64
        rounded = (
            ((h64 + offset) * (1 + offset.square().mean(-1, keepdim=True)).rsqrt())
            .bfloat16()
            .double()
        )
        q64 = (
            rounded
            * (
                rounded.square().mean(-1, keepdim=True) + torch.finfo(torch.float32).eps
            ).rsqrt()
        )
        up = draw(*h.shape).bfloat16()
        accurate(q, q64, 0.006)
        for a, b in zip(
            torch.autograd.grad(q, (h, v, mu), up),
            torch.autograd.grad(q64, (h64, v64, mu64), up.double()),
            strict=True,
        ):
            accurate(a, b, 0.012)
        with torch.no_grad():
            for i, length in enumerate(
                (1, 2, 41, 63, 64, 65, 88, 91, 93, 109, 112, 116, 127, 128, 2048)
            ):
                hh = draw(1 + i % 4, length, 4, 384).bfloat16()
                vv = draw(*hh.shape).bfloat16()
                zz = FullProjection.apply(hh, w)
                cc = effective_controls(zz, args[1], args[2])
                torch.testing.assert_close(
                    cc, coefficients(zz, args[1], args[2]), rtol=1e-5, atol=2e-6
                )
                q = Preview.apply(hh, vv, cc[..., 0].contiguous())
                assert torch.isfinite(q).all()
