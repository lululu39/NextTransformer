import pytest
import torch

from nexttransformer.methods.chordres_channel_groups4_beta_ladder import GroupedSite
from nexttransformer.methods.chordres_update_soft_force import token_reference_write
from nexttransformer.methods.chordres_update_soft_force import unit_rms


def test_group_local_update_and_lookahead():
    torch.manual_seed(310)
    site = GroupedSite(64, False).double()
    with torch.no_grad():
        site.bias[:, 0].fill_(0.5)
        site.token_weight.normal_()
    h = unit_rms(torch.randn(7, 4, 16, dtype=torch.double))
    v = torch.randn_like(h)
    v -= (h * v).mean(-1, keepdim=True) * h
    f = torch.randn_like(h)

    def step(h, v, f):
        q, c = site(h, v)
        return q, *token_reference_write(h, v, f, c)

    q, n, nv = step(h, v, f)
    torch.testing.assert_close(n.square().mean(-1), torch.ones_like(n[..., 0]))
    torch.testing.assert_close((n * nv).mean(-1), torch.zeros_like(n[..., 0]))
    other = f.clone()
    other[:, 1] *= 7
    alt_h = h.clone()
    alt_h[:, 1] *= -1
    alt_v = v.clone()
    alt_v[:, 1] *= -2
    alt = step(alt_h, alt_v, other)
    for base, new in zip((q, n, nv), alt, strict=True):
        assert torch.equal(base[:, [0, 2, 3]], new[:, [0, 2, 3]])
        assert not torch.equal(base[:, 1], new[:, 1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA BF16")
@pytest.mark.parametrize("groups,width", [(4, 384), (4, 256), (1, 1024)])
def test_cuda_per_group_parity(groups, width):
    from nexttransformer.methods.chordres_channel_groups4_beta_ladder.kernels import GroupedRead
    from nexttransformer.methods.chordres_update_soft_force.read_kernels import TokenRead
    from nexttransformer.methods.chordres_update_soft_force.kernels import (
        SoftUpdateWrite,
    )

    dev = torch.device("cuda", torch.cuda.current_device())
    rng = torch.Generator(device=dev).manual_seed(3350 + dev.index)

    def draw(*shape):
        return torch.randn(shape, device=dev, generator=rng)

    def independent_heads(h, v, f, w, b, s):
        values = []
        for i in range(groups):
            hi, vi, fi = [a[..., i, :].contiguous() for a in (h, v, f)]
            q, c = TokenRead.apply(
                hi,
                vi,
                w[i],
                b[i, :1],
                b[i, 1:3],
                b[i, 3:4] if b.size(1) == 6 else None,
                b[i, 4:6] if b.size(1) == 6 else None,
                s[i],
            )
            n, nv = SoftUpdateWrite.apply(hi, vi, fi, c)
            values.append((q, c, n, nv))
        return tuple(torch.stack(group, -2) for group in zip(*values))

    def fused(h, v, f, w, b, s):
        q, c = GroupedRead.apply(h, v, w, b, s)
        n, nv = SoftUpdateWrite.apply(h, v, f, c)
        return q, c, n, nv

    for k in (3, 6):
        h = unit_rms(draw(2, 137, groups, width)).bfloat16()
        v = draw(*h.shape).bfloat16()
        v[:, 0] = 0
        f = draw(*h.shape).bfloat16()
        f[:, 1] = 0
        args = (
            h,
            v,
            f,
            draw(groups, k, width) * 0.02,
            draw(groups, k) * 0.3,
            draw(groups, 2 if k == 3 else 3) * 0.15,
        )
        a = tuple(x.detach().requires_grad_() for x in args)
        b = tuple(x.detach().requires_grad_() for x in args)
        got, expected = fused(*a), independent_heads(*b)
        for x, y in zip(got, expected, strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        upstream = tuple(draw(*x.shape).to(x.dtype) for x in got)
        actual = torch.autograd.grad(got, a, upstream)
        wanted = torch.autograd.grad(expected, b, upstream)
        for x, y in zip(actual, wanted, strict=True):
            torch.testing.assert_close(x, y, rtol=2e-4, atol=2e-4)

        with torch.no_grad():
            w, bias, scales = args[-3:]
            for j, t in enumerate(
                (1, 2, 41, 63, 64, 65, 88, 91, 93, 109, 112, 116, 127, 128, 2048)
            ):
                hh = draw(1 + j % 4, t, groups, width).bfloat16()
                vv = draw(*hh.shape).bfloat16()
                q, c = GroupedRead.apply(hh, vv, w, bias, scales)
                assert torch.isfinite(q).all() and torch.isfinite(c).all()
