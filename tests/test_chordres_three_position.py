import pytest
import torch

from nexttransformer.methods.chordres_three_position import (
    TrajectorySite,
    controls,
    route_reference,
    write_reference,
)
from nexttransformer.methods.chordres_zero import unit_rms


def test_rotating_read_and_independent_write():
    torch.manual_seed(42)
    h = unit_rms(torch.randn(2, 7, 32, dtype=torch.double))
    bank = h.unsqueeze(-2).repeat(1, 1, 3, 1)
    velocity = torch.zeros_like(h)
    force = torch.randn_like(h)
    c = torch.tensor([0.05, 0.05, 0.8, 1.0, 1.2, 0.5, 0.5, 0.5], dtype=h.dtype).expand(
        2, 7, 8
    )
    next_h, next_v = write_reference(bank, velocity, force, c)
    perm = [2, 0, 1]
    p = c.clone()
    p[..., 2:5] = c[..., 2:5][..., perm]
    alt, alt_v = write_reference(bank[..., perm, :], velocity, force, p)
    torch.testing.assert_close(alt, next_h[..., perm, :])
    torch.testing.assert_close(alt_v, next_v)
    assert (next_h[..., 0, :] - next_h[..., 2, :]).norm() > 0.1
    center = unit_rms(next_h.mean(-2))
    torch.testing.assert_close(
        (next_v * center).mean(-1), torch.zeros_like(next_v[..., 0])
    )
    for i in range(3):
        site = TrajectorySite(32, i, False).double()
        q, raw = route_reference(bank, velocity, site.read_bias, site.write_weight)
        torch.testing.assert_close(q, h)
        assert site.read_bias.argmax().item() == i
        assert torch.all(raw == 0)
        coeff = controls(
            torch.zeros(2, 7, 5, dtype=h.dtype),
            raw,
            site.bias,
            site.write_bias,
            site.mix_scales,
        )
        torch.testing.assert_close(coeff[..., 2:5], torch.ones_like(raw))


def test_rotating_read_breaks_write_gradient_symmetry():
    torch.manual_seed(17)
    width = 32
    writer = TrajectorySite(width, 0, False).double()
    reader = TrajectorySite(width, 1, True).double()
    x = unit_rms(torch.randn(4, width, dtype=torch.float64))
    bank = x[:, None].repeat(1, 3, 1)
    v = torch.zeros_like(x)
    force = torch.randn_like(x)
    _, c = writer(bank, v)
    new, nv = write_reference(bank, v, force, c)
    torch.testing.assert_close(new[:, 0], new[:, 1])
    q, _ = reader(new, nv)
    (g,) = torch.autograd.grad((q * force).sum(), writer.write_bias)
    torch.testing.assert_close(g[0], g[2])
    assert (g[0] - g[1]).abs() > 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA BF16")
def test_cuda_three_position_vjp():
    from nexttransformer.methods.chordres_three_position.kernels import (
        Route,
        Write,
        effective_controls,
    )

    dev = torch.device("cuda", torch.cuda.current_device())
    rng = torch.Generator(device=dev).manual_seed(8109 + dev.index)

    def sample(*shape):
        return torch.randn(shape, device=dev, generator=rng)

    def check(fn, ref, inputs):
        args = tuple(x.detach().requires_grad_() for x in inputs)
        expected_args = tuple(x.detach().double().requires_grad_() for x in inputs)
        out = tuple(x for x in fn(*args) if x is not None)
        expected = tuple(x for x in ref(*expected_args) if x is not None)
        upstream = tuple(sample(*x.shape).to(x.dtype) for x in out)
        grad = torch.autograd.grad(out, args, upstream)
        expected_grad = torch.autograd.grad(
            expected, expected_args, tuple(x.double() for x in upstream)
        )
        for a, b in zip((*out, *grad), (*expected, *expected_grad), strict=True):
            error = (a.double() - b).norm() / b.norm().clamp_min(1e-9)
            assert error < 0.012, (a.shape, error.item())

    h = unit_rms(sample(19, 3, 1536)).bfloat16()
    h[0, 1:] = h[0, 0].clone()
    v = sample(19, 1536).bfloat16()
    v[:2].zero_()
    f = sample(19, 1536).bfloat16()
    f[0].zero_()
    f[2:5] *= 0.01
    check(Route.apply, route_reference, (h, v, sample(3), sample(3, 1536) * 0.01))
    c = sample(19, 8) * 0.12 + torch.tensor(
        [0.15, 0.24, 0.7, 1.0, 1.2, 0.5, 0.65, 0.3], device=dev
    )
    check(Write.apply, write_reference, (h, v, f, c))
    check(Write.apply, write_reference, (h, v, f, c[:, :5].contiguous()))

    # Isolate and exercise the training transform and the variable-length CORE
    # transform, including one row, both control widths and heterogeneous batches.
    for k in (2, 5):
        bias, post, scales = sample(k), sample(3), sample(2 if k == 2 else 3)

        def tensor_out(fn):
            return lambda *args: (fn(*args),)

        check(
            tensor_out(effective_controls),
            tensor_out(controls),
            (sample(11, k), sample(11, 3), bias, post, scales),
        )
        with torch.no_grad():
            for i, n in enumerate(
                (1, 2, 41, 63, 64, 65, 88, 91, 93, 109, 112, 116, 127, 128, 2048)
            ):
                z, g = sample(1 + i % 4, n, k), sample(1 + i % 4, n, 3)
                torch.testing.assert_close(
                    effective_controls(z, g, bias, post, scales),
                    controls(z, g, bias, post, scales),
                    rtol=1e-5,
                    atol=2e-6,
                )
