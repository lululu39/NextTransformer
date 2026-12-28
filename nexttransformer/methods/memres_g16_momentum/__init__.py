"""VelRes (Velocity Residual) with per-token retention gates over channel groups."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.models.lm import ReferenceLM

GATE_EPS = 1e-6
DUAL_G16_ROWS = 3 + 2 * 16
FOUR_BAND = tuple(rate for rate in (.2, .4, .6, .8) for _ in range(4))
frozen = ("resid_lambdas", "x0_lambdas", "backout_lambda")


def reference_read(h, memory, weight, bias, readout=False, relative_mu=False, softmax_read=False,
                   velocity_tau=0., bounded_steps=False, query_read=False, signed_read=False, defer_norm=False, write_start=3):
    """Normalize the gate input and the lookahead separately, once each."""
    x = h.to(weight.dtype)
    h2 = x.square().mean(-1, keepdim=True)
    inv = (h2 + GATE_EPS).rsqrt()
    m = memory.to(x.dtype)
    if query_read:
        # Reuse the gate row as a shared, unscaled query. Only this row sees v.
        h_unit = x * h2.clamp_min(1e-12).rsqrt()
        v_unit = m * (m.square().mean(-1, keepdim=True) + velocity_tau**2).rsqrt()
        z = F.linear(v_unit - h_unit, weight[:1], bias[:1])
        if weight.size(0) > 1:
            z = torch.cat((z, F.linear(x, weight[1:]) * inv + bias[1:]), -1)
    else:
        z = F.linear(x, weight) * inv + bias
    steps = 2 * z[..., 1:write_start].sigmoid() if bounded_steps else F.softplus(z[..., 1:write_start])
    if weight.size(0) == DUAL_G16_ROWS:
        mu = z[..., :1]
        controls = torch.cat((mu, steps, z[..., write_start:].sigmoid()), -1)
    elif weight.size(0) <= write_start or readout:
        mu = z[..., :1]
        # The optional readout row uses the same scale as mu.
        controls = torch.cat((mu, steps, z[..., write_start:]) if readout else (mu, steps), -1)
    else:
        # Keep the two original logit views for the reference backward and cost trace.
        controls = torch.cat((z[..., :1], steps, z[..., write_start:write_start + 1].sigmoid(), z[..., write_start + 1:]), -1)
        mu = z[..., :1]
    if signed_read:
        mu = 2 * torch.tanh(mu * .5)
        controls = torch.cat((mu, controls[..., 1:]), -1)
        h_unit = x * h2.clamp_min(1e-12).rsqrt()
        v_soft = m * (m.square().mean(-1, keepdim=True) + velocity_tau**2).rsqrt()
        raw = h_unit + mu * v_soft
    elif softmax_read:
        # One logit suffices for softmax([0, z]). An empty velocity reads h alone.
        alpha = mu.sigmoid()
        controls = torch.cat((alpha, controls[..., 1:]), -1)
        if not query_read:
            m2 = m.square().mean(-1, keepdim=True)
            h_unit = x * h2.clamp_min(1e-12).rsqrt()
            denom = m2 + velocity_tau**2 if velocity_tau else m2.clamp_min(1e-12)
            v_unit = m * denom.rsqrt()
        raw = (1 - alpha) * h_unit + alpha * v_unit
        if not velocity_tau:
            raw = torch.where(m2 > 0, raw, h_unit)
    elif relative_mu:
        # Rescale the read only. The branch and both writes keep the original state.
        m2 = m.square().mean(-1, keepdim=True)
        ratio = h2.clamp_min(1e-12).sqrt() * m2.clamp_min(1e-12).rsqrt()
        mu = mu * torch.where((h2 > 0) & (m2 > 0), ratio, 0.)
        raw = x + mu * m
    else:
        raw = x + mu * m
    # On MoE, the native learned RMSNorm is the only normalization of the mixture.
    q = raw if defer_norm else raw * raw.square().mean(-1, keepdim=True).clamp_min(1e-12).rsqrt()
    return q.to(h.dtype), controls


def reference_write(h, memory, force, controls, eta_first, fixed_beta=None, beta_scale=1., write_start=3):
    """Add the same FP32 step to the position and, scaled by eta, to retained memory."""
    f, m = force.to(controls.dtype), memory.to(controls.dtype)
    if write_start == 2:
        step = controls[..., 1:2] * f
    else:
        perp, par = controls[..., 1:3].split(1, -1)
        along = (f * m).mean(-1, keepdim=True) / m.square().mean(-1, keepdim=True).clamp_min(1e-12)
        step = perp * f + ((par - perp) * along) * m
    position = h.to(step.dtype) + step
    x = position.to(h.dtype)
    if controls.size(-1) == write_start:
        return x, None
    if fixed_beta is not None:
        velocity = controls[..., write_start:write_start + 1] * step
        return x, (velocity + m if fixed_beta else velocity).to(memory.dtype)
    if controls.size(-1) == write_start + 1:
        # ReferenceLM._readout applies the existing final RMSNorm.
        return (x + controls[..., write_start:write_start + 1] * m).to(h.dtype), None
    if controls.size(-1) == DUAL_G16_ROWS:
        beta, alpha = controls[..., 3:].chunk(2, -1)
        velocity = (beta[..., None] * m.unflatten(-1, (16, -1))
                    + alpha[..., None] * step.unflatten(-1, (16, -1)))
        return x, velocity.flatten(-2).to(memory.dtype)
    # The projected G16 variants append a single logit to the 20 native controls.
    projected = controls.size(-1) == 21
    if projected:
        strength = controls[..., -1:].sigmoid()
        controls = controls[..., :-1]
    if eta_first:
        eta = controls[..., write_start:write_start + 1]
        beta = controls[..., write_start + 1:].sigmoid()
    else:
        beta = torch.cat((controls[..., write_start:write_start + 1], controls[..., write_start + 2:].sigmoid()), -1)
        eta = controls[..., write_start + 1:write_start + 2].sigmoid()
    if beta_scale != 1.:
        beta = beta * beta_scale
    prior = m * beta.repeat_interleave(h.size(-1) // beta.size(-1), -1)
    candidate = prior + eta * step
    if projected:
        xx = position.square().sum(-1, keepdim=True)
        radial = (candidate * position).sum(-1, keepdim=True) / torch.where(xx > 0, xx, 1.)
        candidate = candidate - strength * radial * position
    return x, candidate.to(memory.dtype)


class MomentumSite(nn.Module):
    """One sublayer. Velocity writes use dynamic gates, static gates or a fixed retention endpoint."""

    write_groups = 1

    def __init__(self, width, rates=(), static_beta=False, *, fixed_beta=None, beta_scale=1., project=False,
                 readout=False, relative_mu=False, unsplit=False,
                 softmax_read=False, velocity_tau=0., bounded_steps=False, query_read=False, signed_read=False, defer_norm=False):
        super().__init__()
        if fixed_beta is not None and (fixed_beta not in (0, 1) or rates or static_beta or readout):
            raise ValueError("Fixed retention must be 0 or 1 and replaces the beta gates")
        if unsplit and (not signed_read or static_beta or project or (rates and len(rates) != 16)):
            raise ValueError("Unsplit VelRes uses the signed read and fixed or dynamic G16 retention")
        # μ, then one or two position gains, then the unchanged write controls.
        if self.write_groups > 1 and (not signed_read or unsplit or static_beta or project
                                      or fixed_beta is not None or (rates and len(rates) != self.write_groups)):
            raise ValueError("Grouped velocity writes require aligned signed G16 controls")
        self.write_start = 2 if unsplit else 3
        self.fixed_beta = fixed_beta
        self.beta_scale = beta_scale
        self.writes_velocity = bool(rates) or fixed_beta is not None
        self.rates = rates
        self.static_beta = static_beta and bool(rates)
        if project and (len(rates) != 16 or static_beta):
            raise ValueError("The projection uses the dynamic G16 layout")
        if readout and rates:
            raise ValueError("Only the final position-only site can read velocity into the output")
        self.project = project
        self.readout = readout
        self.relative_mu = relative_mu
        self.softmax_read = softmax_read
        self.velocity_tau = velocity_tau
        self.bounded_steps = bounded_steps
        self.query_read = query_read
        self.signed_read = signed_read
        self.defer_norm = defer_norm
        if defer_norm and not signed_read:
            raise ValueError("Only the signed read delegates to a native RMSNorm")
        if signed_read and (softmax_read or relative_mu or query_read or velocity_tau <= 0):
            raise ValueError("Signed reads use a soft velocity and a position-only gate")
        self.post_write_read = readout and (softmax_read or signed_read)
        if query_read and not (softmax_read and velocity_tau > 0 and bounded_steps and not project and not static_beta):
            raise ValueError("Shared queries require the bounded soft-velocity layout")
        # Keep parameter names, registration order and gate rows of the trained checkpoints.
        write_rows = self.write_groups if self.writes_velocity else 0
        rows = self.write_start + write_rows + (0 if self.static_beta else len(rates)) + int(project) + int(readout)
        self.mu = nn.Parameter(torch.empty(1))
        self.steps = nn.Parameter(torch.empty(self.write_start - 1))
        self.token_weight = nn.Parameter(torch.empty(rows, width))
        # The query rows are direct dot products. Keep the step and write scales.
        n_scales = 1 + int(self.writes_velocity) if query_read else (3 if self.writes_velocity or readout else 2)
        # The grouped write learns its own modulation scale, independent of retention.
        self.mix_scales = nn.Parameter(torch.empty(n_scales + int(write_rows > 1)))
        if self.writes_velocity:
            self.write_bias = nn.Parameter(torch.empty(write_rows + len(rates) + int(project)))
        if readout:
            self.gamma_bias = nn.Parameter(torch.empty(1))
        self.reset_parameters()

    @property
    def eta_first(self):
        # Dynamic G16 stores beta[0], eta, beta[1:] after the read and gain rows.
        # The smaller projections and static control store eta before all betas.
        return len(self.rates) != 16 or self.static_beta

    @torch.no_grad()
    def reset_parameters(self):
        self.mu.zero_()
        # Invert the activation so each gain starts at 0.05.
        self.steps.fill_(math.log(.05 / 1.95) if self.bounded_steps else math.log(math.expm1(.05)))
        self.token_weight.zero_()
        self.mix_scales.fill_(.01)
        if self.readout:
            self.gamma_bias.zero_()
        if self.writes_velocity:
            # Rates are desired initial retentions, including 1 at the midpoint of (0, 2).
            logits = [math.log(p / (self.beta_scale - p)) for p in self.rates]
            if self.write_groups == 1:
                logits.insert(0 if self.eta_first else 1, 0.)
            else:
                alpha = (math.sqrt(1. - p * p) for p in self.rates)
                logits.extend(math.log(a / (1. - a)) for a in alpha)
            if self.project:
                logits.append(0.)  # sigmoid(0) = 0.5
            self.write_bias.copy_(self.write_bias.new_tensor(logits))

    def forward(self, h, memory, *, for_write=False):
        """Return the state views as well when the caller will perform a residual write."""
        use_cuda = h.is_cuda and h.dtype == torch.bfloat16
        fuse = (for_write and use_cuda and self.training and torch.is_grad_enabled()
                and memory.dtype == h.dtype and memory is not h and h.numel() > 0)
        # Sum gradients of shared scales in FP32 before rounding back to BF16.
        promote = fuse or (use_cuda and self.defer_norm)
        mix = self.mix_scales.float() if promote else self.mix_scales
        scales = [mix[:1].expand(2)] if self.query_read else [mix[:1], mix[1:2].expand(self.write_start - 1)]
        biases = [self.mu, self.steps]
        if self.writes_velocity:
            count = self.token_weight.size(0) - self.write_start
            scales.append(mix[-1:].expand(count))
            biases.append(self.write_bias[:count])
        elif self.readout and not self.post_write_read:
            scales.append(mix[2:])
            biases.append(self.gamma_bias)
        scale = torch.cat(scales)[:, None]
        bias = torch.cat(biases)
        # VelRes uses the last projection row only after the MLP writes its position.
        weight = self.token_weight[:self.write_start] if self.post_write_read else self.token_weight
        if self.query_read:
            if use_cuda:
                weight = weight.float()
            weight = torch.cat((weight[:1], weight[1:] * scale), 0)
            q, controls, h, memory = self._query(h, memory, weight, bias)
        elif fuse:
            from .fused_backward import ReadForWrite
            # BF16-sharded sites also form the control projection in FP32.
            weight = weight.float() * scale
            q, controls, h, memory = ReadForWrite.apply(
                h, memory, weight.contiguous(), bias.float(), self.readout, self.relative_mu, self.softmax_read, self.velocity_tau,
                self.bounded_steps, False, self.signed_read, self.defer_norm, self.write_start,
            )
        else:
            weight = (weight.float() if promote else weight) * scale
            if promote:
                bias = bias.float()
            read = reference_read
            if use_cuda:
                from .kernels import Read
                read = Read.apply
            q, controls = read(h, memory, weight, bias, self.readout, self.relative_mu, self.softmax_read,
                               self.velocity_tau, self.bounded_steps, False, self.signed_read, self.defer_norm, self.write_start)
        if self.static_beta:
            controls = torch.cat((controls, self.write_bias[1:].expand(*controls.shape[:-1], -1)), -1)
        return (q, controls, h, memory) if for_write else (q, controls)

    def _query(self, h, memory, weight, bias):
        args = (self.readout, False, True, self.velocity_tau, True, True)
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .fused_backward import ReadForWrite
            return ReadForWrite.apply(h, memory, weight.contiguous(), bias.float(), *args)
        q, c = reference_read(h, memory, weight, bias, *args)
        return q, c, h, memory

    def terminal_read(self, h, memory):
        """Use the updated position for both the final gate and the value."""
        read = reference_read
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import Read
            read = Read.apply
        weight = self.token_weight[self.write_start:]
        dtype = torch.float32 if h.dtype == torch.bfloat16 else weight.dtype
        if self.query_read:
            return self._query(h, memory, weight.to(dtype), self.gamma_bias.to(dtype))[0]
        weight = weight.to(dtype) * self.mix_scales[2:].to(dtype)
        return read(h, memory, weight, self.gamma_bias.to(dtype), False, False, self.softmax_read,
                    self.velocity_tau, False, False, self.signed_read, self.defer_norm)[0]

    def step(self, h, memory, branch, *args, next_site=None, **kwargs):
        """Run one attention or FFN branch and route both state gradients through its read."""
        q, controls, h, memory = self(h, memory, for_write=True)
        force = branch(q, *args, **kwargs)
        return self.write(h, memory, force, controls, next_site)

    def write(self, h, memory, force, controls, next_site=None):
        write = reference_write
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import Write
            write = Write.apply
        position, velocity = write(h, memory, force, controls, self.eta_first, self.fixed_beta, self.beta_scale, self.write_start)
        if self.post_write_read:
            return self.terminal_read(position, memory), None
        return position, velocity


def _embedding_reset_by_shell():
    """The native shell seeds embeddings. Skip the plugin pass's extra random draw."""


class GroupMomentum(ReferenceLM):
    site_type = MomentumSite
    rates = FOUR_BAND
    static_beta = False
    unsplit = False
    fixed_beta = None
    beta_scale = 1.
    project_velocity = False
    velocity_readout = False
    relative_mu = False
    softmax_read = False
    velocity_tau = 0.
    bounded_steps = False
    query_read = False
    signed_read = False

    def __init__(self, config):
        super().__init__(config)
        if config.width % len(self.rates):
            raise ValueError("Memory groups must partition the channel dimension")
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                module.reset_parameters = _embedding_reset_by_shell
        count = 2 * len(self.transformer.h)
        rates = self.rates if self.fixed_beta is None else ()
        self.residual_maps = nn.ModuleList(
            self.site_type(config.width, rates if i < count - 1 else (), self.static_beta,
                         unsplit=self.unsplit, fixed_beta=self.fixed_beta if i < count - 1 else None,
                         beta_scale=self.beta_scale if i < count - 1 else 1.,
                         project=self.project_velocity and i < count - 1,
                         readout=self.velocity_readout and i == count - 1,
                         relative_mu=self.relative_mu, softmax_read=self.softmax_read,
                         velocity_tau=self.velocity_tau, bounded_steps=self.bounded_steps,
                         query_read=self.query_read, signed_read=self.signed_read)
            for i in range(count)
        )

    def _ordinary_hidden(self, idx):
        h = self._embed_reference(idx)
        memory = torch.zeros_like(h)

        length, depth = idx.size(1), self.config.n_layer
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, depth)
            attn, mlp = self.residual_maps[2 * i], self.residual_maps[2 * i + 1]
            h, memory = attn.step(h, memory, layer.attn, ve, cos_sin, window, None, next_site=mlp)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", residual=self.config.method)
            following = self.residual_maps[2 * i + 2] if i + 1 < depth else None
            h, memory = mlp.step(h, memory, layer.mlp, next_site=following)
        return h, None


model = GroupMomentum
