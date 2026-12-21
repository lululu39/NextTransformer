"""Use Flat's fused read with gradients for all 20 control rows."""
import torch
import triton

from nexttransformer.methods.chordres_flat.kernels import Read, _read
from nexttransformer.methods.chordres_update_soft_force import GATE_EPS
from nexttransformer.methods.chordres_update_soft_force.read_kernels import _gate_partials


class GroupRead(Read):
    @staticmethod
    def backward(ctx, dq, dc):
        h, m, weight, controls = ctx.saved_tensors
        k, d = weight.shape
        rows = h.numel() // d
        dh, dm = torch.empty_like(h), torch.empty_like(m)
        dz = weight.new_empty((rows, k + 1))
        _read[(rows,)](h, m, weight, None, None, controls, dq.contiguous(), dc.contiguous(), dh, dm, dz,
                       d, k, triton.next_power_of_2(d), GATE_EPS, True, ctx.single_norm, num_warps=1)

        # Flat's two-limb tensor-core reduction handles up to 16 controls.
        # Each tile carries the same inverse RMS in its final column.
        splits = triton.cdiv(rows, 256)
        parts, biases = [], []
        for chunk in dz[:, :k].split(16, dim=1):
            width = chunk.size(1)
            packed = torch.cat((chunk, dz[:, k:]), dim=1)
            pw = weight.new_empty((splits, width, d))
            pb = weight.new_empty((splits, width))
            _gate_partials[(triton.cdiv(d, 64), splits)](h, packed, pw, pb, rows, d, width, 256, 32, 64)
            parts.append(pw.sum(0))
            biases.append(pb.sum(0))
        return (dh, dm, torch.cat(parts), torch.cat(biases), None)[:len(ctx.needs_input_grad)]
