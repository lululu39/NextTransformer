"""Bounded three-velocity Chord screen and pairwise velocity diagnostics."""
import torch
from torch.nn import functional as F

from launch.chord_screen import install_screen


def measure_streams(evaluate):
    def measured(model, *args, **kwargs):
        if kwargs["rank"] != 0:
            return evaluate(model,*args,**kwargs)
        samples, handles = [], []
        def sample(module, inputs, output):
            v = inputs[1].detach()[:, ::32].float()
            c = output[1].detach()[:, ::32, 3:6].float()
            valid = v.square().sum(-1) > 0
            values = []
            for i,j in ((0,1),(0,2),(1,2)):
                keep = valid[...,i] & valid[...,j]
                cos = F.cosine_similarity(v[...,i,:],v[...,j,:],dim=-1)
                values.extend(((cos*keep).sum(), keep.sum()))
            samples.append(torch.cat((torch.stack(values), c.mean((0,1)))))
            handles[len(samples)-1].remove()
        handles.extend(site.register_forward_hook(sample) for site in model.residual_maps)
        try:
            result = evaluate(model,*args,**kwargs)
        finally:
            for handle in handles:
                handle.remove()
        summary = torch.stack(samples)
        for pair,name in enumerate(("fast_mid","fast_slow","mid_slow")):
            count = summary[:,2*pair+1].sum().item()
            if count:
                result["velocity_cos_"+name] = summary[:,2*pair].sum().item()/count
        for i,name in enumerate(("fast","mid","slow")):
            result["velocity_route_"+name] = summary[:,6+i].mean().item()
        return result
    return measured


def install(trainer,target_step=2000):
    install_screen(trainer,target_step,measure_streams)
