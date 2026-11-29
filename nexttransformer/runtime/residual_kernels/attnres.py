"""NeMo/nanochat fused block-history attention, using the existing depth queries."""
import torch
from .attnres_triton import attn_res_fwd_triton, attn_res_bwd_triton
from nexttransformer.models.backbone import norm


class DepthMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, prefix, history, ones, query):
        prefix=prefix.contiguous()
        out, stats=attn_res_fwd_triton(prefix,history,ones,query,torch.finfo(torch.float32).eps)
        ctx.save_for_backward(prefix,history,ones,query,stats)
        return out

    @staticmethod
    def backward(ctx, grad):
        prefix,history,ones,query,stats=ctx.saved_tensors
        dp,dh,dq=attn_res_bwd_triton(prefix,history,ones,query,grad.contiguous(),stats)
        return dp,dh,None,dq.to(query.dtype)


def hidden(model, idx):
    starts=set(model.config.attnres_group_starts)
    partial=model._embed_reference(idx)
    b,t,d=partial.shape
    history=partial.new_empty((b*t,0,d))
    # The reference key RMSNorm is unweighted. This tensor is not a parameter.
    ones=partial.new_ones((d,),dtype=torch.float32)
    def mix(query):
        return DepthMix.apply(partial.reshape(b*t,d),history,ones,query.to(partial.dtype)).reshape(b,t,d)
    for k in range(2*model.config.n_layer):
        i=k//2
        h=mix(model.depth_queries[k])
        model._record("depth_read",sublayer=k,sources=history.size(1)+1,tokens=idx.numel())
        boundary=k%2==0 and i in starts
        if boundary:
            history=torch.cat((history,partial.reshape(b*t,1,d)),dim=1)
        out=model._attention_branch(h,idx,i) if k%2==0 else model.transformer.h[i].mlp(norm(h))
        partial=out if boundary else partial+out
    h=mix(model.depth_queries[-1])
    model._record("depth_read",sublayer=2*model.config.n_layer,sources=history.size(1)+1,tokens=idx.numel())
    return h
