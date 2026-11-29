"""TE-style aggregate and expand/combine in NextTransformer's stream-major layout.

Four-stream reductions keep the BF16 boundaries of the native einsums, branch
multiplication and final residual addition. No trainable tensors are added.
"""
import torch
import triton
import triton.language as tl

from .sinkhorn import LogSinkhorn
from nexttransformer.models.backbone import norm


@triton.jit
def _stream_forward(X, A, F, POST, Y, D: tl.constexpr, M: tl.constexpr, BLOCK: tl.constexpr, WRITE: tl.constexpr):
    token, out_stream = tl.program_id(0), tl.program_id(1)
    lane = tl.arange(0, BLOCK)
    streams = tl.arange(0, 4)
    x = tl.load(X + (token*4+streams[:,None])*D+lane[None,:], lane[None,:]<D, 0).to(tl.float32)
    a = tl.load(A + (token*M+out_stream)*4+streams).to(tl.float32)
    mixed = tl.sum(a[:,None]*x, 0).to(tl.bfloat16)
    if WRITE:
        post = tl.load(POST+token*4+out_stream).to(tl.float32)
        f = tl.load(F+token*D+lane, lane<D, 0).to(tl.float32)
        mixed = (mixed.to(tl.float32)+(f*post).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    tl.store(Y + (token*M+out_stream)*D+lane, mixed, lane<D)


@triton.jit
def _stream_grad_x(A, POST, G, DX, DF, D: tl.constexpr, M: tl.constexpr, BLOCK: tl.constexpr, WRITE: tl.constexpr):
    token, src = tl.program_id(0), tl.program_id(1)
    lane = tl.arange(0, BLOCK)
    rows = tl.arange(0, M)
    g = tl.load(G+(token*M+rows[:,None])*D+lane[None,:], lane[None,:]<D, 0).to(tl.float32)
    if src < 4:
        a = tl.load(A+(token*M+rows)*4+src).to(tl.float32)
        dx = tl.sum(g*a[:,None],0)
        tl.store(DX+(token*4+src)*D+lane, dx, lane<D)
    elif WRITE:
        post = tl.load(POST+token*M+rows).to(tl.float32)
        df = tl.sum((g*post[:,None]).to(tl.bfloat16).to(tl.float32),0)
        tl.store(DF+token*D+lane, df,lane<D)


@triton.jit
def _stream_grad_coeff(X, F, G, DA, DP, D: tl.constexpr, M: tl.constexpr, BLOCK: tl.constexpr, WRITE: tl.constexpr):
    token, row = tl.program_id(0), tl.program_id(1)
    lane = tl.arange(0,BLOCK)
    streams = tl.arange(0,4)
    g = tl.load(G+(token*M+row)*D+lane,lane<D,0).to(tl.float32)
    x = tl.load(X+(token*4+streams[:,None])*D+lane[None,:], lane[None,:]<D,0).to(tl.float32)
    tl.store(DA+(token*M+row)*4+streams,tl.sum(x*g[None,:],1))
    if WRITE:
        f = tl.load(F+token*D+lane,lane<D,0).to(tl.float32)
        tl.store(DP+token*M+row,tl.sum((f*g).to(tl.bfloat16).to(tl.float32),0))


class StreamMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, f, post):
        x, a = x.contiguous(), a.contiguous()
        if f is not None:
            f, post = f.contiguous(), post.contiguous()
        b,t,_,d = x.shape
        m = a.size(-2)
        y = x.new_empty((b,t,m,d))
        _stream_forward[(b*t,m)](x,a,f,post,y,d,m,triton.next_power_of_2(d),f is not None,
                                  num_warps=4,enable_fp_fusion=False)
        ctx.save_for_backward(x,a,f,post)
        return y

    @staticmethod
    def backward(ctx, grad):
        x,a,f,post = ctx.saved_tensors
        b,t,_,d=x.shape
        g=grad.contiguous(); m=a.size(-2); write=f is not None
        dx,da=torch.empty_like(x),torch.empty_like(a)
        df=torch.empty_like(f) if write else None
        dp=torch.empty_like(post) if write else None
        block=triton.next_power_of_2(d)
        _stream_grad_x[(b*t,4+int(write))](a,post,g,dx,df,d,m,block,write,num_warps=4,enable_fp_fusion=False)
        _stream_grad_coeff[(b*t,m)](x,f,g,da,dp,d,m,block,write,num_warps=4,enable_fp_fusion=False)
        return dx,da,df,dp


def read(site, streams):
    b,t,n,d = streams.shape
    flat = norm(streams.reshape(b,t,n*d))
    # Preserve the registered activation-precision projection and its layout.
    logits = (flat @ site.projection.to(flat.dtype)).float()
    pre,post,mix = logits.split((n,n,n*n),dim=-1)
    bp,bo,br = site.bias.split((n,n,n*n))
    pre = (site.gates[0]*pre+bp).sigmoid().to(streams.dtype)
    post = (2*(site.gates[1]*post+bo).sigmoid()).to(streams.dtype)
    res = LogSinkhorn.apply((site.gates[2]*mix+br).unflatten(-1,(n,n)),site.iterations).to(streams.dtype)
    streams = streams.contiguous()
    branch = StreamMix.apply(streams,pre.unsqueeze(-2),None,None).squeeze(-2)
    return branch,(streams,res),post


def write(residual, output, weights):
    streams,matrix = residual
    return StreamMix.apply(streams,matrix,output,weights)
