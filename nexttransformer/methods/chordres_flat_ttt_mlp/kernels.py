"""Warp-local 16x8 fast MLP. One block owns one token and one warp owns a group."""
from functools import lru_cache

import torch

from nexttransformer.methods.chordres_flat_ttt_mlp import GROUP, LOSS_DIVISOR
from nexttransformer.methods.chordres_update_soft_force import FORCE_TAU, GATE_EPS


# The two halves of a tile hold rows 0..7 and 8..15. For weights they
# hold A and B. Lane 4*r+c owns columns 2*c and 2*c+1 of each half.
_HEADER = r"""
#define DEV __device__ __forceinline__
struct Tile {
    float x, y, z, w;
};
DEV Tile operator+(Tile a, Tile b) { return {a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w}; }
DEV Tile operator-(Tile a, Tile b) { return {a.x-b.x,a.y-b.y,a.z-b.z,a.w-b.w}; }
DEV Tile operator*(Tile a, Tile b) { return {a.x*b.x,a.y*b.y,a.z*b.z,a.w*b.w}; }
DEV Tile operator*(float k, Tile a) { return {k*a.x,k*a.y,k*a.z,k*a.w}; }
DEV float sigmoid(float x) { return 1.f/(1.f+__expf(-x)); }
DEV Tile sigmoid(Tile a) { return {sigmoid(a.x),sigmoid(a.y),sigmoid(a.z),sigmoid(a.w)}; }

DEV unsigned pack(float x, float y) {
    unsigned v;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(y), "f"(x));
    return v;
}
DEV Tile load(const unsigned *ptr) {
    unsigned a = ptr[0], b = ptr[32];
    return {__uint_as_float(a<<16), __uint_as_float(a & 0xffff0000u),
            __uint_as_float(b<<16), __uint_as_float(b & 0xffff0000u)};
}
DEV void store(unsigned *ptr, Tile a) {
    ptr[0] = pack(a.x,a.y);
    ptr[32] = pack(a.z,a.w);
}
DEV unsigned transpose(unsigned a) {
    unsigned r;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(a));
    return r;
}

// 16x8 @ 8x8. The second operand of mma is column-major.
template<bool B, bool Trans=false>
DEV Tile right(Tile x, Tile weights) {
    unsigned v = B ? pack(weights.z,weights.w) : pack(weights.x,weights.y);
    Tile y;
    asm("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {0f00000000,0f00000000,0f00000000,0f00000000};"
        : "=f"(y.x),"=f"(y.y),"=f"(y.z),"=f"(y.w)
        : "r"(pack(x.x,x.y)), "r"(pack(x.z,x.w)), "r"(Trans ? v : transpose(v)));
    return y;
}

// The top half is x^T @ y. The unused bottom half shares the same inputs.
DEV Tile cross(Tile x, Tile y) {
    unsigned a = transpose(pack(x.x,x.y)), b = transpose(pack(x.z,x.w));
    Tile r;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%4,%5,%5}, {%6,%7}, {0f00000000,0f00000000,0f00000000,0f00000000};"
        : "=f"(r.x),"=f"(r.y),"=f"(r.z),"=f"(r.w)
        : "r"(a),"r"(b),"r"(transpose(pack(y.x,y.y))),"r"(transpose(pack(y.z,y.w))));
    return r;
}
DEV Tile stack(Tile a, Tile b) { return {a.x,a.y,b.x,b.y}; }

DEV float warp_sum(float x) {
    #pragma unroll
    for (int i=16; i; i>>=1) x += __shfl_xor_sync(0xffffffffu,x,i);
    return x;
}
DEV float sum(Tile t) {
    float x = warp_sum((t.x+t.y)+(t.z+t.w));
    if (blockDim.x==32) return x;
    __shared__ float part[32];
    int lane = threadIdx.x % 32;
    if (!lane) part[threadIdx.x / 32] = x;
    __syncthreads();
    float v = lane < blockDim.x / 32 ? part[lane] : 0.f;
    __syncthreads();
    return warp_sum(v);
}
"""

_BODY = r"""
extern "C" __global__ void fast_mlp(
    const unsigned *H, const unsigned *M, unsigned *P, const unsigned *Z,
    float *C, unsigned *HN, unsigned *MN, const unsigned *GH, const unsigned *GM,
    unsigned *DH, unsigned *DM, unsigned *DP, unsigned *DZ, float *DC) {
    const int n = blockIdx.x;
    const int d = blockDim.x * 4;
    const int idx = n*(d/2) + (threadIdx.x/32)*64 + threadIdx.x%32;
    const Tile one = {1.f,1.f,1.f,1.f};
    Tile h = load(H+idx), m = load(M+idx);
    float inv = rsqrtf(sum(h*h)/d + EPS);
    Tile x = inv*h;
    Tile t = x + right<false>(x,m);
    Tile s = sigmoid(t), hidden = t*s, slope = s*(one + t*(one-s));
    if (!WRITE) {
        if (!BWD) {
            store(P+idx, right<true>(hidden,m));
        } else {
            Tile dp = load(DP+idx);
            Tile dt = right<true,true>(dp,m)*slope;
            Tile dx = dt + right<false,true>(dt,m);
            store(DM+idx, stack(cross(x,dt),cross(hidden,dp)));
            store(DH+idx, inv*(dx - (sum(x*dx)/d)*x));
        }
        return;
    }
    C += 5*n;
    float perp = C[1], diff = C[2]-perp, beta = C[3];
    float eta = sigmoid(C[4]), rate = eta / DIVISOR;
    Tile p = load(P+idx), z = load(Z+idx);
    float scale = rsqrtf(sum(z*z)/d + TAU2);
    Tile f = scale*z;
    float pp = sum(p*p)/d, den = fmaxf(pp,1.e-12f);
    float along = (sum(f*p)/d)/den;
    Tile step = perp*f + (diff*along)*p;
    Tile e = p-step, j = right<true,true>(e,m);
    if (!BWD) {
        Tile grad = stack(cross(x,j*slope),cross(hidden,e));
        store(HN+idx,h+step);
        store(MN+idx,beta*m-rate*grad);
        return;
    }
    // VJP of the local gradients, including the second derivative of SiLU.
    Tile gh = load(GH+idx), u = load(GM+idx);
    Tile r = right<false>(x,u), dj = r*slope;
    Tile curvature = s*(one-s)*(2.f*one + t*(one-2.f*s));
    Tile dt = r*j*curvature + right<true,true>(e,u)*slope;
    Tile dx = right<false,true>(j*slope,u) + dt + right<false,true>(dt,m);
    Tile dm = beta*u - rate*stack(cross(x,dt),cross(dj,e));
    Tile de = right<true>(dj,m) + right<true>(hidden,u);
    store(DM+idx,dm);
    store(DH+idx,gh - (rate*inv)*(dx - (sum(dx*x)/d)*x));
    // E = P - U. The target participates in the outer gradient.
    Tile ds = gh + rate*de;
    float sp = sum(ds*p), coeff = diff*(sp/d)/den;
    Tile df = perp*ds + coeff*p;
    Tile dp = (diff*along)*ds + coeff*(f - (pp>=1.e-12f ? 2.f*along : 0.f)*p) - rate*de;
    store(DP+idx,dp);
    store(DZ+idx,scale*(df - (sum(df*f)/d)*f));
    float sf = sum(ds*f);
    float dbeta = sum(u*m);
    float dlogit = -rate*(1.f-eta)*sum(de*e);
    if (!threadIdx.x) {
        DC += 5*n;
        DC[0]=0.f; DC[1]=sf-along*sp; DC[2]=along*sp; DC[3]=dbeta; DC[4]=dlogit;
    }
}
"""


@lru_cache(maxsize=None)
def _kernel(device, write, backward):
    flags = [f"-DWRITE={int(write)}", f"-DBWD={int(backward)}", f"-DDIVISOR={LOSS_DIVISOR}.f",
             f"-DEPS={GATE_EPS}f", f"-DTAU2={FORCE_TAU**2}f"]
    return torch.cuda._compile_kernel(_BODY, "fast_mlp", header_code=_HEADER, nvcc_options=flags)


def _run(h, m, p, z=None, c=None, hn=None, mn=None, gh=None, gm=None,
         dh=None, dm=None, dp=None, dz=None, dc=None):
    d = h.size(-1)
    if not d or d % GROUP or d > 32 * GROUP:
        raise ValueError("Expected 1 to 32 complete groups of 128 channels")
    if dh is None:
        for v in (h, m) if z is None else (h, m, p, z):
            if v.dtype != torch.bfloat16 or v.device != h.device or v.shape != h.shape:
                raise ValueError("Fast MLP expects matching BF16 state and activation tensors")
        if c is not None and (c.dtype != torch.float32 or c.device != h.device or c.shape != (*h.shape[:-1], 5)):
            raise ValueError("Expected five FP32 token controls")
    args = [h, m, p, z, c, hn, mn, gh, gm, dh, dm, dp, dz, dc]
    # The compiled specialization eliminates unused pointers.
    fn = _kernel(h.device, z is not None, dh is not None)
    fn(grid=(h.numel() // d, 1, 1), block=(d // 4, 1, 1),
       args=[h if v is None else v for v in args])


def _packed(x):
    # Two BF16 scalars per 32-bit load, including contiguous slices of larger buffers.
    return x.clone(memory_format=torch.contiguous_format) if x.storage_offset() % 2 else x.contiguous()


class Predict(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, memory):
        h, memory = _packed(h), _packed(memory)
        p = torch.empty_like(h)
        _run(h, memory, p)
        ctx.save_for_backward(h, memory)
        return p

    @staticmethod
    def backward(ctx, dp):
        h, m = ctx.saved_tensors
        dh, dm = torch.empty_like(h), torch.empty_like(m)
        _run(h, m, None, dh=dh, dm=dm, dp=_packed(dp))
        return dh, dm


class Update(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, memory, p, force, controls):
        h, m, p, z, c = (_packed(v) for v in (h, memory, p, force, controls))
        hn, mn = torch.empty_like(h), torch.empty_like(m)
        _run(h, m, p, z, c, hn, mn)
        ctx.save_for_backward(h, m, p, z, c)
        return hn, mn

    @staticmethod
    def backward(ctx, gh, gm):
        values = ctx.saved_tensors
        grads = tuple(torch.empty_like(v) for v in values)
        _run(*values, None, None, _packed(gh), _packed(gm), *grads)
        return grads
