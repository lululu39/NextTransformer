"""Hopper BF16 boundary. One CTA writes, normalizes, projects and reads 32 tokens."""
import ctypes
import sys
from functools import lru_cache
from pathlib import Path

import torch

# BF16 normalized states and the 16 FP32 read gates for each token.
_SHARED = 32 * (1536 * 2 + 16 * 4)


@lru_cache(None)
def _compile(device):
    from torch.utils.cpp_extension import CUDA_HOME

    includes = [str(Path(CUDA_HOME) / "include")] if CUDA_HOME else []
    includes.extend(str(p / "nvidia/cuda_runtime/include") for p in map(Path, sys.path)
                    if (p / "nvidia/cuda_runtime/include/cuda_bf16.h").is_file())
    with torch.cuda.device(device):
        kernel = torch.cuda._compile_kernel(_KERNEL, "boundary", header_code=_HEADER,
                                            cuda_include_dirs=includes, nvcc_options=["-std=c++17"])
        # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES opts into >48 KiB.
        torch.cuda._utils._check_cuda(ctypes.CDLL("libcuda.so.1").cuFuncSetAttribute(kernel.func, 8, _SHARED))
    return kernel


def launch(h, f, prev, w, b, scale, y, q, gates, inv):
    with torch.cuda.device(h.device):
        _compile(h.device.index)(grid=(inv.numel() // 32, 1, 1), block=(256, 1, 1),
                                 args=[h, f, prev, w, b, scale, y, q, gates, inv], shared_mem=_SHARED)


_HEADER = r"""
#include <cuda_bf16.h>
using bf = __nv_bfloat16;
using u32 = unsigned;
constexpr int D = 1536, G = 49, NROW = 32;

__device__ __forceinline__ float reduce_warp(float t) {
#pragma unroll
    for (int d = 16; d; d /= 2) t += __shfl_down_sync(0xffffffff, t, d);
    return __shfl_sync(0xffffffff, t, 0);
}
// XOR the 16-byte segment within a row to avoid bank conflicts during ldmatrix.
__device__ __forceinline__ bf* swizzle(bf* buf, int r, int col) {
    return buf + D * r + (col ^ ((r & 7) << 3));
}
__device__ __forceinline__ u32 b2(float2 x) {
    __nv_bfloat162 z = __floats2bfloat162_rn(x.x, x.y);
    return *reinterpret_cast<u32*>(&z);
}
__device__ __forceinline__ void mma(float (&a)[4], unsigned addr, u32 b0, u32 b1) {
    u32 m0, m1, m2, m3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(m0), "=r"(m1), "=r"(m2), "=r"(m3)
                 : "r"(addr));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3])
        : "r"(m0), "r"(m1), "r"(m2), "r"(m3), "r"(b0), "r"(b1));
}
"""

_KERNEL = r"""
__global__ void boundary(const bf* __restrict__ h, const bf* __restrict__ u, const float* __restrict__ prev,
                         const float* __restrict__ w, const float* __restrict__ b,
                         const float* __restrict__ scale, bf* __restrict__ y, bf* __restrict__ q,
                         float* __restrict__ c, float* __restrict__ invs) {
    extern __shared__ __align__(128) bf sm[];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    constexpr int NW = 8;
    int start = NROW * blockIdx.x;
    float* mu = (float*)(sm + D * NROW);
// Each warp writes four tokens. Keep ATen's four reduction trees in
// registers and round the state before the RMS reduction.
#pragma unroll 1
    for (int r = warp; r < NROW; r += NW) {
        int i = start + r;
        float alpha = prev[i * G + 48];
        float coeff = prev[i * G + lane];
        uint2 state[12];
        float s[4] = {};
#pragma unroll
        for (int j = 0; j < 12; j++) {
            int col = j * 128 + lane * 4;
            float be = __shfl_sync(0xffffffff, coeff, col / 96);
            float eta = __shfl_sync(0xffffffff, coeff, 16 + col / 96);
            uint2 hp = ((const uint2*)(h + D * i + col))[0];
            uint2 up = ((const uint2*)(u + D * i + col))[0];
            uint2 yp;
#pragma unroll
            for (int v = 0; v < 4; v++) {
                float a = __bfloat162float(((bf*)&hp)[v]), f = __bfloat162float(((bf*)&up)[v]);
                bf tmp = __float2bfloat16_rn(__fmaf_rn(be, a, eta * (alpha * f)));
                ((bf*)&yp)[v] = tmp;
                float t = __bfloat162float(tmp);
                s[j % 4] = __fmaf_rn(t, t, s[j % 4]);
            }
            state[j] = yp;
            *((uint2*)(y + D * i + col)) = yp;
        }
#pragma unroll
        for (int j = 0; j < 4; j++) s[j] = reduce_warp(s[j]);
        float total = (s[0] + s[2]) + (s[1] + s[3]);
        float inv = rsqrtf(__fdiv_rn(total, 1536.f) + 1.1920928955078125e-7f);
        if (!lane) invs[i] = inv;
#pragma unroll
        for (int j = 0; j < 12; j++) {
            int col = j * 128 + 4 * lane;
            uint2 z = state[j];
#pragma unroll
            for (int v = 0; v < 4; v++)
                ((bf*)&z)[v] = __float2bfloat16_rn(__bfloat162float(((bf*)&z)[v]) * inv);
            *((uint2*)swizzle(sm, r, col)) = z;
        }
    }
    __syncthreads();
    // Seven warps compute eight gate rows each. Only 49 rows are live.
    // Reuse normalized x in shared memory for the projection and the read.
    if (warp < 7) {
        int g = warp * 8 + lane / 4;
        float a[NROW / 16][4] = {};
#pragma unroll 4
        for (int p = 0; p < D / 16; p++) {
            int off = (g < G ? g : 0) * D + p * 16 + (lane % 4) * 2;
            u32 b0, b1;
            b0 = b2(*((const float2*)(w + off)));
            b1 = b2(*((const float2*)(w + off + 8)));
#pragma unroll
            for (int k = 0; k < NROW / 16; k++) {
                int r = k * 16 + lane % 16;
                int col = p * 16 + (lane / 16) * 8;
                u32 addr = __cvta_generic_to_shared(swizzle(sm, r, col));
                mma(a[k], addr, b0, b1);
            }
        }
#pragma unroll
        for (int k = 0; k < NROW / 16; k++) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int l = warp * 8 + 2 * (lane % 4) + j % 2;
                int r = k * 16 + lane / 4 + (j / 2) * 8;
                if (l < G) {
                    float z = __fmaf_rn(a[k][j], l == 48 ? *scale : 1.f, b[l]);
                    // Same approximate reciprocal and exponential as Triton sigmoid.
                    float gate = (l < 16 ? 1.f : 2.f) * __fdividef(1.f, 1.f + __expf(-z));
                    c[(start + r) * G + l] = gate;
                    if (l >= 32 && l < 48) mu[r * 16 + l - 32] = gate;
                }
            }
        }
    }
    __syncthreads();
    // Each 16-byte vector lies entirely in one 96-channel group.
    for (int r = warp; r < NROW; r += NW) {
#pragma unroll
        for (int k = 0; k < 6; k++) {
            int col = 256 * k + 8 * lane;
            uint4 xx = *((uint4*)swizzle(sm, r, col));
            float v = mu[r * 16 + col / 96];
#pragma unroll
            for (int j = 0; j < 8; j++)
                ((bf*)&xx)[j] = __float2bfloat16_rn(v * __bfloat162float(((bf*)&xx)[j]));
            *((uint4*)(q + D * (start + r) + col)) = xx;
        }
    }
}
"""
