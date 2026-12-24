// TDTR exact re-score: for every candidate pair p, out[p] = the sequential fp32 FMA chain
//     acc = 0; for i = 0 .. d-1: acc = fmaf(q[r[p]][i], x[c[p]][i], acc)
// which is the operation order of FAISS's full-tile cuBLAS SGEMM on this GPU when calibrate() reports fma_ok (the
// same chain as twinflat/_triton.py rescore_fma; calibrate() bit-compares this kernel with FAISS's scores too).
//
// x is read either from the fp32 index (X, row stride d) or from the fp16 copy (Xh, row stride ldh) when that copy
// holds every index value exactly (fl16(x) == x elementwise, checked at build time): the fp32 value of each operand
// is then the same, so the chain is the same, and each chain reads half the bytes. The chain always runs over
// exactly d steps (the zero padding of the fp16 copy is never read: fma(q, +0, -0) = +0 would change a -0 result).
// No fast-math: fmaf is IEEE fused multiply-add with round to nearest, no flush to zero (nvcc default -ftz=false).
//
// Each thread computes NC chains (consecutive pairs, interleaved for memory-level parallelism); the order of the
// FMAs inside each chain is unchanged.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#define TD_LO(w) __half2float(__ushort_as_half((unsigned short)((w) & 0xFFFFu)))
#define TD_HI(w) __half2float(__ushort_as_half((unsigned short)((w) >> 16)))

template <int NC>
__global__ void chain_h8(const float* __restrict__ Q, long long ldq, const __half* __restrict__ Xh, long long ldh,
                         int d, const int* __restrict__ R, const int* __restrict__ C, long long P,
                         float* __restrict__ out) {
    const long long p0 = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * NC;
    if (p0 >= P) return;
    const float4* q[NC];
    const uint4* x[NC];
    bool need[NC];
    float acc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        need[j] = p0 + j < P;
        const long long p = need[j] ? p0 + j : p0;
        q[j] = reinterpret_cast<const float4*>(Q + (long long)R[p] * ldq);
        x[j] = reinterpret_cast<const uint4*>(Xh + (long long)C[p] * ldh);
        acc[j] = 0.0f;
    }
    const int n8 = d >> 3;
    for (int i = 0; i < n8; ++i) {
        uint4 xv[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) xv[j] = __ldg(x[j] + i);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const float4 qa = __ldg(q[j] + 2 * i), qb = __ldg(q[j] + 2 * i + 1);
            float a = acc[j];
            a = fmaf(qa.x, TD_LO(xv[j].x), a);
            a = fmaf(qa.y, TD_HI(xv[j].x), a);
            a = fmaf(qa.z, TD_LO(xv[j].y), a);
            a = fmaf(qa.w, TD_HI(xv[j].y), a);
            a = fmaf(qb.x, TD_LO(xv[j].z), a);
            a = fmaf(qb.y, TD_HI(xv[j].z), a);
            a = fmaf(qb.z, TD_LO(xv[j].w), a);
            a = fmaf(qb.w, TD_HI(xv[j].w), a);
            acc[j] = a;
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j)
        if (need[j]) out[p0 + j] = acc[j];
}

template <int NC>
__global__ void chain_f4(const float* __restrict__ Q, long long ldq, const float* __restrict__ X, int d,
                         const int* __restrict__ R, const int* __restrict__ C, long long P, float* __restrict__ out) {
    const long long p0 = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * NC;
    if (p0 >= P) return;
    const float4* q[NC];
    const float4* x[NC];
    bool need[NC];
    float acc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        need[j] = p0 + j < P;
        const long long p = need[j] ? p0 + j : p0;
        q[j] = reinterpret_cast<const float4*>(Q + (long long)R[p] * ldq);
        x[j] = reinterpret_cast<const float4*>(X + (long long)C[p] * d);
        acc[j] = 0.0f;
    }
    const int n4 = d >> 2;
    for (int i = 0; i < n4; ++i) {
        float4 xv[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) xv[j] = __ldg(x[j] + i);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const float4 qq = __ldg(q[j] + i);
            float a = acc[j];
            a = fmaf(qq.x, xv[j].x, a);
            a = fmaf(qq.y, xv[j].y, a);
            a = fmaf(qq.z, xv[j].z, a);
            a = fmaf(qq.w, xv[j].w, a);
            acc[j] = a;
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j)
        if (need[j]) out[p0 + j] = acc[j];
}

// any d, any alignment: scalar loads
__global__ void chain_s(const float* __restrict__ Q, long long ldq, const float* __restrict__ X, int d,
                        const int* __restrict__ R, const int* __restrict__ C, long long P, float* __restrict__ out) {
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;
    const float* q = Q + (long long)R[p] * ldq;
    const float* x = X + (long long)C[p] * d;
    float a = 0.0f;
    for (int i = 0; i < d; ++i) a = fmaf(__ldg(q + i), __ldg(x + i), a);
    out[p] = a;
}

extern "C" {

// mode: 0 auto (fp16 gather if Xh != null and d % 8 == 0 and both strides allow 16-byte loads, else fp32 float4 if
// d % 4 == 0, else scalar), 1 force scalar fp32. Returns the CUDA error code (0 = ok). out must hold P floats.
int tdtr_chain(const void* Q, long long ldq, const void* X, const void* Xh, long long ldh, int d, const void* R,
               const void* C, long long P, void* out, int mode, int nc, void* stream) {
    if (P <= 0) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    const int T = 128;
    const bool qal = (ldq % 4) == 0 && ((uintptr_t)Q % 16) == 0;
    if (mode == 0 && Xh && (d % 8) == 0 && (ldh % 8) == 0 && ((uintptr_t)Xh % 16) == 0 && qal) {
        if (nc >= 4) {
            const long long th = (P + 3) / 4;
            chain_h8<4><<<(unsigned)((th + T - 1) / T), T, 0, st>>>((const float*)Q, ldq, (const __half*)Xh, ldh, d,
                                                                   (const int*)R, (const int*)C, P, (float*)out);
        } else if (nc == 2) {
            const long long th = (P + 1) / 2;
            chain_h8<2><<<(unsigned)((th + T - 1) / T), T, 0, st>>>((const float*)Q, ldq, (const __half*)Xh, ldh, d,
                                                                   (const int*)R, (const int*)C, P, (float*)out);
        } else {
            chain_h8<1><<<(unsigned)((P + T - 1) / T), T, 0, st>>>((const float*)Q, ldq, (const __half*)Xh, ldh, d,
                                                                  (const int*)R, (const int*)C, P, (float*)out);
        }
    } else if (mode == 0 && (d % 4) == 0 && ((uintptr_t)X % 16) == 0 && qal) {
        if (nc >= 4) {
            const long long th = (P + 3) / 4;
            chain_f4<4><<<(unsigned)((th + T - 1) / T), T, 0, st>>>((const float*)Q, ldq, (const float*)X, d,
                                                                   (const int*)R, (const int*)C, P, (float*)out);
        } else if (nc == 2) {
            const long long th = (P + 1) / 2;
            chain_f4<2><<<(unsigned)((th + T - 1) / T), T, 0, st>>>((const float*)Q, ldq, (const float*)X, d,
                                                                   (const int*)R, (const int*)C, P, (float*)out);
        } else {
            chain_f4<1><<<(unsigned)((P + T - 1) / T), T, 0, st>>>((const float*)Q, ldq, (const float*)X, d,
                                                                  (const int*)R, (const int*)C, P, (float*)out);
        }
    } else {
        chain_s<<<(unsigned)((P + T - 1) / T), T, 0, st>>>((const float*)Q, ldq, (const float*)X, d, (const int*)R,
                                                          (const int*)C, P, (float*)out);
    }
    return (int)cudaGetLastError();
}

int tdtr_abi() { return 1; }

}  // extern "C"
