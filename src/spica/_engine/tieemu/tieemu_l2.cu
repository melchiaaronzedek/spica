// TieEmu-L2: FAISS 1.8.0's own GPU k-selection for GpuIndexFlatL2 (k > 1), run on certified-approximate keys.
//
// FAISS (impl/Distance.cu runDistance, computeL2 = true) per 262,144-column tile:
//   GEMM  p = -2 q.x (alpha = -2, beta = 0; p = -2 s exactly, s = the sequential FMA chain);
//   l2SelectMinK<int, float, WQ, TQ, T> (impl/L2Select.cu): key g = fl(||x||^2 + p), BlockSelect<float, int, false,
//         Comparator<float>, WQ, TQ, T> with initK = FLT_MAX: the k smallest keys;
//   runSumAlongRows(||q||^2, clamp): D = fl(g + ||q||^2), 0 if < 0 (done by the caller, same fp32 operations);
// then with several tiles runIncrementIndex and blockSelectPair<float, idx_t, false, WQ, TQ, T> over the clamped D.
// This file compiles the same BlockSelect / blockSelectPair code from the unmodified FAISS headers in faiss_v1.8.0/
// (MIT licence; VERBATIM.sha256) with Dir = false and int tile indices, and the emulation hooks of tieemu.cu adapted
// to min-selection:
//   I1 warp queues / warpKTop hold exact keys (or FAISS's sentinel FLT_MAX);
//   I2 an approximate key g^ (|g^ - g| <= E) enters the insertion test `g < warpKTop` only when |g^ - warpKTop| > E;
//      otherwise it is replaced by its exact key g = fl(xn[col] + (-2) chain(q, x_col)) first;
//   I3 before a merge (FAISS's predicate __any_sync(numVals == NumThreadQ)) and before reduce(), approximate
//      thread-queue keys are replaced by their exact keys.
// Skipped warp steps: no lane can pass `g < warpKTop` when min(g^ over the 32 columns) - E >= warpKTop.
// emu = 0: the input holds exact keys for every column and FAISS's add() runs unchanged (harness check).
// k == 1 (l2SelectMin1 is not BlockSelect) is handled by the caller; the pair pass is compiled for every bucket.

#include <cfloat>
#include <climits>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <faiss/gpu/utils/Select.cuh>

using faiss::idx_t;
using namespace faiss::gpu;

struct EmuCtx {
    const float* q;               // the row's fp32 query (shared memory)
    const float* X;               // fp32 index (N x d)
    const __half* Xh;             // fp16 copy holding X exactly (row stride ldh), or null
    const float* xn;              // FAISS's ||x||^2 (the fp32 bits of l2NormRowMajor)
    double tol;                   // per-row bound E on |g^ - g| (inflated)
    int d;
    int ldh;
    int colOffset;
};
__shared__ EmuCtx g_ctx;
#define EMU_NCNT 8
// 1 single exact keys (insertion tests), 3 exact keys before merges / reduce, 4 processed warp-steps, 5 skipped
__shared__ unsigned int g_cnt[EMU_NCNT];

template <int N>
__device__ __forceinline__ void emu_chains(const float* const (&xr)[N], const bool (&need)[N], float (&acc)[N]) {
    const int d = g_ctx.d;
    if ((d & 3) == 0) {
        const float4* q4 = reinterpret_cast<const float4*>(g_ctx.q);
        const int n4 = d >> 2;
        for (int i = 0; i < n4; ++i) {
            const float4 qq = q4[i];
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 x = need[j] ? __ldg(reinterpret_cast<const float4*>(xr[j]) + i)
                                         : make_float4(0.f, 0.f, 0.f, 0.f);
                acc[j] = fmaf(qq.x, x.x, acc[j]);
                acc[j] = fmaf(qq.y, x.y, acc[j]);
                acc[j] = fmaf(qq.z, x.z, acc[j]);
                acc[j] = fmaf(qq.w, x.w, acc[j]);
            }
        }
    } else {
        for (int i = 0; i < d; ++i) {
            const float u = g_ctx.q[i];
#pragma unroll
            for (int j = 0; j < N; ++j) {
                acc[j] = fmaf(u, need[j] ? __ldg(xr[j] + i) : 0.f, acc[j]);
            }
        }
    }
}

#define EMU_LO(w) __half2float(__ushort_as_half((unsigned short)((w) & 0xFFFFu)))
#define EMU_HI(w) __half2float(__ushort_as_half((unsigned short)((w) >> 16)))

template <int N>
__device__ __forceinline__ void emu_chains_h(const __half* const (&xr)[N], const bool (&need)[N], float (&acc)[N]) {
    const float4* q4 = reinterpret_cast<const float4*>(g_ctx.q);
    const int n8 = g_ctx.d >> 3;
    for (int i = 0; i < n8; ++i) {
        const float4 qa = q4[2 * i], qb = q4[2 * i + 1];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const uint4 x = need[j] ? __ldg(reinterpret_cast<const uint4*>(xr[j]) + i) : make_uint4(0u, 0u, 0u, 0u);
            acc[j] = fmaf(qa.x, EMU_LO(x.x), acc[j]);
            acc[j] = fmaf(qa.y, EMU_HI(x.x), acc[j]);
            acc[j] = fmaf(qa.z, EMU_LO(x.y), acc[j]);
            acc[j] = fmaf(qa.w, EMU_HI(x.y), acc[j]);
            acc[j] = fmaf(qb.x, EMU_LO(x.z), acc[j]);
            acc[j] = fmaf(qb.y, EMU_HI(x.z), acc[j]);
            acc[j] = fmaf(qb.z, EMU_LO(x.w), acc[j]);
            acc[j] = fmaf(qb.w, EMU_HI(x.w), acc[j]);
        }
    }
}

// exact keys g = fl(xn + fl(-2 s)) of N global columns
template <int N>
__device__ __forceinline__ void emu_keys(const int (&cols)[N], const bool (&need)[N], float (&acc)[N]) {
    if (g_ctx.Xh) {
        const __half* xr[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            xr[j] = g_ctx.Xh + (size_t)(need[j] ? cols[j] : 0) * g_ctx.ldh;
        }
        emu_chains_h<N>(xr, need, acc);
    } else {
        const float* xr[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            xr[j] = g_ctx.X + (size_t)(need[j] ? cols[j] : 0) * g_ctx.d;
        }
        emu_chains<N>(xr, need, acc);
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
        acc[j] = __fadd_rn(need[j] ? g_ctx.xn[cols[j]] : 0.0f, __fmul_rn(-2.0f, acc[j]));
    }
}

static __device__ __noinline__ float emu_exact(int col) {
    const int cols[1] = {col};
    const bool need[1] = {true};
    float acc[1] = {0.0f};
    emu_keys<1>(cols, need, acc);
    atomicAdd(&g_cnt[1], 1u);
    return acc[0];
}

template <int N, typename IndexT>
__device__ __forceinline__ void emu_refine_queue(float (&k)[N], const IndexT (&v)[N], unsigned int mask) {
    if (!mask) {
        return;
    }
    bool need[N];
    int cols[N];
    float acc[N];
    int any = 0;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        need[j] = (mask >> j) & 1u;
        cols[j] = need[j] ? g_ctx.colOffset + (int)v[j] : 0;
        acc[j] = 0.0f;
        any += need[j];
    }
    emu_keys<N>(cols, need, acc);
#pragma unroll
    for (int j = 0; j < N; ++j) {
        if (need[j]) {
            k[j] = acc[j];
        }
    }
    atomicAdd(&g_cnt[3], (unsigned int)any);
}

struct RowArgs {
    const float* Q;               // (B x d) fp32 queries
    const float* X;               // (N x d) fp32 index
    const float* E;               // (B) per-row bound
    const float* M;               // (B x ldM) minima of g^ over aligned 32-column chunks of the tile (or null)
    long long ldM;
    unsigned int* cnt;            // (B x EMU_NCNT)
    const __half* Xh;
    int ldh;
    const float* xn;
    int d;
    float tol_mult;
    const unsigned int* F;        // (B x ldF) bit per tile column: the input holds the exact key (or null)
    long long ldF;
};

__device__ inline void setup_row(const RowArgs& a, float* qs, int colOffset) {
    const int row = blockIdx.x;
    for (int i = threadIdx.x; i < a.d; i += blockDim.x) {
        qs[i] = a.Q[(size_t)row * a.d + i];
    }
    if (threadIdx.x == 0) {
        g_ctx.q = qs;
        g_ctx.X = a.X;
        g_ctx.Xh = a.Xh;
        g_ctx.xn = a.xn;
        g_ctx.ldh = a.ldh;
        g_ctx.d = a.d;
        g_ctx.tol = (double)a.E[row] * (double)a.tol_mult;
        g_ctx.colOffset = colOffset;
    }
    if (threadIdx.x < EMU_NCNT) {
        g_cnt[threadIdx.x] = 0;
    }
    __syncthreads();
}

__device__ inline void finish_row(const RowArgs& a, unsigned int processed, unsigned int skipped) {
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(&g_cnt[4], processed);
        atomicAdd(&g_cnt[5], skipped);
    }
    __syncthreads();
    if (threadIdx.x < EMU_NCNT) {
        a.cnt[(size_t)blockIdx.x * EMU_NCNT + threadIdx.x] += g_cnt[threadIdx.x];
    }
}

__device__ __forceinline__ bool emu_close(float key, float other, double tol) {
    return fabs((double)key - (double)other) <= tol;     // exact in fp64 (difference of two floats)
}

// hooks around FAISS's add() = addThreadQ + checkThreadQ, for Dir = false (NumWarpQ > 1)
template <typename H, typename IndexT, int NumThreadQ>
struct EmuMin {
    unsigned int amask = 0;       // thread-queue slots holding approximate keys (slot 0 newest)
    __device__ inline void decide(H& heap, float& key, bool& exact, IndexT i) {
        if (!exact && heap.warpKTop != Limits<float>::getMax() && emu_close(key, heap.warpKTop, g_ctx.tol)) {
            key = emu_exact(g_ctx.colOffset + (int)i);
            exact = true;
        }
    }
    __device__ inline void insert(H& heap, float key, bool exact, IndexT i) {
        const int before = heap.numVals;
        heap.addThreadQ(key, i);
        if (heap.numVals != before) {
            amask = ((amask << 1) | (exact ? 0u : 1u)) & ((1u << NumThreadQ) - 1u);
        }
    }
    __device__ inline void add(H& heap, float key, bool exact, IndexT i) {
        decide(heap, key, exact, i);
        insert(heap, key, exact, i);
        if (__any_sync(0xffffffff, heap.numVals == NumThreadQ)) {   // checkThreadQ will merge (FAISS's predicate)
            emu_refine_queue<NumThreadQ, IndexT>(heap.threadK, heap.threadV, amask);
            amask = 0;
        }
        heap.checkThreadQ();
    }
    __device__ inline void add_remainder(H& heap, float key, bool exact, IndexT i) {
        decide(heap, key, exact, i);
        insert(heap, key, exact, i);
    }
    __device__ inline void before_reduce(H& heap) {
        emu_refine_queue<NumThreadQ, IndexT>(heap.threadK, heap.threadV, amask);
        amask = 0;
    }
    __device__ inline bool skip(H& heap, float chunkMin) {
        return heap.warpKTop != Limits<float>::getMax() && (double)chunkMin - g_ctx.tol >= (double)heap.warpKTop;
    }
};

// FAISS l2SelectMinK's selection (L2Select.cu) on keys `in` (g^ / g: ||x||^2 + p already formed by the caller),
// raw pointers instead of Tensor, add() expanded with the hooks (emu = 0: FAISS's add() unchanged).
// Writes the k smallest keys (outK) and the tile-local indices widened to idx_t (outV), as l2SelectMinK does.
template <int NumWarpQ, int NumThreadQ, int ThreadsPerBlock>
__global__ void tieL2SelectMinK(
        const float* in, long long ldIn, long long ncols, int colOffset,
        float* outK, idx_t* outV, long long ldOut, int k, RowArgs a, int skip, int emu) {
    typedef int IndexT;
    typedef BlockSelect<float, IndexT, false, Comparator<float>, NumWarpQ, NumThreadQ, ThreadsPerBlock> Heap;
    constexpr int kNumWarps = ThreadsPerBlock / kWarpSize;
    extern __shared__ __align__(16) unsigned char tie_smem[];
    float* smemK = reinterpret_cast<float*>(tie_smem);
    IndexT* smemV = reinterpret_cast<IndexT*>(tie_smem + 4 * kNumWarps * NumWarpQ);
    float* qs = reinterpret_cast<float*>(tie_smem + 8 * kNumWarps * NumWarpQ);
    setup_row(a, qs, colOffset);

    Heap heap(Limits<float>::getMax(), -1, smemK, smemV, k);
    EmuMin<Heap, IndexT, NumThreadQ> hook;

    IndexT row = blockIdx.x;
    IndexT limit = utils::roundDown((IndexT)ncols, (IndexT)kWarpSize);
    IndexT i = threadIdx.x;
    const float* inStart = in + (size_t)row * ldIn + i;
    const float* M = (emu && skip && a.M) ? a.M + (size_t)row * a.ldM : nullptr;
    const unsigned int* F = (emu && a.F) ? a.F + (size_t)row * a.ldF : nullptr;
    unsigned int processed = 0, skipped = 0;

    // FAISS: for (i < limit; i += blockDim.x) heap.add(v, IndexT(i)); -- written per warp (same order and final i)
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const IndexT A = limit - (IndexT)warp * kWarpSize;
    const IndexT nsteps = A > 0 ? (A + ThreadsPerBlock - 1) / ThreadsPerBlock : 0;
    float mreg = 0.f;
    unsigned int freg = 0u;
    for (IndexT st = 0; st < nsteps; ++st, i += ThreadsPerBlock, inStart += ThreadsPerBlock) {
        if (!emu) {
            heap.add(*inStart, i);
            continue;
        }
        if ((st & 31) == 0 && (M || F)) {
            const IndexT ss = st + lane;
            const IndexT c = ss * kNumWarps + warp;
            mreg = (M && ss < nsteps) ? M[c] : 0.f;
            freg = (F && ss < nsteps) ? F[c] : 0u;
        }
        const float cm = __shfl_sync(0xffffffff, mreg, (int)(st & 31));
        const unsigned int fw = __shfl_sync(0xffffffff, freg, (int)(st & 31));
        if (M && hook.skip(heap, cm)) {      // warp-uniform: same chunk, same warpKTop in all lanes
            ++skipped;
            continue;
        }
        ++processed;
        hook.add(heap, *inStart, ((fw >> lane) & 1u) != 0u, i);
    }

    // remainder (warp divergent): heap.addThreadQ(v, IndexT(i))
    if (i < ncols) {
        if (!emu) {
            heap.addThreadQ(*inStart, i);
        } else {
            const bool ex = F ? ((F[i >> 5] >> (i & 31)) & 1u) != 0u : false;
            hook.add_remainder(heap, *inStart, ex, i);
        }
    }

    if (emu) {
        hook.before_reduce(heap);
    }
    heap.reduce();

    for (int j = threadIdx.x; j < k; j += ThreadsPerBlock) {
        outK[(size_t)row * ldOut + j] = smemK[j];
        outV[(size_t)row * ldOut + j] = idx_t(smemV[j]);
    }
    finish_row(a, processed, skipped);
}

// FAISS blockSelectPair (BlockSelectKernel.cuh) with Dir = false, initK = FLT_MAX; the inputs are exact.
template <int NumWarpQ, int NumThreadQ, int ThreadsPerBlock>
__global__ void tieBlockSelectPairMin(
        const float* inK, const idx_t* inV, long long ldIn, long long ncols,
        float* outK, idx_t* outV, long long ldOut, int k) {
    constexpr int kNumWarps = ThreadsPerBlock / kWarpSize;

    __shared__ float smemK[kNumWarps * NumWarpQ];
    __shared__ idx_t smemV[kNumWarps * NumWarpQ];

    BlockSelect<float, idx_t, false, Comparator<float>, NumWarpQ, NumThreadQ, ThreadsPerBlock> heap(
            Limits<float>::getMax(), (idx_t)-1, smemK, smemV, k);

    idx_t row = blockIdx.x;
    idx_t i = threadIdx.x;
    const float* inKStart = inK + row * ldIn + i;
    const idx_t* inVStart = inV + row * ldIn + i;
    idx_t limit = utils::roundDown(ncols, (idx_t)kWarpSize);

    for (; i < limit; i += ThreadsPerBlock) {
        heap.add(*inKStart, *inVStart);
        inKStart += ThreadsPerBlock;
        inVStart += ThreadsPerBlock;
    }
    if (i < ncols) {
        heap.addThreadQ(*inKStart, *inVStart);
    }
    heap.reduce();
    for (int i = threadIdx.x; i < k; i += ThreadsPerBlock) {
        outK[row * ldOut + i] = smemK[i];
        outV[row * ldOut + i] = smemV[i];
    }
}

static __global__ void tieIncrementIndex(idx_t* indices, long long rows, long long ld, int k, idx_t increment) {
    for (idx_t i = blockIdx.y; i < rows; i += gridDim.y) {
        for (int j = threadIdx.x; j < k; j += blockDim.x) {
            indices[i * ld + idx_t(blockIdx.x) * k + j] += blockIdx.x * increment;
        }
    }
}

// ---- host side ------------------------------------------------------------------------------------------------
template <int T>
static size_t smem_bytes(int WQ, int d) {
    return (size_t)8 * (T / 32) * WQ + sizeof(float) * ((d + 3) & ~3) + 16;
}

template <int WQ, int TQ>
static int launch_tile(const float* in, long long ldIn, long long ncols, int colOffset, float* outK, idx_t* outV,
                       long long ldOut, int k, int rows, RowArgs a, int skip, int emu, cudaStream_t st) {
    constexpr int T = (WQ <= 1024) ? 128 : 64;
    size_t smem = smem_bytes<T>(WQ, a.d);
    auto kern = tieL2SelectMinK<WQ, TQ, T>;
    cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (e != cudaSuccess) return (int)e;
    kern<<<rows, T, smem, st>>>(in, ldIn, ncols, colOffset, outK, outV, ldOut, k, a, skip, emu);
    return (int)cudaGetLastError();
}

template <int WQ, int TQ>
static int launch_pair(const float* inK, const idx_t* inV, long long ldIn, long long ncols, float* outD,
                       idx_t* outV, long long ldOut, int k, int rows, cudaStream_t st) {
    constexpr int T = (WQ <= 1024) ? 128 : 64;
    tieBlockSelectPairMin<WQ, TQ, T><<<rows, T, 0, st>>>(inK, inV, ldIn, ncols, outD, outV, ldOut, k);
    return (int)cudaGetLastError();
}

#define TIE2_ARGS_TILE                                                                                       \
    int emu, const void *in, long long ldIn, long long ncols, int colOffset, void *outK, void *outV,              \
            long long ldOut, int k, int rows, const void *Q, const void *X, const void *E, const void *M,          \
            long long ldM, void *cnt, int d, float tol_mult, int skip, const void *Xh, int ldh, const void *xn,    \
            const void *F, long long ldF, void *stream
#define TIE2_ARGS_PAIR                                                                                       \
    const void *inK, const void *inV, long long ldIn, long long ncols, void *outD, void *outV, long long ldOut,    \
            int k, int rows, void *stream

#if defined(TIE_BUCKET)
#if TIE_BUCKET == 0
#define TIE_WQ 1
#define TIE_TQ 1
#elif TIE_BUCKET == 1
#define TIE_WQ 32
#define TIE_TQ 2
#elif TIE_BUCKET == 2
#define TIE_WQ 64
#define TIE_TQ 3
#elif TIE_BUCKET == 3
#define TIE_WQ 128
#define TIE_TQ 3
#elif TIE_BUCKET == 4
#define TIE_WQ 256
#define TIE_TQ 4
#elif TIE_BUCKET == 5
#define TIE_WQ 512
#define TIE_TQ 8
#elif TIE_BUCKET == 6
#define TIE_WQ 1024
#define TIE_TQ 8
#else
#define TIE_WQ 2048
#define TIE_TQ 8
#endif
#define TIE_CAT2(a, b) a##b
#define TIE_CAT(a, b) TIE_CAT2(a, b)

int TIE_CAT(tie2_tile_b, TIE_BUCKET)(TIE2_ARGS_TILE) {
#if TIE_BUCKET == 0
    return -2;                    // k == 1 is l2SelectMin1 (not BlockSelect): handled by the caller
#else
    RowArgs a;
    a.Q = (const float*)Q; a.X = (const float*)X; a.E = (const float*)E; a.M = (const float*)M; a.ldM = ldM;
    a.cnt = (unsigned int*)cnt; a.Xh = (const __half*)Xh; a.ldh = ldh; a.xn = (const float*)xn; a.d = d;
    a.tol_mult = tol_mult; a.F = (const unsigned int*)F; a.ldF = ldF;
    return launch_tile<TIE_WQ, TIE_TQ>((const float*)in, ldIn, ncols, colOffset, (float*)outK, (idx_t*)outV, ldOut,
                                       k, rows, a, skip, emu, (cudaStream_t)stream);
#endif
}

int TIE_CAT(tie2_pair_b, TIE_BUCKET)(TIE2_ARGS_PAIR) {
    return launch_pair<TIE_WQ, TIE_TQ>((const float*)inK, (const idx_t*)inV, ldIn, ncols, (float*)outD,
                                       (idx_t*)outV, ldOut, k, rows, (cudaStream_t)stream);
}

#else  // dispatcher

#define TIE_DECL(B)                     \
    int tie2_tile_b##B(TIE2_ARGS_TILE); \
    int tie2_pair_b##B(TIE2_ARGS_PAIR);
TIE_DECL(0)
TIE_DECL(1)
TIE_DECL(2)
TIE_DECL(3)
TIE_DECL(4)
TIE_DECL(5)
TIE_DECL(6)
TIE_DECL(7)

// runL2SelectMin / runBlockSelectPair buckets: k == 1, <= 32, <= 64, <= 128, <= 256, <= 512, <= 1024, <= 2048
static int bucket_of(int k) {
    return k == 1 ? 0 : k <= 32 ? 1 : k <= 64 ? 2 : k <= 128 ? 3 : k <= 256 ? 4 : k <= 512 ? 5 : k <= 1024 ? 6
           : k <= 2048 ? 7 : -1;
}

extern "C" {

int tie2_tile(TIE2_ARGS_TILE) {
#define TIE_CALL_T(B)                                                                                          \
    tie2_tile_b##B(emu, in, ldIn, ncols, colOffset, outK, outV, ldOut, k, rows, Q, X, E, M, ldM, cnt, d, tol_mult, \
                   skip, Xh, ldh, xn, F, ldF, stream)
    switch (bucket_of(k)) {
        case 0: return TIE_CALL_T(0);
        case 1: return TIE_CALL_T(1);
        case 2: return TIE_CALL_T(2);
        case 3: return TIE_CALL_T(3);
        case 4: return TIE_CALL_T(4);
        case 5: return TIE_CALL_T(5);
        case 6: return TIE_CALL_T(6);
        case 7: return TIE_CALL_T(7);
    }
    return -1;
}

int tie2_pair(TIE2_ARGS_PAIR) {
#define TIE_CALL_P(B) tie2_pair_b##B(inK, inV, ldIn, ncols, outD, outV, ldOut, k, rows, stream)
    switch (bucket_of(k)) {
        case 0: return TIE_CALL_P(0);
        case 1: return TIE_CALL_P(1);
        case 2: return TIE_CALL_P(2);
        case 3: return TIE_CALL_P(3);
        case 4: return TIE_CALL_P(4);
        case 5: return TIE_CALL_P(5);
        case 6: return TIE_CALL_P(6);
        case 7: return TIE_CALL_P(7);
    }
    return -1;
}

int tie2_increment(void* indices, long long rows, long long ld, int k, long long increment, void* stream) {
    int ntiles = (int)(ld / k);
    int gy = rows < 65535 ? (int)rows : 65535;
    dim3 grid(ntiles, gy);
    int block = k < 1024 ? k : 1024;
    tieIncrementIndex<<<grid, block, 0, (cudaStream_t)stream>>>((idx_t*)indices, rows, ld, k, (idx_t)increment);
    return (int)cudaGetLastError();
}

int tie2_ncnt() {
    return EMU_NCNT;
}

} // extern "C"
#endif
