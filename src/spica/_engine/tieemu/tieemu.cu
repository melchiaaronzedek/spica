// TieEmu: FAISS 1.8.0's own GPU k-selection (BlockSelect with Comparator<float>, the blockSelect / blockSelectPair
// kernel bodies, incrementIndex), compiled from the FAISS headers in faiss_v1.8.0/ (MIT licence, see
// faiss_v1.8.0/LICENSE; VERBATIM.sha256: the selection headers are byte-identical to the v1.8.0 release), run on
// scores that are exact where they are compared and certified-approximate elsewhere.
//
// The tile pass reads, for column c, either the exact fp32 score s_c (FAISS's full-tile SGEMM bits = the sequential
// FMA chain acc = fma(q_i, x_i, acc), i = 0..d-1) or a tensor-core score v_c with |v_c - s_c| <= E (per-row bound).
// In BlockSelect a key read from the input is compared exactly once before it is stored in a thread queue: the
// insertion test `key > warpKTop` (k == 1: `key > threadK`); keys held in the queues are compared only inside
// mergeWarpQ (merge networks) and in reduce(). TieEmu keeps three invariants:
//   I1 the warp queues and warpKTop hold exact scores (or FAISS's sentinel -FLT_MAX);
//   I2 an approximate key enters an insertion test only when |v - other| > E_v + E_other (other = warpKTop or
//      threadK), so the float comparison of the approximate value has the exact comparison's outcome; otherwise the
//      key (and an approximate threadK, k == 1) is replaced by its exact score first;
//   I3 before a merge (FAISS's own predicate __any_sync(numVals == NumThreadQ), evaluated first) and before
//      reduce(), every approximate key of the thread queues is replaced by its exact score (column = tile offset +
//      the index FAISS stores beside it), all slots and lanes at once.
// Then every comparison FAISS's code makes has the outcome it has on FAISS's own scores, and the selected keys are
// exact: (D, I) are FAISS's.
//
// Performance devices that change nothing: no-op warp steps are skipped (no lane's insertion test can succeed:
// max(v over the 32 columns) + E <= warpKTop; warpKTop changes only in a merge, which needs an insertion);
// speculative pass (spec = 1): no exact scores, records the columns that enter a thread queue so that the caller
// computes them in one batch and flags them exact (F) for the real pass.
//
// Mode "ref" (exact scores for all columns, emu = 0) runs FAISS's own add() path unchanged: a harness check.

#include <cfloat>
#include <climits>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <faiss/gpu/utils/Select.cuh>

using faiss::idx_t;
using namespace faiss::gpu;

// ---- per-block context (one CUDA block = one query row, as in FAISS) ----------------------------------------
struct EmuCtx {
    const float* q;               // the row's fp32 query (in shared memory, 16-byte aligned)
    const float* X;               // fp32 index, row-major (N x d)
    const __half* Xh;             // fp16 copy (row stride ldh), used for the chains when it holds X exactly
    double tol;                   // per-side bound E (inflated)
    int* req;                     // spec: this row's request list ...
    int* reqCnt;                  // ... and its length
    int reqCap;
    int d;
    int ldh;
    int spec;
    int colOffset;
};
__shared__ EmuCtx g_ctx;
#define EMU_NCNT 8
// 0 -, 1 single FMA chains (insertion tests), 2 -, 3 chains before merges / reduce, 4 processed warp-steps,
// 5 skipped warp-steps, 6 -, 7 -
__shared__ unsigned int g_cnt[EMU_NCNT];

// N sequential fp32 FMA chains acc_j = fma(q_i, x_j[i], acc_j), i = 0..d-1, interleaved; loads issued ahead
// (the order of the FMAs inside each chain is unchanged)
template <int N>
__device__ __forceinline__ void emu_chains(const float* const (&xr)[N], const bool (&need)[N], float (&acc)[N]) {
    const int d = g_ctx.d;
    if ((d & 3) == 0) {
        constexpr int U = (N <= 2) ? 8 : ((N <= 4) ? 4 : 2);
        const float4* q4 = reinterpret_cast<const float4*>(g_ctx.q);
        const int n4 = d >> 2;
        int i = 0;
        for (; i + U <= n4; i += U) {
            float4 xv[N][U];
#pragma unroll
            for (int j = 0; j < N; ++j) {
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    xv[j][u] = need[j] ? __ldg(reinterpret_cast<const float4*>(xr[j]) + i + u)
                                       : make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const float4 qq = q4[i + u];
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    acc[j] = fmaf(qq.x, xv[j][u].x, acc[j]);
                    acc[j] = fmaf(qq.y, xv[j][u].y, acc[j]);
                    acc[j] = fmaf(qq.z, xv[j][u].z, acc[j]);
                    acc[j] = fmaf(qq.w, xv[j][u].w, acc[j]);
                }
            }
        }
        for (; i < n4; ++i) {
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

__device__ __forceinline__ void emu_fma8(const float4 qa, const float4 qb, const uint4 xv, float& acc) {
    acc = fmaf(qa.x, EMU_LO(xv.x), acc);
    acc = fmaf(qa.y, EMU_HI(xv.x), acc);
    acc = fmaf(qa.z, EMU_LO(xv.y), acc);
    acc = fmaf(qa.w, EMU_HI(xv.y), acc);
    acc = fmaf(qb.x, EMU_LO(xv.z), acc);
    acc = fmaf(qb.y, EMU_HI(xv.z), acc);
    acc = fmaf(qb.z, EMU_LO(xv.w), acc);
    acc = fmaf(qb.w, EMU_HI(xv.w), acc);
}

// as emu_chains, x read from the fp16 copy (exact when the index is fp16-representable: the same fp32 values)
template <int N>
__device__ __forceinline__ void emu_chains_h(const __half* const (&xr)[N], const bool (&need)[N], float (&acc)[N]) {
    constexpr int U = (N <= 2) ? 4 : ((N <= 4) ? 2 : 1);
    const float4* q4 = reinterpret_cast<const float4*>(g_ctx.q);
    const int n8 = g_ctx.d >> 3;
    int i = 0;
    for (; i + U <= n8; i += U) {
        uint4 xv[N][U];
#pragma unroll
        for (int j = 0; j < N; ++j) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                xv[j][u] = need[j] ? __ldg(reinterpret_cast<const uint4*>(xr[j]) + i + u) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const float4 qa = q4[2 * (i + u)], qb = q4[2 * (i + u) + 1];
#pragma unroll
            for (int j = 0; j < N; ++j) {
                emu_fma8(qa, qb, xv[j][u], acc[j]);
            }
        }
    }
    for (; i < n8; ++i) {
        const float4 qa = q4[2 * i], qb = q4[2 * i + 1];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const uint4 x = need[j] ? __ldg(reinterpret_cast<const uint4*>(xr[j]) + i) : make_uint4(0u, 0u, 0u, 0u);
            emu_fma8(qa, qb, x, acc[j]);
        }
    }
}

// N chains for global columns cols[j] (need[j])
template <int N>
__device__ __forceinline__ void emu_chains_cols(const int (&cols)[N], const bool (&need)[N], float (&acc)[N]) {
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
}

// exact score of one global column
static __device__ __noinline__ float emu_exact(int col) {
    const int cols[1] = {col};
    const bool need[1] = {true};
    float acc[1] = {0.0f};
    emu_chains_cols<1>(cols, need, acc);
    atomicAdd(&g_cnt[1], 1u);
    return acc[0];
}

// I3: approximate thread-queue keys (bit j of mask: slot j) -> exact; the column is colOffset + the stored index
template <int N>
__device__ __forceinline__ void emu_refine_queue(float (&k)[N], const idx_t (&v)[N], unsigned int mask) {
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
    emu_chains_cols<N>(cols, need, acc);
#pragma unroll
    for (int j = 0; j < N; ++j) {
        if (need[j]) {
            k[j] = acc[j];
        }
    }
    atomicAdd(&g_cnt[3], (unsigned int)any);
}

// speculative pass: record the columns of the approximate thread-queue keys
template <int N>
__device__ __forceinline__ void emu_record_queue(const idx_t (&v)[N], unsigned int mask) {
#pragma unroll
    for (int j = 0; j < N; ++j) {
        if ((mask >> j) & 1u) {
            const int pos = atomicAdd(g_ctx.reqCnt, 1);
            if (pos < g_ctx.reqCap) {
                g_ctx.req[pos] = g_ctx.colOffset + (int)v[j];
            }
        }
    }
}

struct RowArgs {
    const float* Q;               // (B x d) fp32 queries
    const float* X;               // (N x d) fp32 index
    const float* E;               // (B) per-row bound
    const float* M;               // (B x ldM) maxima of v over aligned 32-column chunks of the tile (or null)
    long long ldM;
    unsigned int* cnt;            // (B x EMU_NCNT) counters (accumulated)
    const __half* Xh;             // fp16 copy holding X exactly, or null
    int ldh;
    int d;
    float tol_mult;
    int spec;
    int* req;                     // spec: (B x reqCap) requested columns; reqCnt (B)
    int* reqCnt;
    int reqCap;
    const unsigned int* F;        // (B x ldF) bit per tile column: the input holds the exact score (or null)
    long long ldF;
    const int* colOffs;           // TDTR: per-row (block) column offset of its tile, or null (one colOffset for all)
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
        g_ctx.ldh = a.ldh;
        g_ctx.d = a.d;
        g_ctx.tol = (double)a.E[row] * (double)a.tol_mult;
        g_ctx.spec = a.spec;
        g_ctx.req = a.req ? a.req + (size_t)row * a.reqCap : nullptr;
        g_ctx.reqCnt = a.reqCnt ? a.reqCnt + row : nullptr;
        g_ctx.reqCap = a.reqCap;
        g_ctx.colOffset = a.colOffs ? a.colOffs[row] : colOffset;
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

// ---- the emulation around FAISS's add() = addThreadQ + checkThreadQ ---------------------------------------------
// State per thread beside FAISS's: amask = which thread-queue slots hold approximate keys (slot 0 newest; FAISS
// rotates the queue right on every insertion and drops slot NumThreadQ - 1, which by then is empty).
__device__ __forceinline__ bool emu_close(float key, float other, double tol) {
    return fabs((double)key - (double)other) <= tol;     // exact in fp64 (difference of two floats)
}

template <typename H, int NumWarpQ, int NumThreadQ>
struct Emu {
    unsigned int amask = 0;
    // I2 against warpKTop (exact by I1, or the sentinel, against which every real score is decided)
    __device__ inline void decide(H& heap, float& key, bool& exact, idx_t i) {
        if (!exact && !g_ctx.spec && heap.warpKTop != Limits<float>::getMin() &&
            emu_close(key, heap.warpKTop, g_ctx.tol)) {
            key = emu_exact(g_ctx.colOffset + (int)i);
            exact = true;
        }
    }
    __device__ inline void insert(H& heap, float key, bool exact, idx_t i) {
        const int before = heap.numVals;
        heap.addThreadQ(key, i);
        if (heap.numVals != before) {
            amask = ((amask << 1) | (exact ? 0u : 1u)) & ((1u << NumThreadQ) - 1u);
        }
    }
    __device__ inline void add(H& heap, float key, bool exact, idx_t i) {
        decide(heap, key, exact, i);
        insert(heap, key, exact, i);
        if (__any_sync(0xffffffff, heap.numVals == NumThreadQ)) {   // checkThreadQ will merge (FAISS's predicate)
            if (g_ctx.spec) {
                emu_record_queue<NumThreadQ>(heap.threadV, amask);
            } else {
                emu_refine_queue<NumThreadQ>(heap.threadK, heap.threadV, amask);
            }
            amask = 0;
        }
        heap.checkThreadQ();
    }
    __device__ inline void add_remainder(H& heap, float key, bool exact, idx_t i) {
        decide(heap, key, exact, i);
        insert(heap, key, exact, i);
    }
    __device__ inline void before_reduce(H& heap) {
        if (g_ctx.spec) {
            emu_record_queue<NumThreadQ>(heap.threadV, amask);
        } else {
            emu_refine_queue<NumThreadQ>(heap.threadK, heap.threadV, amask);
        }
        amask = 0;
    }
    // skip test: no lane's insertion test (key > warpKTop) can succeed
    __device__ inline bool skip(H& heap, float chunkMax) {
        return heap.warpKTop != Limits<float>::getMin() && (double)chunkMax + g_ctx.tol <= (double)heap.warpKTop;
    }
    __device__ inline void after_step(H& heap) {}
};

template <typename H, int NumThreadQ>
struct Emu<H, 1, NumThreadQ> {
    bool tApprox = false;
    double wmin = -INFINITY;      // warp minimum of a lower bound of the exact threadK (skip test), non-decreasing
    // I2 against threadK (exact, approximate, or the sentinel)
    __device__ inline void decide(H& heap, float& key, bool& exact, idx_t i) {
        if (g_ctx.spec || heap.threadK == Limits<float>::getMin() || (exact && !tApprox)) {
            return;
        }
        const double tol = (exact ? 0.0 : g_ctx.tol) + (tApprox ? g_ctx.tol : 0.0);
        if (emu_close(key, heap.threadK, tol)) {
            if (!exact) {
                key = emu_exact(g_ctx.colOffset + (int)i);
                exact = true;
            }
            if (tApprox) {
                heap.threadK = emu_exact(g_ctx.colOffset + (int)heap.threadV);
                tApprox = false;
            }
        }
    }
    __device__ inline void insert(H& heap, float key, bool exact, idx_t i) {
        const idx_t before = heap.threadV;
        heap.addThreadQ(key, i);
        if (heap.threadV != before) {
            tApprox = !exact;
        }
    }
    __device__ inline void add(H& heap, float key, bool exact, idx_t i) {
        decide(heap, key, exact, i);
        insert(heap, key, exact, i);
        heap.checkThreadQ();
    }
    __device__ inline void add_remainder(H& heap, float key, bool exact, idx_t i) {
        decide(heap, key, exact, i);
        insert(heap, key, exact, i);
    }
    __device__ inline void before_reduce(H& heap) {
        if (tApprox && !g_ctx.spec) {
            heap.threadK = emu_exact(g_ctx.colOffset + (int)heap.threadV);
            atomicAdd(&g_cnt[3], 1u);
        }
        tApprox = false;
    }
    __device__ inline bool skip(H& heap, float chunkMax) {
        return (double)chunkMax + g_ctx.tol <= wmin;
    }
    __device__ inline void after_step(H& heap) {
        double lb = heap.threadK == Limits<float>::getMin() ? -INFINITY
                                                            : (double)heap.threadK - (tApprox ? g_ctx.tol : 0.0);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            lb = fmin(lb, __shfl_xor_sync(0xffffffff, lb, o));
        }
        wmin = lb;
    }
};

// FAISS blockSelect (BlockSelectKernel.cuh) with raw pointers instead of Tensor and FAISS's add() expanded with the
// hooks above (emu = 0: FAISS's own add(); the input then holds exact scores).
// outK != nullptr: write the tile result (keys) to outK; else the final distances to outD.
template <int NumWarpQ, int NumThreadQ, int ThreadsPerBlock>
__global__ void tieBlockSelect(
        const float* in, long long ldIn, long long ncols, int colOffset,
        float* outK, float* outD, idx_t* outV, long long ldOut, int k, RowArgs a, int skip, int emu) {
    typedef BlockSelect<float, idx_t, true, Comparator<float>, NumWarpQ, NumThreadQ, ThreadsPerBlock> Heap;
    constexpr int kNumWarps = ThreadsPerBlock / kWarpSize;
    extern __shared__ __align__(16) unsigned char tie_smem[];
    float* smemK = reinterpret_cast<float*>(tie_smem);
    idx_t* smemV = reinterpret_cast<idx_t*>(tie_smem + 8 * kNumWarps * NumWarpQ);
    float* qs = reinterpret_cast<float*>(smemV + kNumWarps * NumWarpQ);
    setup_row(a, qs, colOffset);

    Heap heap(Limits<float>::getMin(), (idx_t)-1, smemK, smemV, k);
    Emu<Heap, NumWarpQ, NumThreadQ> hook;

    idx_t row = blockIdx.x;
    idx_t i = threadIdx.x;
    const float* inStart = in + row * ldIn + i;
    const float* M = (emu && skip && a.M) ? a.M + row * a.ldM : nullptr;
    const unsigned int* F = (emu && a.F) ? a.F + row * a.ldF : nullptr;
    unsigned int processed = 0, skipped = 0;

    // Whole warps must participate in the selection
    idx_t limit = utils::roundDown(ncols, (idx_t)kWarpSize);

    // FAISS's loop `for (i < limit; i += ThreadsPerBlock) heap.add(*inStart, i)`, written per warp: every lane of
    // a warp makes nsteps = ceil((limit - 32 warp) / ThreadsPerBlock) steps (limit is a multiple of 32), so `i`
    // leaves the loop with FAISS's value. Chunk maxima and flag words are loaded 32 steps at a time.
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const idx_t A = limit - (idx_t)warp * kWarpSize;
    const idx_t nsteps = A > 0 ? (A + ThreadsPerBlock - 1) / ThreadsPerBlock : 0;
    float mreg = 0.f;
    unsigned int freg = 0u;
    for (idx_t st = 0; st < nsteps; ++st, i += ThreadsPerBlock, inStart += ThreadsPerBlock) {
        if (!emu) {
            heap.add(*inStart, (idx_t)i);
            continue;
        }
        if ((st & 31) == 0 && (M || F)) {
            const idx_t ss = st + lane;
            const idx_t c = ss * kNumWarps + warp;           // == (ss * ThreadsPerBlock + 32 warp) / 32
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
        hook.add(heap, *inStart, ((fw >> lane) & 1u) != 0u, (idx_t)i);
        if (M) {
            hook.after_step(heap);
        }
    }

    // Handle last remainder fraction of a warp of elements
    if (i < ncols) {
        if (!emu) {
            heap.addThreadQ(*inStart, (idx_t)i);
        } else {
            const bool ex = F ? ((F[i >> 5] >> (i & 31)) & 1u) != 0u : false;
            hook.add_remainder(heap, *inStart, ex, (idx_t)i);
        }
    }

    if (emu) {
        hook.before_reduce(heap);
    }
    heap.reduce();

    for (int j = threadIdx.x; j < k; j += ThreadsPerBlock) {
        if (outK) {
            outK[row * ldOut + j] = smemK[j];
        } else {
            outD[row * ldOut + j] = smemK[j];
        }
        outV[row * ldOut + j] = smemV[j];
    }
    finish_row(a, processed, skipped);
}

// FAISS blockSelectPair (BlockSelectKernel.cuh), raw pointers instead of Tensor; the inputs are exact.
template <int NumWarpQ, int NumThreadQ, int ThreadsPerBlock>
__global__ void tieBlockSelectPair(
        const float* inK, const idx_t* inV, long long ldIn, long long ncols,
        float* outK, idx_t* outV, long long ldOut, int k) {
    constexpr int kNumWarps = ThreadsPerBlock / kWarpSize;

    __shared__ float smemK[kNumWarps * NumWarpQ];
    __shared__ idx_t smemV[kNumWarps * NumWarpQ];

    BlockSelect<float, idx_t, true, Comparator<float>, NumWarpQ, NumThreadQ, ThreadsPerBlock> heap(
            Limits<float>::getMin(), (idx_t)-1, smemK, smemV, k);

    // Grid is exactly sized to rows available
    idx_t row = blockIdx.x;

    idx_t i = threadIdx.x;
    const float* inKStart = inK + row * ldIn + i;
    const idx_t* inVStart = inV + row * ldIn + i;

    // Whole warps must participate in the selection
    idx_t limit = utils::roundDown(ncols, (idx_t)kWarpSize);

    for (; i < limit; i += ThreadsPerBlock) {
        heap.add(*inKStart, *inVStart);
        inKStart += ThreadsPerBlock;
        inVStart += ThreadsPerBlock;
    }

    // Handle last remainder fraction of a warp of elements
    if (i < ncols) {
        heap.addThreadQ(*inKStart, *inVStart);
    }

    heap.reduce();

    for (int i = threadIdx.x; i < k; i += ThreadsPerBlock) {
        outK[row * ldOut + i] = smemK[i];
        outV[row * ldOut + i] = smemV[i];
    }
}

// FAISS incrementIndex (DistanceUtils.cuh): indices[i][tile * k + j] += tile * increment, for every slot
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
    return (size_t)(8 + sizeof(idx_t)) * (T / 32) * WQ + sizeof(float) * ((d + 3) & ~3) + 16;
}

template <int WQ, int TQ>
static int launch_tile(const float* in, long long ldIn, long long ncols, int colOffset, float* outK, float* outD,
                       idx_t* outV, long long ldOut, int k, int rows, RowArgs a, int skip, int emu, cudaStream_t st) {
    constexpr int T = (WQ <= 1024) ? 128 : 64;
    size_t smem = smem_bytes<T>(WQ, a.d);
    auto kern = tieBlockSelect<WQ, TQ, T>;
    cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (e != cudaSuccess) return (int)e;
    kern<<<rows, T, smem, st>>>(in, ldIn, ncols, colOffset, outK, outD, outV, ldOut, k, a, skip, emu);
    return (int)cudaGetLastError();
}

template <int WQ, int TQ>
static int launch_pair(const float* inK, const idx_t* inV, long long ldIn, long long ncols, float* outD,
                       idx_t* outV, long long ldOut, int k, int rows, cudaStream_t st) {
    constexpr int T = (WQ <= 1024) ? 128 : 64;
    tieBlockSelectPair<WQ, TQ, T><<<rows, T, 0, st>>>(inK, inV, ldIn, ncols, outD, outV, ldOut, k);
    return (int)cudaGetLastError();
}

static inline RowArgs make_args(const void* Q, const void* X, const void* E, const void* M, long long ldM, void* cnt,
                                int d, float tol_mult, const void* Xh, int ldh, int spec, void* req, void* reqCnt,
                                int reqCap, const void* F, long long ldF) {
    RowArgs a;
    a.Q = (const float*)Q;
    a.X = (const float*)X;
    a.E = (const float*)E;
    a.M = (const float*)M;
    a.ldM = ldM;
    a.cnt = (unsigned int*)cnt;
    a.Xh = (const __half*)Xh;
    a.ldh = ldh;
    a.d = d;
    a.tol_mult = tol_mult;
    a.spec = spec;
    a.req = (int*)req;
    a.reqCnt = (int*)reqCnt;
    a.reqCap = reqCap;
    a.F = (const unsigned int*)F;
    a.ldF = ldF;
    a.colOffs = nullptr;
    return a;
}

#define TIE_ARGS_TILE                                                                                        \
    int emu, const void *in, long long ldIn, long long ncols, int colOffset, void *outK, void *outD, void *outV,   \
            long long ldOut, int k, int rows, const void *Q, const void *X, const void *E, const void *M,          \
            long long ldM, void *cnt, int d, float tol_mult, int skip, const void *Xh, int ldh, void *H,           \
            unsigned int hmask, int lazy, int spec, void *req, void *reqCnt, int reqCap, const void *F,            \
            long long ldF, void *stream
#define TIE_ARGS_PAIR                                                                                        \
    int emu, const void *inK, const void *inV, long long ldIn, long long ncols, void *outD, void *outV,            \
            long long ldOut, int k, int rows, const void *Q, const void *X, const void *E, void *cnt, int d,       \
            float tol_mult, const void *Xh, int ldh, void *H, unsigned int hmask, int lazy, void *stream

// The eight k buckets of BlockSelectFloat.cu are compiled as separate translation units (-DTIE_BUCKET=0..7); the
// dispatcher (no TIE_BUCKET) maps k to the bucket exactly as runBlockSelect does.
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

int TIE_CAT(tie_tile_b, TIE_BUCKET)(TIE_ARGS_TILE) {
    RowArgs a = make_args(Q, X, E, M, ldM, cnt, d, tol_mult, Xh, ldh, spec, req, reqCnt, reqCap, F, ldF);
    if (lazy == 2) a.colOffs = (const int*)H;      // TDTR: each row (block) is one (query, tile) pair
    return launch_tile<TIE_WQ, TIE_TQ>((const float*)in, ldIn, ncols, colOffset, (float*)outK, (float*)outD,
                                       (idx_t*)outV, ldOut, k, rows, a, skip, emu, (cudaStream_t)stream);
}

int TIE_CAT(tie_pair_b, TIE_BUCKET)(TIE_ARGS_PAIR) {
    return launch_pair<TIE_WQ, TIE_TQ>((const float*)inK, (const idx_t*)inV, ldIn, ncols, (float*)outD,
                                       (idx_t*)outV, ldOut, k, rows, (cudaStream_t)stream);
}

#else  // dispatcher

#define TIE_DECL(B)                    \
    int tie_tile_b##B(TIE_ARGS_TILE);  \
    int tie_pair_b##B(TIE_ARGS_PAIR);
TIE_DECL(0)
TIE_DECL(1)
TIE_DECL(2)
TIE_DECL(3)
TIE_DECL(4)
TIE_DECL(5)
TIE_DECL(6)
TIE_DECL(7)

// runBlockSelect / runBlockSelectPair: k == 1 -> 1, <= 32, <= 64, <= 128, <= 256, <= 512, <= 1024, <= 2048
static int bucket_of(int k) {
    return k == 1 ? 0 : k <= 32 ? 1 : k <= 64 ? 2 : k <= 128 ? 3 : k <= 256 ? 4 : k <= 512 ? 5 : k <= 1024 ? 6
           : k <= 2048 ? 7 : -1;
}

// unit test of the exact-score path: out[i] = the FMA chain of the query Q (one row) with column cols[i]
static __global__ void tieDotKernel(const float* Q, const float* X, const __half* Xh, int ldh, int d, const int* cols,
                                    int n, float* out) {
    extern __shared__ __align__(16) unsigned char tie_smem[];
    float* qs = reinterpret_cast<float*>(tie_smem);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        qs[i] = Q[i];
    }
    if (threadIdx.x == 0) {
        g_ctx.q = qs;
        g_ctx.X = X;
        g_ctx.Xh = Xh;
        g_ctx.ldh = ldh;
        g_ctx.d = d;
    }
    if (threadIdx.x < EMU_NCNT) {
        g_cnt[threadIdx.x] = 0;
    }
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = emu_exact(cols[i]);
    }
}

extern "C" {

// One column tile: in (rows x ncols, row stride ldIn) scores of columns [colOffset, colOffset + ncols).
// emu = 1: emulation (approximate scores, flags F, chunk maxima M); emu = 0: exact scores, FAISS's add() path.
// outK (tile result keys) if not null, else outD (final distances). (hmask: unused, kept for the ABI.)
// lazy == 2 (TDTR): H is an int array of per-row column offsets -- row b of `in` holds the scores of the tile that
// starts at column H[b] (one CUDA block per (query, tile) pair; Q, E, M, cnt and the outputs are per pair). Other
// lazy values: H unused.
int tie_tile(TIE_ARGS_TILE) {
#define TIE_CALL_T(B) \
    tie_tile_b##B(emu, in, ldIn, ncols, colOffset, outK, outD, outV, ldOut, k, rows, Q, X, E, M, ldM, cnt, d, \
                  tol_mult, skip, Xh, ldh, H, hmask, lazy, spec, req, reqCnt, reqCap, F, ldF, stream)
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

// FAISS's pair pass over the numColTiles * k tile results (exact)
int tie_pair(TIE_ARGS_PAIR) {
#define TIE_CALL_P(B) \
    tie_pair_b##B(emu, inK, inV, ldIn, ncols, outD, outV, ldOut, k, rows, Q, X, E, cnt, d, tol_mult, Xh, ldh, H, \
                  hmask, lazy, stream)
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

int tie_increment(void* indices, long long rows, long long ld, int k, long long increment, void* stream) {
    // runIncrementIndex: grid (numTiles, rows), block min(k, maxThreads); rows grid-strided over gridDim.y
    int ntiles = (int)(ld / k);
    int gy = rows < 65535 ? (int)rows : 65535;
    dim3 grid(ntiles, gy);
    int block = k < 1024 ? k : 1024;
    tieIncrementIndex<<<grid, block, 0, (cudaStream_t)stream>>>((idx_t*)indices, rows, ld, k, (idx_t)increment);
    return (int)cudaGetLastError();
}

int tie_dot(const void* Q, const void* X, const void* Xh, int ldh, int d, const void* cols, int n, void* out,
            void* stream) {
    tieDotKernel<<<(n + 127) / 128, 128, sizeof(float) * (((d + 3) & ~3) + 4), (cudaStream_t)stream>>>(
            (const float*)Q, (const float*)X, (const __half*)Xh, ldh, d, (const int*)cols, n, (float*)out);
    return (int)cudaGetLastError();
}

int tie_key_bytes() {
    return 8;
}

int tie_ncnt() {
    return EMU_NCNT;
}

} // extern "C"
#endif
