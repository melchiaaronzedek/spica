"""Exhaustive geometry checks of FAISS 1.8.0's block selectors (K >= 2), CPU only.

What is checked here is a TRANSCRIPTION of the source (line numbers refer to the verbatim FAISS 1.8.0 files in
faiss_src_dl/faiss-1.8.0/faiss/gpu/utils, byte-identical to code/tieemu/faiss_v1.8.0). The static PTX taint
analysis separately shows that no shared
address depends on data or on comparison outcomes, so the address sets enumerated here are the only ones possible.

 C1 loop identity (tieemu.cu l.432-440 vs BlockSelectKernel.cuh l.47-56): for every warp, FAISS's
    `for (i = tid; i < limit; i += T)` makes exactly nsteps = ceil((limit - 32 w) / T) (or 0) iterations in every
    lane, and leaves i = tid + nsteps*T, for every limit that is a multiple of 32. Exhaustive over limit <= 2^16,
    all tids, T in {64, 128}; plus the algebraic argument in PROOF.md for all limits.
 C2 phase-A ownership (Select.cuh l.177-187, 235, 253-278): for every bucket (WQ, TQ, T) and every k the bucket
    serves, each warp touches only [w WQ, (w+1) WQ) of smemK/smemV; the only cross-lane address in a warp is
    warpK[k-1]; written only by lane (k-1) mod 32.
 C3 block-merge steps (MergeNetworkBlock.cuh, Select.cuh l.32-135 FinalBlockMerge): for every bucket, enumerate
    each compare-exchange step between two __syncthreads; check (a) every address is inside the shared arrays,
    (b) no address is touched by two threads in one step (so no read-write or write-write pair between threads),
    (c) every thread reaches the same barriers (the barrier is outside the `if`).
 C4 0-1 principle for the block merges: the merge sequence FinalBlockMerge is a comparator network (positions
    fixed by geometry), so it sorts / keeps the top half of every input iff it does so for every 0-1 input whose
    kNumWarps lists are each sorted. Exhaustive over all sorted 0-1 inputs (counts per list), for every bucket.
"""
import itertools
import json
import os
import sys

KW = 32
BUCKETS = [(32, 2), (64, 3), (128, 3), (256, 4), (512, 8), (1024, 8), (2048, 8)]   # BlockSelectFloat.cu l.14-22
K_RANGE = {32: (2, 32), 64: (33, 64), 128: (65, 128), 256: (129, 256), 512: (257, 512), 1024: (513, 1024),
           2048: (1025, 2048)}                                                       # BlockSelectFloat.cu l.55-73


def threads_of(WQ):
    return 128 if WQ <= 1024 else 64                                                 # BlockSelectImpl.cuh l.46


# ---------------------------------------------------------------------------------------------------------- C1
def check_c1(maxlimit=1 << 16):
    bad = 0
    n = 0
    for T in (64, 128):
        for limit in range(0, maxlimit + 1, 32):
            for tid in range(T):
                w = tid // 32
                it, i = 0, tid
                while i < limit:
                    i += T
                    it += 1
                A = limit - 32 * w
                ns = (A + T - 1) // T if A > 0 else 0
                n += 1
                if ns != it or tid + ns * T != i:
                    bad += 1
    return dict(cases=n, failures=bad)


# ---------------------------------------------------------------------------------------------------------- C2
def check_c2():
    out = []
    for WQ, TQ in BUCKETS:
        T = threads_of(WQ)
        nw = T // 32
        lo, hi = K_RANGE[WQ]
        bad = 0
        for k in range(lo, hi + 1):
            km1 = k - 1
            for w in range(nw):
                base = w * WQ
                for lane in range(32):
                    addrs = [base + i * 32 + lane for i in range(WQ // 32)]     # l.184, 255, 276 (i*32 + lane)
                    addrs.append(base + km1)                                     # l.235 warpK[kMinus1]
                    if any(not (base <= a < base + WQ) for a in addrs):
                        bad += 1
                # cross-lane: positions written by a lane are {i*32 + lane}; warpK[k-1] is written by lane (k-1)%32
                writer = [lane for lane in range(32) if km1 in [i * 32 + lane for i in range(WQ // 32)]]
                if writer != [km1 % 32]:
                    bad += 1
        out.append(dict(WQ=WQ, T=T, ks=hi - lo + 1, failures=bad))
    return out


# ---------------------------------------------------------------------------------------------------------- C3/C4
def block_merge_small_steps(NumThreads, N, L, AllThreads, FullMerge, offset):
    """steps of blockMergeSmall (MergeNetworkBlock.cuh l.32-111): list of [(thread, a, b)] per barrier interval;
    the comparator puts the 'better' key at a (Dir handled by the caller)"""
    steps = []
    st = []
    for t in range(NumThreads):
        if AllThreads or t < N * L:
            mergeId, tid = t // L, t % L
            base = offset + 2 * L * mergeId
            pos = L - 1 - tid
            stride = 2 * tid + 1
            st.append((t, base + pos, base + pos + stride))
    steps.append(st)
    stride = L // 2
    while stride > 0:                         # l.81: FullMerge is NOT used by blockMergeSmall (all strides run)
        st = []
        for t in range(NumThreads):
            if AllThreads or t < N * L:
                mergeId, tid = t // L, t % L
                base = offset + 2 * L * mergeId
                pos = 2 * tid - (tid & (stride - 1))
                st.append((t, base + pos, base + pos + stride))
        steps.append(st)
        stride //= 2
    return steps


def block_merge_large_steps(NumThreads, L, FullMerge, offset):
    """blockMergeLarge (l.122-203)"""
    steps = []
    per = L // NumThreads
    st = []
    for t in range(NumThreads):
        for loop in range(per):
            tid = loop * NumThreads + t
            st.append((t, offset + L - 1 - tid, offset + L - 1 - tid + 2 * tid + 1))
    steps.append(st)
    second = per if FullMerge else per // 2
    stride = L // 2
    while stride > 0:
        st = []
        for t in range(NumThreads):
            for loop in range(second):
                tid = loop * NumThreads + t
                pos = 2 * tid - (tid & (stride - 1))
                st.append((t, offset + pos, offset + pos + stride))
        steps.append(st)
        stride //= 2
    return steps


def block_merge_steps(NumThreads, N, L, FullMerge=True):
    """blockMerge (l.305-318) -> BlockMerge::merge (l.229-293)"""
    if L <= NumThreads:
        par = NumThreads // L
        if N < par:
            return block_merge_small_steps(NumThreads, N, L, False, FullMerge, 0)
        steps = []
        for i in range(N // par):
            steps += block_merge_small_steps(NumThreads, N, L, True, FullMerge, i * par * 2 * L)
        return steps
    steps = []
    for i in range(N):
        steps += block_merge_large_steps(NumThreads, L, FullMerge, i * 2 * L)
    return steps


def final_block_merge_steps(nw, T, WQ):
    """FinalBlockMerge (Select.cuh l.32-135)"""
    if nw == 1:
        return []
    if nw == 2:
        return block_merge_steps(T, T // (KW * 2), WQ, False)
    if nw == 4:
        return block_merge_steps(T, T // (KW * 2), WQ) + block_merge_steps(T, T // (KW * 4), WQ * 2, False)
    raise ValueError(nw)


def merge_calls(nw, T, WQ):
    """the blockMerge calls of FinalBlockMerge with their (N, L, FullMerge)"""
    if nw == 2:
        return [(T // (KW * 2), WQ, False)]
    if nw == 4:
        return [(T // (KW * 2), WQ, True), (T // (KW * 4), WQ * 2, False)]
    return []


def zero_one_merge(NumThreads, N, L, FullMerge, chunk=8192):
    """0-1 principle, exhaustive: for each of the N list pairs (2L positions each) and every pair of sorted
    (descending) 0-1 lists, after the steps of this blockMerge call positions [0, L) of the pair hold the L largest
    values in descending order (and, when the call is a full merge, all 2L positions are sorted).
    The comparator (a, b) leaves max at a (Dir = false with Comp::lt: swap iff key[a] < key[b])."""
    import numpy as np
    steps = block_merge_steps(NumThreads, N, L, FullMerge)
    width = 2 * L * N
    pairs = [(c1, c2) for c1 in range(L + 1) for c2 in range(L + 1)]
    bad = 0
    for p0 in range(0, len(pairs), chunk):
        P = np.array(pairs[p0:p0 + chunk])
        R = len(P)
        ar = np.arange(L)
        one = np.concatenate([(ar[None, :] < P[:, :1]), (ar[None, :] < P[:, 1:2])], axis=1)   # (R, 2L)
        key = np.tile(one, (1, N)).astype(np.int8)                                         # same pair in all N
        for st in steps:
            A = np.array([a for _, a, _ in st]); B = np.array([b for _, _, b in st])
            ka, kb = key[:, A], key[:, B]
            key[:, A] = np.maximum(ka, kb); key[:, B] = np.minimum(ka, kb)
        tot = P.sum(1)
        for m in range(N):
            seg = key[:, 2 * L * m: 2 * L * (m + 1)]
            want_top = (ar[None, :] < np.minimum(tot, L)[:, None]).astype(np.int8)
            okr = (seg[:, :L] == want_top).all(1)
            if FullMerge:
                ar2 = np.arange(2 * L)
                okr &= (seg == (ar2[None, :] < tot[:, None]).astype(np.int8)).all(1)
            bad += int((~okr).sum())
    return len(pairs), bad


def check_c3_c4():
    res = []
    for WQ, TQ in BUCKETS:
        T = threads_of(WQ)
        nw = T // 32
        size = nw * WQ
        steps = final_block_merge_steps(nw, T, WQ)
        race = oob = 0
        for st in steps:
            owner = {}
            for t, a, b in st:
                for x in (a, b):
                    if not (0 <= x < size):
                        oob += 1
                    if x in owner and owner[x] != t:
                        race += 1
                    owner[x] = t
        calls = []
        for (N, L, FM) in merge_calls(nw, T, WQ):
            ncase, bad = zero_one_merge(T, N, L, FM)
            calls.append(dict(N=N, L=L, full=FM, sorted_01_pairs=ncase, failures=bad))
        res.append(dict(WQ=WQ, T=T, warps=nw, merge_steps=len(steps),
                        comparators=sum(len(s) for s in steps), races=race, out_of_bounds=oob,
                        zero_one=calls, zero_one_failures=sum(c["failures"] for c in calls)))
        print(res[-1], flush=True)
    return res


def main():
    out = {"c1_loop_identity": check_c1(), "c2_phaseA_ownership": check_c2(), "c3_c4_block_merge": check_c3_c4()}
    ok = (out["c1_loop_identity"]["failures"] == 0 and all(r["failures"] == 0 for r in out["c2_phaseA_ownership"])
          and all(r["races"] == 0 and r["out_of_bounds"] == 0 and r["zero_one_failures"] == 0
                  for r in out["c3_c4_block_merge"]))
    out["all_pass"] = ok
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "selector_geometry.json")
    json.dump(out, open(p, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
