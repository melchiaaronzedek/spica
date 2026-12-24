"""review1: exhaustive 0-1 check of FAISS 1.8.0's WARP-level networks (utils/MergeNetworkWarp.cuh), which PROOF 2.5
leaves as "tested". Transcription by the reviewer (independent of the author's code); CPU only.

Layout: a register array k[N] in a warp is N x 32 values; list position of (register r, lane l) is r*32 + l
(Select.cuh l.255/276: warpK[i*32 + laneId] <-> warpKRegisters[i]).
d = the network's Dir template argument (= !Dir of the selector: Select.cuh l.247, 269).
  selector Dir=true (largest first, IP)  -> d=False -> lists descending;  selector Dir=false (L2) -> d=True -> ascending.

Structural induction (restricted 0-1 principle: every step is min/max on keys, so it commutes with monotone maps;
a merge is correct on all inputs iff it is correct on all 0-1 inputs whose two input lists are sorted):
 W1 warpBitonicMergeLE16<L, IsBitonic=false>, L = 1..16: two sorted L-lists in each 2L-lane block -> sorted 2L block.
    => BitonicSortStep<1> sorts the 32 lanes.
 W2 warpMergeAnyRegisters<N1, N2, FullMerge=true> for the (N1, N2) that BitonicSortStep<NumThreadQ> uses,
    NumThreadQ in {2, 3, 4, 8}: sorted k1 (32 N1), sorted k2 (32 N2) -> k1 ++ k2 sorted.
    => warpSortAnyRegisters<NumThreadQ> sorts the thread queues.
 W3 mergeWarpQ's warpMergeAnyRegisters<NumWarpQ/32, NumThreadQ, FullMerge=false> for the 7 buckets:
    sorted warp queue k1, sorted thread queues k2 -> k1 = the best 32 N1 of the union, sorted.
"""
import json, os, sys
import numpy as np
LANE = np.arange(32)

def better_first(a, b, d):          # Comp used as 'd ? gt : lt'
    return (a > b) if d else (a < b)

def le16(k, L, d, bitonic):         # k: (C, 32)
    def step(k, mask, smallbit):
        other = k[:, LANE ^ mask]
        small = (LANE & smallbit) == 0
        s = np.where(small[None, :], better_first(k, other, d), better_first(other, k, d)) if True else None
        # Dir: s = small ? gt(k, other) : lt(k, other)  == small ? bf(k,other,d) : bf(other,k,d)... for d=True
        return np.where(s, other, k)
    if not bitonic:
        k = step(k, 2 * L - 1, L)
    stride = L if bitonic else L // 2
    while stride > 0:
        k = step(k, stride, stride)
        stride //= 2
    return k

def cs(k, i, j, d):                 # swap(s, ka, kb) with s = d ? gt(ka,kb) : lt(ka,kb)
    a, b = k[:, i].copy(), k[:, j].copy()
    s = better_first(a, b, d)
    k[:, i] = np.where(s, b, a); k[:, j] = np.where(s, a, b)

def ispow2(n): return n & (n - 1) == 0
def nhp2(n): return 2 * n if ispow2(n) else 1 << n.bit_length()

def merge_step(k, d, low):          # k: (C, N, 32), in place; BitonicMergeStep<N, Dir, Low, Pow2>
    N = k.shape[1]
    if N == 1:
        k[:, 0] = le16(k[:, 0], 16, d, True); return
    if ispow2(N):
        for i in range(N // 2): cs(k, i, i + N // 2, d)
        a = k[:, :N // 2].copy(); merge_step(a, d, True); k[:, :N // 2] = a
        b = k[:, N // 2:].copy(); merge_step(b, d, False); k[:, N // 2:] = b
        return
    P = nhp2(N)
    for i in range(N - P // 2): cs(k, i, i + P // 2, d)
    lo = (N - P // 2) if low else P // 2
    a = k[:, :lo].copy(); merge_step(a, d, True); k[:, :lo] = a
    b = k[:, lo:].copy(); merge_step(b, d, False); k[:, lo:] = b

def warp_merge(k1, k2, d, full):    # warpMergeAnyRegisters<N1, N2, Dir, FullMerge>
    N1, N2 = k1.shape[1], k2.shape[1]
    for i in range(min(N1, N2)):
        ka, kb = k1[:, N1 - 1 - i].copy(), k2[:, i].copy()
        oka, okb = ka[:, ::-1], kb[:, ::-1]                     # shfl_xor(., 31)
        swapa = better_first(ka, okb, d)
        k1[:, N1 - 1 - i] = np.where(swapa, okb, ka)
        if full:
            swapb = better_first(oka, kb, d)                    # d ? lt(kb, otherKa) : gt(kb, otherKa)
            k2[:, i] = np.where(swapb, oka, kb)
    merge_step(k1, d, True)
    if full:
        merge_step(k2, d, False)

def sorted01(n, d):
    """all sorted 0-1 lists of length n in the order the network with Dir=d produces: (n+1, n)"""
    c = np.arange(n + 1)[:, None]; p = np.arange(n)[None, :]
    return ((p < c) if not d else (p >= n - c)).astype(np.int8)   # d=False: descending (ones first)

def run():
    res = {"W1": [], "W2": [], "W3": []}
    for d in (False, True):
        for L in (1, 2, 4, 8, 16):
            S = sorted01(L, d)
            a = np.repeat(S, L + 1, 0); b = np.tile(S, (L + 1, 1))
            blk = np.concatenate([a, b], 1)                       # (cases, 2L)
            k = np.tile(blk, (1, 16 // L))
            out = le16(k, L, d, False)
            want = np.sort(blk, 1); want = want[:, ::-1] if not d else want
            bad = int((out != np.tile(want, (1, 16 // L))).any(1).sum())
            res["W1"].append(dict(netDir=d, L=L, cases=len(k), failures=bad))
        for N1, N2 in ((1, 1), (1, 2), (2, 2), (4, 4)):
            A, B = sorted01(32 * N1, d), sorted01(32 * N2, d)
            k1 = np.repeat(A, len(B), 0).reshape(-1, N1, 32).copy(); k2 = np.tile(B, (len(A), 1)).reshape(-1, N2, 32).copy()
            allv = np.concatenate([k1.reshape(len(k1), -1), k2.reshape(len(k2), -1)], 1)
            want = np.sort(allv, 1); want = want[:, ::-1] if not d else want
            warp_merge(k1, k2, d, True)
            out = np.concatenate([k1.reshape(len(k1), -1), k2.reshape(len(k2), -1)], 1)
            res["W2"].append(dict(netDir=d, N1=N1, N2=N2, cases=len(out), failures=int((out != want).any(1).sum())))
        for WQ, TQ in ((32, 2), (64, 3), (128, 3), (256, 4), (512, 8), (1024, 8), (2048, 8)):
            N1, N2 = WQ // 32, TQ
            A, B = sorted01(32 * N1, d), sorted01(32 * N2, d)
            bad = n = 0
            ch = max(1, (1 << 26) // (32 * (N1 + N2) * len(B)))
            for a0 in range(0, len(A), ch):
                Ab = A[a0:a0 + ch]
                k1 = np.repeat(Ab, len(B), 0).reshape(-1, N1, 32).copy(); k2 = np.tile(B, (len(Ab), 1)).reshape(-1, N2, 32).copy()
                ones = k1.reshape(len(k1), -1).sum(1, dtype=np.int64) + k2.reshape(len(k2), -1).sum(1, dtype=np.int64)
                n1 = 32 * N1; p = np.arange(n1)[None, :]
                if not d:      # best = 1 (largest first): top n1 has min(ones, n1) ones, first
                    want = (p < np.minimum(ones, n1)[:, None]).astype(np.int8)
                else:          # best = 0 (smallest first): zeros = total - ones; top n1 = min(zeros, n1) zeros first
                    zeros = 32 * (N1 + N2) - ones
                    want = (p >= np.minimum(zeros, n1)[:, None]).astype(np.int8)
                warp_merge(k1, k2, d, False)
                bad += int((k1.reshape(len(k1), -1) != want).any(1).sum()); n += len(k1)
            res["W3"].append(dict(netDir=d, WQ=WQ, TQ=TQ, cases=n, failures=bad))
            print(res["W3"][-1], flush=True)
    res["all_pass"] = all(r["failures"] == 0 for v in ("W1", "W2", "W3") for r in res[v])
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "r1_warp_networks_01.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "W3"}, indent=0)); print("all_pass", res["all_pass"])
run()
