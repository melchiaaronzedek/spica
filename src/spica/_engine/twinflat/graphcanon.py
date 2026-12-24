"""canonical mode as one CUDA graph per (query height, k) (TIE_ORDER = "canonical", inner product).

Same contract and certificate as canonical.CanonicalIP (see canonical.py); what changes is the execution: every step of a
batch runs on the GPU with fixed shapes and bounded buffers, captured once into a CUDA graph and replayed, so a call costs
one host-to-device copy, one replay and one device-to-host copy instead of ~300 kernel launches and ~40 host syncs.

  1. quantize, per-row bound and margin m (bounds.combine, fp32-accumulator form, directed cut) -- as _Shard.search.
  2. pass A: the package's fused TMA kernel (_fused._fa_blockmax_tma, the configuration the shard uses: probed by the
     add-on) -> block maxima MX (fp32 accumulators, BN-wide blocks). on a shard whose TMA pass A cannot
     run and whose plain pass A passed the add-on's probe (fa_plain), _fused.block_max_plain in its configuration.
  3. witness and cut: group maxima of G consecutive blocks (_fused._gmax; comparisons only), t = K-th largest group
     maximum (K distinct groups -> K distinct columns with score >= t: a valid tau for Theorem 2, <= the block-level
     tau, so the candidate set is a superset of the non-graph path's), cut = cut_down(t, 2m) (directed).
  4. work list (comparisons only): every (32-row group, block) with a block maximum >= the row's cut;
     the list capacity is every possible pair, so it cannot overflow.
  5. pass B (_fbg below): the fp16 x fp16 -> fp32-accumulator recomputation of each listed block for its 32 rows,
     arithmetic identical to _fused._fb_sparse (same tl.dot k-loop, BK, operand layout); a persistent loop over the
     list; every hit (score >= cut) gets a per-row slot from a per-hit atomic row counter (repair:
     no bulk reservation). This kernel is probed for Assumption 1 by the add-on (v9_calib) like _fb_sparse.
  6. exact values (_rn32): fp64 sums of the exact fp32 products of each candidate, interval e = gamma_d(2^-53)
     ||q|| ||x_j|| (rounded outward), RN32 of both ends; equal -> certified RN32 value (Lemma C2), else the row is
     flagged.
  7. selection (_sel): K rounds of (largest value, smallest id among equal values) per row.
  Flags per row (any -> the row is recomputed by the non-graph CanonicalIP path, which escalates exactly or runs the
  brute force): 1 candidate slots overflow, 2 fewer than K candidates, 4 invalid candidate, 16 non-finite maximum,
  128 an RN32 interval holds an fp32 boundary. So the graph never returns a row it has not certified.
Guards against a stale capture: the graph reads the static query buffer, which every call overwrites first; the index
arrays are fixed for the life of the graph (the searcher is dropped on add/reset); test_v9 refreshes queries
(reversed order, then the original) and compares bytes.
"""
import numpy as np
import torch
import triton
import triton.language as tl

from . import bounds as _bounds
from .core import norm64_up, cut_down, fp16_normal

GR = 32                    # rows per work item (pass B)
K_MAX = 128                # larger k: the non-graph path (FAISS-order reference graph: unchanged in r9)
K_MAX_CANON = 1024         # canonical graph up to k = 1024; overflow -> flag 1 -> non-graph path
ROWS_MAX = 4096            # larger query heights: the non-graph path (launch costs are amortised there)
PROGRAMS_PER_SM = 4        # persistent pass-B programs per SM
FB_WARPS, FB_STAGES = 4, 3  # pass-B configuration (= _fused.FB_CONFIGS[0]); probed by the add-on


GT_MIN_K = 32              # k >= this -> a tighter witness: groups of G <= NB / (GT_FACTOR k) blocks (power of two,
GT_FACTOR = 64             #     >= 1). K distinct groups still give K distinct columns (Theorem 2's tau); a smaller G
                           #     raises t (fewer pass-B blocks) at the price of a larger top-k over the group maxima


def g_tight(fk, NB, k):
    G = fk._group_for(NB, k)
    if k >= GT_MIN_K:
        cap = max(1, NB // (GT_FACTOR * k))
        while G > 1 and G > cap:
            G //= 2
    return G


def cap_for(k):
    return 1024 if k <= 16 else 2048 if k <= 64 else 4096


@triton.jit
def _work(MX, THR, WQ, WB, WN, FL, M, NB, WCAP, QG: tl.constexpr, BC: tl.constexpr):
    g = tl.program_id(0)
    b = tl.program_id(1) * BC + tl.arange(0, BC)
    r = g * QG + tl.arange(0, QG)
    mask = (r[:, None] < M) & (b[None, :] < NB)
    v = tl.load(MX + r.to(tl.int64)[:, None] * NB + b[None, :], mask=mask, other=float("-inf"))
    t = tl.load(THR + r, mask=r < M, other=float("inf"))
    bad = ((v != v) | (v == float("inf"))) & mask
    badrow = tl.sum(bad.to(tl.int32), axis=1) > 0
    tl.atomic_or(FL + r, 16, mask=badrow & (r < M))
    hit = (v >= t[:, None]) & mask
    active = tl.sum(hit.to(tl.int32), axis=0) > 0
    count = tl.sum(active.to(tl.int32), axis=0)
    if count > 0:
        base = tl.atomic_add(WN, count, sem="relaxed")
        pos = base + tl.cumsum(active.to(tl.int32), axis=0) - 1
        valid = active & (pos < WCAP)
        tl.store(WQ + pos, g + tl.zeros((BC,), tl.int32), mask=valid)
        tl.store(WB + pos, b, mask=valid)


@triton.jit
def _fbg(Q, X, THR, WQ, WB, WN, C, CNT, M, N, CAP, WCAP, SX, NPROG: tl.constexpr, D: tl.constexpr, BK: tl.constexpr,
         BN: tl.constexpr, GR: tl.constexpr):
    """pass B over the work list (persistent): rows g GR .. g GR + GR - 1 against block b; the dot loop is _fb_sparse's"""
    total = tl.minimum(tl.load(WN), WCAP)
    for w in range(tl.program_id(0), total, NPROG):
        g = tl.load(WQ + w)
        j = tl.load(WB + w)
        i = tl.arange(0, GR)
        rr = g * GR + i
        mrow = rr < M
        rn = j * BN + tl.arange(0, BN)
        acc = tl.zeros((GR, BN), dtype=tl.float32)
        for k0 in range(0, D, BK):
            rk = k0 + tl.arange(0, BK)
            a = tl.load(Q + rr.to(tl.int64)[:, None] * D + rk[None, :], mask=mrow[:, None], other=0.0)
            b = tl.load(X + rn.to(tl.int64)[None, :] * SX + rk[:, None], mask=rn[None, :] < N, other=0.0)
            acc = tl.dot(a, b, acc)
        th = tl.load(THR + rr, mask=mrow, other=float("inf"))
        hit = (acc >= th[:, None]) & mrow[:, None] & (rn[None, :] < N)
        pos = tl.atomic_add(CNT + rr[:, None] + tl.zeros((GR, BN), tl.int32), tl.full((GR, BN), 1, tl.int32),
                            mask=hit, sem="relaxed")
        ok = hit & (pos < CAP)
        tl.store(C + rr.to(tl.int64)[:, None] * CAP + pos, rn[None, :] + tl.zeros((GR, BN), tl.int32), mask=ok)


@triton.jit
def _nextup64(x):
    bits = x.to(tl.int64, bitcast=True)
    step = tl.where(x > 0, bits + 1, bits - 1)
    step = tl.where(x == 0, tl.full((), 1, tl.int64), step)
    return step.to(tl.float64, bitcast=True)


@triton.jit
def _nextdown64(x):
    bits = x.to(tl.int64, bitcast=True)
    step = tl.where(x > 0, bits - 1, bits + 1)
    step = tl.where(x == 0, tl.full((), -9223372036854775807, tl.int64), step)
    return step.to(tl.float64, bitcast=True)


@triton.jit
def _rn32(Q, X, C, CNT, QN, XN, V, FL, N, G64, D: tl.constexpr, CAP: tl.constexpr, CD: tl.constexpr,
          CS: tl.constexpr):
    r = tl.program_id(0)
    n = tl.minimum(tl.load(CNT + r), CAP)
    d = tl.arange(0, CD)
    q = tl.load(Q + r.to(tl.int64) * D + d, mask=d < D, other=0.0).to(tl.float64)
    qn = tl.load(QN + r)
    nbad = 0
    for a in range(0, n, CS):
        slot = a + tl.arange(0, CS)
        used = slot < n
        c = tl.load(C + r.to(tl.int64) * CAP + slot, mask=used, other=0)
        valid = used & (c >= 0) & (c < N)
        x = tl.load(X + c.to(tl.int64)[:, None] * D + d[None, :], mask=valid[:, None] & (d[None, :] < D),
                    other=0.0).to(tl.float64)
        s = tl.sum(x * q[None, :], axis=1)                 # exact products, fp64 sum (any order: bound below)
        e = G64 * qn * tl.load(XN + c, mask=valid, other=0.0)
        lo = _nextdown64(s - e).to(tl.float32)
        hi = _nextup64(s + e).to(tl.float32)
        und = used & ((lo != hi) | ~valid)
        nbad += tl.sum(und.to(tl.int32), axis=0)
        tl.store(V + r.to(tl.int64) * CAP + slot, lo + 0.0, mask=used)
    if nbad > 0:
        tl.atomic_or(FL + r, 128)


@triton.jit
def _sel(C, V, CNT, FL, DOUT, IOUT, CAP: tl.constexpr, CP: tl.constexpr, K: tl.constexpr):
    r = tl.program_id(0)
    slot = tl.arange(0, CP)
    n = tl.load(CNT + r)
    used = (slot < CAP) & (slot < n)
    c = tl.load(C + r.to(tl.int64) * CAP + slot, mask=used, other=2147483647)
    v = tl.load(V + r.to(tl.int64) * CAP + slot, mask=used, other=float("-inf"))
    fl = tl.load(FL + r)
    if n > CAP:
        fl = fl | 1
    if n < K:
        fl = fl | 2
    for j in tl.static_range(K):
        best = tl.max(v, axis=0)
        win = tl.min(tl.where(used & (v == best), c, 2147483647), axis=0)
        if win == 2147483647:
            fl = fl | 2
        tl.store(DOUT + r * K + j, best)
        tl.store(IOUT + r * K + j, win.to(tl.int64))
        gone = c == win
        used = used & ~gone
        v = tl.where(gone, float("-inf"), v)
    tl.store(FL + r, fl)


@triton.jit
def _selflags(CNT, FL, M, CAP, K: tl.constexpr, B: tl.constexpr):
    """_sel's row flags without its K rounds: 1 slots overflow, 2 fewer than K candidates"""
    r = tl.program_id(0) * B + tl.arange(0, B)
    m = r < M
    n = tl.load(CNT + r, mask=m, other=0)
    f = tl.load(FL + r, mask=m, other=0)
    f = f | tl.where(n > CAP, 1, 0) | tl.where(n < K, 2, 0)
    tl.store(FL + r, f, mask=m)


SEL_TOPK_MIN_K = 65        # k >= this -> _sel_topk (Deep10M 512: K=100 5.78 vs 5.87 ms; K=10 3.61 vs 3.47)


def _sel_topk(C, V, CNT, FL, DOUT, IOUT, cap, k):
    """the order of _sel as one sort key per candidate: key = (-1 - o(V)) * 2^32 + c, o = the signed-integer image
    of V's bits that preserves float order (V is never -0: _rn32 writes lo + 0.0; c in [0, N) < 2^31), so ascending
    keys are (V desc, c asc) exactly; unused slots hold INT64_MAX. The candidates of a row are distinct columns (each
    (row group, block) work item is listed once), so the first k keys are _sel's k rounds. Rows with fewer than k
    candidates or an overflow are flagged exactly as _sel flags them (their output is never used)."""
    M = C.shape[0]
    u = V.view(torch.int32).to(torch.int64)
    o = torch.where(u < 0, u ^ 0x7FFFFFFF, u)
    key = (-1 - o) * (1 << 32) + C.to(torch.int64)
    used = torch.arange(cap, device=C.device)[None, :] < CNT.clamp(max=cap)[:, None].to(torch.int64)
    key = torch.where(used, key, torch.full_like(key, torch.iinfo(torch.int64).max))
    idx = torch.topk(key, k, dim=1, largest=False, sorted=True).indices
    DOUT.copy_(V.gather(1, idx))
    IOUT.copy_(C.gather(1, idx).to(torch.int64))
    _selflags[(triton.cdiv(M, 1024),)](CNT, FL, M, cap, K=k, B=1024, num_warps=4)


# ── r9: canonical pass A kernels (canonical mode only; FAISS-order mode never calls them) ─────────────────────────────
# Same per-score arithmetic as _fused._fa_blockmax_xs (fp16 operands from the same TMA descriptors' layout, BK = _bk(DP),
# one tl.dot per k step into an fp32 accumulator, zero-initialised), so every score is the engine's; what changes is
# which tile stays on chip (_fa_qs: the query tile) and the width SB of the maxima written (sub-blocks of the TBN-wide
# tile; max is exact, so a sub-block maximum is the maximum of the same fp32 scores). Bit equality of the maxima with the
# engine kernel
@triton.jit
def _fa_qs(qd, xd, OUT, M, N, NBS, NPM, NUM_SMS: tl.constexpr, TBN: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
           KT: tl.constexpr, SB: tl.constexpr):
    pid = tl.program_id(0)
    pm = pid % NPM
    lane = pid // NPM
    lanes = NUM_SMS // NPM
    NT = tl.cdiv(N, TBN)
    rm = pm * BM + tl.arange(0, BM)
    a0 = tl._experimental_descriptor_load(qd, [pm * BM, 0], [BM, BK], tl.float16)
    if KT > 1:
        a1 = tl._experimental_descriptor_load(qd, [pm * BM, BK], [BM, BK], tl.float16)
    if KT > 2:
        a2 = tl._experimental_descriptor_load(qd, [pm * BM, 2 * BK], [BM, BK], tl.float16)
    if KT > 3:
        a3 = tl._experimental_descriptor_load(qd, [pm * BM, 3 * BK], [BM, BK], tl.float16)
    for pn in range(lane, NT, lanes):
        acc = tl.zeros((BM, TBN), dtype=tl.float32)
        b = tl._experimental_descriptor_load(xd, [pn * TBN, 0], [TBN, BK], tl.float16)
        acc = tl.dot(a0, b.T, acc)
        if KT > 1:
            b = tl._experimental_descriptor_load(xd, [pn * TBN, BK], [TBN, BK], tl.float16)
            acc = tl.dot(a1, b.T, acc)
        if KT > 2:
            b = tl._experimental_descriptor_load(xd, [pn * TBN, 2 * BK], [TBN, BK], tl.float16)
            acc = tl.dot(a2, b.T, acc)
        if KT > 3:
            b = tl._experimental_descriptor_load(xd, [pn * TBN, 3 * BK], [TBN, BK], tl.float16)
            acc = tl.dot(a3, b.T, acc)
        rn = pn * TBN + tl.arange(0, TBN)
        v = tl.where(rn[None, :] < N, acc, float("-inf"))
        if SB == TBN:
            tl.store(OUT + rm.to(tl.int64) * NBS + pn, tl.max(v, axis=1), mask=rm < M)
        else:
            mx = tl.max(tl.reshape(v, (BM, TBN // SB, SB)), axis=2)
            sb = pn * (TBN // SB) + tl.arange(0, TBN // SB)
            tl.store(OUT + rm.to(tl.int64)[:, None] * NBS + sb[None, :], mx, mask=(rm[:, None] < M) & (sb[None, :] < NBS))


RANGE_IN_GRAPH = True      # the canonical graph tests the input range per row itself (CanonicalIP skips the host test)
QS_ON = True               # query-stationary pass A for canonical batches of <= QS_MAX_M rows
QS_MAX_M = 1024           # query-stationary pass A up to this many rows (larger canonical batches are split into
SPLIT_MAX_K = 16          # split only for k <= this (10^4 x 100 split 72.9 ms, non-graph 54)
SPLIT_ROWS = 1024         #     sub-batches of <= SPLIT_ROWS rows: Deep10M: 1024 rows in
                          #     4.03 ms against 5.13 for the engine's pass A; 3334 rows: 16.3 against 15.0)
QS_CFG = {"TBN": 128, "BM": 128, "num_warps": 4, "num_stages": 3, "mult": 16}   # Deep10M
                                                                                # 512: 2.14 ms against 2.73 (engine)
QS_CFG_BIG = dict(QS_CFG, num_stages=3, mult=16)    # N >= QS_BIG_N (Deep50M 512: 11.9 ms
QS_BIG_N = 25_000_000                              # against 13.8 for the engine's pass A)
QS_CFG_1K = dict(QS_CFG, mult=8)        # 1024 rows, unmasked full tiles: x8 3.51 ms                   # 512 < rows <= 1024
SUB_MIN_K = 1 << 30        # sub-block maxima (SB < TBN) measured and not used: the reshape epilogue cost more than
SUB_SB = 32                #     pass B saved (Deep10M 512 K=100 6.82 ms against 5.76 for r8)
CANON_WIDTHS = (128,)      # pass-B block width of the canonical graph (added to the add-on's graph probe)


def r9_pass_a(g, fk, M, k):
    """the r9 pass A of a canonical graph, or None (then r8's). g: the GraphCanonIP under construction."""
    if g.plain or not QS_ON or M > QS_MAX_M:
        return None
    BK = fk._bk(g.DP)
    KT = triton.cdiv(g.DP, BK)
    if KT > 4 or g.N < QS_CFG["TBN"] * k:
        return None
    c = dict(QS_CFG_1K if M > 512 else QS_CFG_BIG if g.N >= QS_BIG_N else QS_CFG)
    SB = SUB_SB if k >= SUB_MIN_K else c["TBN"]
    NPM = triton.cdiv(M, c["BM"])
    progs = (g.nsm * c["mult"] // NPM) * NPM
    if progs == 0:
        return None
    return dict(c, kind="qs", SB=SB, BK=BK, KT=KT, NPM=NPM, progs=progs)


@triton.jit
def _qs_tile(a0, a1, a2, a3, xd, pn, TBN: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, KT: tl.constexpr):
    acc = tl.zeros((BM, TBN), dtype=tl.float32)
    b = tl._experimental_descriptor_load(xd, [pn * TBN, 0], [TBN, BK], tl.float16)
    acc = tl.dot(a0, b.T, acc)
    if KT > 1:
        b = tl._experimental_descriptor_load(xd, [pn * TBN, BK], [TBN, BK], tl.float16)
        acc = tl.dot(a1, b.T, acc)
    if KT > 2:
        b = tl._experimental_descriptor_load(xd, [pn * TBN, 2 * BK], [TBN, BK], tl.float16)
        acc = tl.dot(a2, b.T, acc)
    if KT > 3:
        b = tl._experimental_descriptor_load(xd, [pn * TBN, 3 * BK], [TBN, BK], tl.float16)
        acc = tl.dot(a3, b.T, acc)
    return acc


@triton.jit
def _fa_qsg(qd, xd, OUT, GMO, M, N, NB, NG, NPM, NUM_SMS: tl.constexpr, TBN: tl.constexpr, BM: tl.constexpr,
            BK: tl.constexpr, KT: tl.constexpr, G: tl.constexpr, STORE_G: tl.constexpr, STORE_B: tl.constexpr = True):
    """_fa_qs (SB = TBN) with each program on a contiguous run of whole groups of G blocks, writing the block maxima and
    the group maxima (the running maximum of the same fp32 values; max is exact), so no separate group-max pass. Tiles
    that lie wholly inside the N columns take the maximum without the column mask (the mask only matters for the last,
    partial tile; Deep10M 512 rows 1.76 against 2.18 ms)."""
    pid = tl.program_id(0)
    pm = pid % NPM
    lane = pid // NPM
    lanes = NUM_SMS // NPM
    g0 = (lane * NG) // lanes
    g1 = ((lane + 1) * NG) // lanes
    p0 = g0 * G
    p1 = tl.minimum(g1 * G, NB)
    pf = tl.maximum(tl.minimum(p1, N // TBN), p0)     # [p0, pf): full tiles; [pf, p1): the partial tile, if any
    rm = pm * BM + tl.arange(0, BM)
    a0 = tl._experimental_descriptor_load(qd, [pm * BM, 0], [BM, BK], tl.float16)
    a1 = a0
    a2 = a0
    a3 = a0
    if KT > 1:
        a1 = tl._experimental_descriptor_load(qd, [pm * BM, BK], [BM, BK], tl.float16)
    if KT > 2:
        a2 = tl._experimental_descriptor_load(qd, [pm * BM, 2 * BK], [BM, BK], tl.float16)
    if KT > 3:
        a3 = tl._experimental_descriptor_load(qd, [pm * BM, 3 * BK], [BM, BK], tl.float16)
    gm = tl.full((BM,), float("-inf"), tl.float32)
    for pn in range(p0, pf):
        acc = _qs_tile(a0, a1, a2, a3, xd, pn, TBN, BM, BK, KT)
        mx = tl.max(acc, axis=1)
        if STORE_B:
            tl.store(OUT + rm.to(tl.int64) * NB + pn, mx, mask=rm < M)
        if STORE_G:
            gm = tl.maximum(gm, mx)
            if (pn % G == G - 1) | (pn == p1 - 1):
                tl.store(GMO + rm.to(tl.int64) * NG + pn // G, gm, mask=rm < M)
                gm = tl.full((BM,), float("-inf"), tl.float32)
    for pn in range(pf, p1):
        acc = _qs_tile(a0, a1, a2, a3, xd, pn, TBN, BM, BK, KT)
        rn = pn * TBN + tl.arange(0, TBN)
        mx = tl.max(tl.where(rn[None, :] < N, acc, float("-inf")), axis=1)
        if STORE_B:
            tl.store(OUT + rm.to(tl.int64) * NB + pn, mx, mask=rm < M)
        if STORE_G:
            gm = tl.maximum(gm, mx)
            if (pn % G == G - 1) | (pn == p1 - 1):
                tl.store(GMO + rm.to(tl.int64) * NG + pn // G, gm, mask=rm < M)
                gm = tl.full((BM,), float("-inf"), tl.float32)


@triton.jit
def _work2(MX, GM, THR, WQ, WB, WN, FL, M, NB, NG, WCAP, QG: tl.constexpr, G: tl.constexpr):
    """graphcanon._work in two levels: a (row group, group) item reads the G block maxima only when some row's group
    maximum is >= its cut (a block maximum is <= its group maximum, so no listed block is skipped); the same items,
    the same appends (one reservation per program, as _work). Flag 16: a non-finite group or block maximum read."""
    j = tl.program_id(0)                               # witness group (grid axis 0: NG may exceed 65535)
    g = tl.program_id(1)                               # row group
    r = g * QG + tl.arange(0, QG)
    mr = r < M
    t = tl.load(THR + r, mask=mr, other=float("inf"))
    gv = tl.load(GM + r.to(tl.int64) * NG + j, mask=mr, other=float("-inf"))
    gbad = ((gv != gv) | (gv == float("inf"))) & mr
    tl.atomic_or(FL + r, 16, mask=gbad)
    if tl.sum(((gv >= t) & mr).to(tl.int32), axis=0) > 0:
        b = j * G + tl.arange(0, G)
        mask = mr[:, None] & (b[None, :] < NB)
        v = tl.load(MX + r.to(tl.int64)[:, None] * NB + b[None, :], mask=mask, other=float("-inf"))
        bad = ((v != v) | (v == float("inf"))) & mask
        badrow = tl.sum(bad.to(tl.int32), axis=1) > 0
        tl.atomic_or(FL + r, 16, mask=badrow & mr)
        hit = (v >= t[:, None]) & mask
        active = tl.sum(hit.to(tl.int32), axis=0) > 0
        count = tl.sum(active.to(tl.int32), axis=0)
        if count > 0:
            base = tl.atomic_add(WN, count, sem="relaxed")
            pos = base + tl.cumsum(active.to(tl.int32), axis=0) - 1
            valid = active & (pos < WCAP)
            tl.store(WQ + pos, g + tl.zeros((G,), tl.int32), mask=valid)
            tl.store(WB + pos, b, mask=valid)


FUSE_G = True              # _fa_qsg + _work2 in place of _fa_qs, _gmax and _work on the query-stationary path
GRAPH_BIGK_MIN_N = 25_000_000   # k > 128 through the canonical graph only for N >= this and batches of <= 512
GRAPH_BIGK_MAX_M = 512          # rows (Deep50M 512 K=1000 24.8 ms against 33.7 for the non-graph
                                # path; Deep10M 16.8 against 10.1; pass B grows with the rows, so no split for k > 128)


def canon_graph_ok(N, M, k):
    """may a canonical batch of M rows, k results on an N-row shard take the captured graph?"""
    return k <= K_MAX or (k <= K_MAX_CANON and N >= GRAPH_BIGK_MIN_N and M <= GRAPH_BIGK_MAX_M)


@triton.jit
def _kth_rows(GM, T, NG, K: tl.constexpr, CP: tl.constexpr):
    """T[r] = the K-th largest of GM[r, :NG] counting repeats (= torch.topk(GM, K).values[:, -1]): K rounds, each takes
    the maximum and removes one entry equal to it (the first)"""
    r = tl.program_id(0)
    i = tl.arange(0, CP)
    v = tl.load(GM + r.to(tl.int64) * NG + i, mask=i < NG, other=float("-inf"))
    m = tl.max(v, axis=0)
    for _ in tl.static_range(K - 1):
        first = tl.min(tl.where(v == m, i, CP), axis=0)
        v = tl.where(i == first, float("-inf"), v)
        m = tl.max(v, axis=0)
    tl.store(T + r, m)


KTH_MAX_K = 32             # 2 <= k <= this -> _kth_rows instead of torch.topk for the witness (finite maxima)
KTH_MAX_NG = 1 << 15


QS_NONGRAPH = True         # the non-graph canonical IP pass A (CanonicalIP._batch -> _fused.block_max_tma) as
                           # query-stationary launches of <= SPLIT_ROWS rows, BN-wide block maxima as the maxima of
                           # BN / 128 consecutive 128-column tiles (_fa_qsg's group maxima: the same fp32 scores)


def qs_pass_a(q, X, N, BN, out, nsm):
    """the canonical non-graph pass A (block maxima of BN columns, fp32) by _fa_qsg; None if it does not apply"""
    from triton.tools.experimental_descriptor import create_2d_tma_descriptor
    from . import _fused as fk
    M, D = q.shape
    TBN = QS_CFG["TBN"]
    if not QS_NONGRAPH or q.dtype != torch.float16 or BN % TBN or N >= QS_BIG_N or M < 1:
        return None
    BK = fk._bk(D); KT = triton.cdiv(D, BK)
    if KT > 4:
        return None
    G = BN // TBN
    NB = triton.cdiv(N, TBN); NG = triton.cdiv(N, BN)
    parts = -(-M // SPLIT_ROWS); h = -(-M // parts)
    xd = create_2d_tma_descriptor(X.data_ptr(), X.shape[0], D, TBN, BK, 2)
    for a in range(0, M, h):
        m = min(h, M - a)
        c = QS_CFG_1K if m > 512 else QS_CFG
        NPM = triton.cdiv(m, c["BM"]); progs = (nsm * c["mult"] // NPM) * NPM
        if progs == 0:
            return None
        qc = q[a:a + m]
        qd = create_2d_tma_descriptor(qc.data_ptr(), m, D, c["BM"], BK, 2)
        _fa_qsg[(progs,)](qd, xd, out, out[a:a + m], m, N, NB, NG, NPM, NUM_SMS=progs, TBN=TBN, BM=c["BM"], BK=BK,
                          KT=KT, G=G, STORE_G=True, STORE_B=False, num_warps=c["num_warps"], num_stages=c["num_stages"])
    return out


class GraphUnavailable(RuntimeError):
    pass


class GraphCanonIP:
    """one captured canonical batch of M query rows, k results, on shard sh of the module tf"""

    MODE = "canonical"

    def __init__(self, tf, sh, M, k, xn):
        if not (1 <= k <= (K_MAX_CANON if self.MODE == "canonical" else K_MAX) and 1 <= M <= ROWS_MAX):
            raise GraphUnavailable("shape outside the graph envelope")
        fk = tf._fk
        self.plain = getattr(sh, "fa_plain", None) is True        # the probed plain pass A
        if sh._topk_kernel() != "fused" or sh.Xlp is None or sh.Xlp.dtype != torch.float16 \
                or (fk.FA_IMPL != "tma" and not self.plain) or fk.NSUB != 1:
            raise GraphUnavailable("needs the fused TMA pass A (or the probed plain pass A) on the fp16 copy")
        if tf.PRECISION != "fp16" or tf.MARGIN is not None or tf.MARGIN_MULT < 1.0 or tf.BOUND != "aposteriori":
            raise GraphUnavailable("needs the default certified filter")
        self.tf, self.sh, self.M, self.k = tf, sh, M, k
        dev = sh.dev
        self.N, self.d, self.DP = sh.N, sh.d, sh.DP
        self.BN = tf.effective_block(sh.N, k, tf.FUSED_BN)
        self.nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        self.r9 = r9_pass_a(self, fk, M, k) if self.MODE == "canonical" else None   # r9
        if self.r9 is not None:
            self.BN = self.r9["SB"]                        # the block width of the maxima, the work list and pass B
        elif self.BN not in fk.FA_TMA_BY_BN:
            raise GraphUnavailable("block width without a TMA configuration")
        gp = getattr(sh, "graph_probe", None) or {}
        if not gp.get("PASS") or self.BN not in gp.get("block_widths", []):
            raise GraphUnavailable("pass-B graph kernel not probed (Assumption 1) at this block width")
        self.NB = triton.cdiv(self.N, self.BN)
        if self.MODE == "canonical":                         # tighter witness (canonical only)
            self.G = g_tight(fk, self.NB, k)
            if triton.cdiv(self.NB, self.G) < k:
                raise GraphUnavailable("fewer witness groups than k")
        else:
            self.G = fk._group_for(self.NB, k)
            if self.G < 2:
                raise GraphUnavailable("too few blocks for group witnesses")
        self.NG = triton.cdiv(self.NB, self.G)
        self.cap = cap_for(k)
        self.WCAP = triton.cdiv(M, GR) * self.NB
        if self.WCAP >= (1 << 31):
            raise GraphUnavailable("work list too long")
        self.nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        self.xn = xn
        self.g64 = _bounds.gamma(self.d, 2.0 ** -53) * (1 + 2.0 ** -50)
        self.Q32 = torch.zeros((M, self.d), dtype=torch.float32, device=dev)
        self.Q16 = torch.zeros((M, self.DP), dtype=torch.float16, device=dev)
        self.MX = torch.empty((M, self.NB), dtype=torch.float32, device=dev)
        self.GM = torch.empty((M, self.NG), dtype=torch.float32, device=dev) if self.G > 1 else self.MX   # G = 1
        self.WQ = torch.empty(self.WCAP, dtype=torch.int32, device=dev)
        self.WB = torch.empty(self.WCAP, dtype=torch.int32, device=dev)
        self.WN = torch.zeros(1, dtype=torch.int32, device=dev)
        self.C = torch.empty((M, self.cap), dtype=torch.int32, device=dev)
        self.CNT = torch.zeros(M, dtype=torch.int32, device=dev)
        self.FL = torch.zeros(M, dtype=torch.int32, device=dev)
        self.V = torch.empty((M, self.cap), dtype=torch.float32, device=dev)
        self.D = torch.empty((M, k), dtype=torch.float32, device=dev)
        self.I = torch.empty((M, k), dtype=torch.int64, device=dev)
        self.hD = torch.empty((M, k), dtype=torch.float32, pin_memory=True)
        self.hI = torch.empty((M, k), dtype=torch.int64, pin_memory=True)
        self.hF = torch.empty(M, dtype=torch.int32, pin_memory=True)
        if self.r9 is not None:                            # r9
            from triton.tools.experimental_descriptor import create_2d_tma_descriptor
            c = self.r9
            self.cfg_record = {kk: v for kk, v in c.items()}
            self.qd = create_2d_tma_descriptor(self.Q16.data_ptr(), M, self.DP, c["BM"], c["BK"], 2)
            self.xd = create_2d_tma_descriptor(sh.Xlp.data_ptr(), sh.Xlp.shape[0], self.DP, c["TBN"], c["BK"], 2)
        elif self.plain:
            self.pcfg = fk.plain_cfg(self.DP, self.BN)
            self.cfg_record = dict(self.pcfg, pass_a="plain")
        else:
            from triton.tools.experimental_descriptor import create_2d_tma_descriptor
            cfg = dict(fk.FA_TMA_CONFIGS[fk.tma_cfg_index(self.DP, self.BN)])
            self.cfg_record = dict(cfg)
            self.BM, self.BK = cfg.pop("BM"), cfg.pop("BK")
            self.tcfg = cfg
            self.xs = fk.xs_ok(self.DP, self.BN)       # X-stationary pass A (same per-score arithmetic)
            if self.xs:
                self.cfg_record = dict(fk.XS_CFG[self.BN], pass_a="xs", BK=fk._bk(self.DP))
                self.BM, self.BK = fk.XS_CFG[self.BN]["BM"], fk._bk(self.DP)
            self.qd = create_2d_tma_descriptor(self.Q16.data_ptr(), M, self.DP, self.BM, self.BK, 2)
            self.xd = create_2d_tma_descriptor(sh.Xlp.data_ptr(), sh.Xlp.shape[0], self.DP, self.BN, self.BK, 2)
        self.graph = None
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for _ in range(2):
                self._pipeline()
        torch.cuda.current_stream(dev).wait_stream(s)
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.Stream(device=dev)):
            self._pipeline()
        torch.cuda.synchronize(dev)
        self.graph = g

    def _pipeline(self):
        tf, fk, sh = self.tf, self.tf._fk, self.sh
        M, k = self.M, self.k
        self.CNT.zero_(); self.FL.zero_(); self.WN.zero_()
        if self.MODE == "reference":
            self.C.zero_()                                 # unused slots hold column 0 (re-scored, never selected)
        self.Q16[:, :self.d].copy_(fp16_normal(self.Q32.to(torch.float16)))   # G3 (static ops; dq is measured below)
        qn = norm64_up(self.Q32)
        dq = norm64_up(self.Q16[:, :self.d].double() - self.Q32.double())
        bound = _bounds.combine(dq, qn, sh.dxmax, sh.xmax, self.d, "fp16", "fp32", cut="directed")
        m2 = 2 * tf.MARGIN_MULT * bound
        if self.MODE == "canonical" and RANGE_IN_GRAPH:    # CanonicalIP._in_range per row (flag 4 -> the caller's
            bad = (qn * sh.xmax > 3.0e4) | (self.Q32.abs().amax(1) > 6.0e4) | ~torch.isfinite(qn)   # non-graph path)
            self.FL.copy_(torch.where(bad, 4, 0).to(torch.int32))
        fused_g = self.r9 is not None and FUSE_G and self.r9["SB"] == self.r9["TBN"]
        if fused_g:                                        # block and group maxima in one pass
            c = self.r9
            _fa_qsg[(c["progs"],)](self.qd, self.xd, self.MX, self.GM, M, self.N, self.NB, self.NG, c["NPM"],
                                   NUM_SMS=c["progs"], TBN=c["TBN"], BM=c["BM"], BK=c["BK"], KT=c["KT"], G=self.G,
                                   STORE_G=self.G > 1, num_warps=c["num_warps"], num_stages=c["num_stages"])
        elif self.r9 is not None:                          # r9
            c = self.r9
            _fa_qs[(c["progs"],)](self.qd, self.xd, self.MX, M, self.N, self.NB, c["NPM"], NUM_SMS=c["progs"],
                                  TBN=c["TBN"], BM=c["BM"], BK=c["BK"], KT=c["KT"], SB=c["SB"],
                                  num_warps=c["num_warps"], num_stages=c["num_stages"])
        elif self.plain:
            fk.block_max_plain(self.Q16, sh.Xlp, self.N, self.BN, cfg=self.pcfg, out=self.MX)
        elif self.xs:
            fk.xs_launch(self.qd, self.xd, self.MX, M, self.N, self.NB, self.BN, self.DP, self.nsm)
        else:
            grid = (min(self.nsm, triton.cdiv(M, self.BM) * self.NB),)
            fk._fa_blockmax_tma[grid](self.qd, self.xd, self.MX, M, self.N, self.NB, 1.0, NUM_SMS=self.nsm, D=self.DP,
                                      BN=self.BN, BM=self.BM, BK=self.BK, DT=tl.float16, SCALE1=True, NS=1, EPI=1,
                                      OUT2=self.MX, DUAL=False, **self.tcfg)
        if self.G > 1 and not fused_g:                     # G = 1 -> the block maxima are the group maxima
            BC = max(fk.GMX_BC, self.G)
            fk._gmax[(triton.cdiv(M, fk.GMX_BR), triton.cdiv(self.NB, BC))](self.MX, self.GM, M, self.NB, self.NG,
                                                                          BR=fk.GMX_BR, BC=BC, G=self.G, num_warps=4)
        if self.MODE == "canonical" and 2 <= k <= KTH_MAX_K and self.NG <= KTH_MAX_NG:   # r9
            if not hasattr(self, "T9"):
                self.T9 = torch.empty(M, dtype=torch.float32, device=self.MX.device)
            _kth_rows[(M,)](self.GM, self.T9, self.NG, K=k, CP=triton.next_power_of_2(self.NG), num_warps=4)
            t = self.T9
        else:
            t = self.GM.amax(1) if k == 1 else torch.topk(self.GM, k, dim=1).values[:, -1]
        thr = cut_down(t, m2).contiguous()
        if fused_g and self.G > 1:                         # two-level work list
            _work2[(self.NG, triton.cdiv(M, GR))](self.MX, self.GM, thr, self.WQ, self.WB, self.WN, self.FL, M, self.NB,
                                                  self.NG, self.WCAP, QG=GR, G=self.G, num_warps=4)
        else:
            _work[(triton.cdiv(M, GR), triton.cdiv(self.NB, 128))](self.MX, thr, self.WQ, self.WB, self.WN, self.FL, M,
                                                                  self.NB, self.WCAP, QG=GR, BC=128, num_warps=4)
        npg = self.nsm * PROGRAMS_PER_SM
        _fbg[(npg,)](self.Q16, sh.Xlp, thr, self.WQ, self.WB, self.WN, self.C, self.CNT, M, self.N, self.cap,
                     self.WCAP, sh.Xlp.stride(0), NPROG=npg, D=self.DP, BK=fk._bk(self.DP), BN=self.BN, GR=GR,
                     num_warps=FB_WARPS, num_stages=FB_STAGES)
        if self.MODE == "reference":
            self._post_ref()
            return
        _rn32[(M,)](self.Q32, sh.X32, self.C, self.CNT, qn, self.xn, self.V, self.FL, self.N, self.g64, D=self.d,
                    CAP=self.cap, CD=triton.next_power_of_2(self.d), CS=64, num_warps=4)
        if k >= SEL_TOPK_MIN_K:                                    # r8
            _sel_topk(self.C, self.V, self.CNT, self.FL, self.D, self.I, self.cap, k)
            return
        _sel[(M,)](self.C, self.V, self.CNT, self.FL, self.D, self.I, CAP=self.cap,
                   CP=triton.next_power_of_2(self.cap), K=k, num_warps=4)

    def launch(self, q):
        """copy q in, replay, queue the copies out, record an event; collect() returns the result"""
        if not hasattr(self, "hQ"):
            self.hQ = torch.empty((self.M, self.d), dtype=torch.float32, pin_memory=True)
            self.ev = torch.cuda.Event()
        self.hQ.numpy()[...] = q
        self.Q32.copy_(self.hQ, non_blocking=True)
        self.graph.replay()
        self.hD.copy_(self.D, non_blocking=True); self.hI.copy_(self.I, non_blocking=True)
        self.hF.copy_(self.FL, non_blocking=True)
        self.ev.record()

    def collect(self):
        self.ev.synchronize()
        return self.hD.numpy().copy(), self.hI.numpy().copy(), np.nonzero(self.hF.numpy())[0]

    def run(self, q):
        """q: (M x d) float32 numpy rows (finite, inside the fp16 filter's range: the caller checks). Returns
        (D, I, flagged row indices) as numpy; flagged rows must be recomputed by the caller."""
        if self.MODE == "canonical":                       # pinned staging, asynchronous copy
            if not hasattr(self, "hQ"):
                self.hQ = torch.empty((self.M, self.d), dtype=torch.float32, pin_memory=True)
            self.hQ.numpy()[...] = q
            self.Q32.copy_(self.hQ, non_blocking=True)
        else:
            self.Q32.copy_(torch.from_numpy(q))
        self.graph.replay()
        self.hD.copy_(self.D, non_blocking=True); self.hI.copy_(self.I, non_blocking=True)
        self.hF.copy_(self.FL, non_blocking=True)
        torch.cuda.current_stream(self.sh.dev).synchronize()
        return self.hD.numpy().copy(), self.hI.numpy().copy(), np.nonzero(self.hF.numpy())[0]

    def counts(self):
        return {"work_items": int(self.WN.item()), "cand_max": int(self.CNT.max().item()),
                "cand_total": int(self.CNT.sum().item())}


@triton.jit
def _selref(C, S, CNT, FL, DOUT, IOUT, TAIL, CAP: tl.constexpr, CP: tl.constexpr, K: tl.constexpr):
    """reference-byte pass 1 selection on FAISS-bit scores S: first K by (score desc, column asc) and the tie test of
    core.assemble (two equal scores among the first K + 1 positions -> flag 256); candidates in an unverified ragged
    tile (column >= TAIL) -> flag 512; overflow 1, too few 2"""
    r = tl.program_id(0)
    slot = tl.arange(0, CP)
    n = tl.load(CNT + r)
    used = (slot < CAP) & (slot < n)
    c = tl.load(C + r.to(tl.int64) * CAP + slot, mask=used, other=2147483647)
    v = tl.load(S + r.to(tl.int64) * CAP + slot, mask=used, other=float("-inf"))
    fl = tl.load(FL + r)
    if n > CAP:
        fl = fl | 1
    if n < K:
        fl = fl | 2
    if tl.sum((used & (c >= TAIL)).to(tl.int32), axis=0) > 0:
        fl = fl | 512
    prev = tl.full((), 0.0, tl.float32)
    for j in tl.static_range(K + 1):
        live = tl.sum(used.to(tl.int32), axis=0) > 0
        best = tl.max(tl.where(used, v, float("-inf")), axis=0)
        win = tl.min(tl.where(used & (v == best), c, 2147483647), axis=0)
        if j > 0:
            if live & (best == prev):
                fl = fl | 256
        if j < K:
            tl.store(DOUT + r * K + j, best)
            tl.store(IOUT + r * K + j, win.to(tl.int64))
        prev = best
        gone = used & (c == win)
        used = used & ~gone
    tl.store(FL + r, fl)


class GraphRefIP(GraphCanonIP):
    """TwinFlat's reference-byte pass 1 as one CUDA graph (TIE_ORDER = "faiss"): the candidates of GraphCanonIP
    (a superset of the non-graph pass 1's: same certificate, group-level tau), re-scored with FAISS's bits by the
    calibrated sequential FMA chain (_triton.rescore_fma: the shard must have fma_ok, the same re-score the non-graph
    pass 1 uses then), the shard's zero-sign rule, then _selref. A row whose answer is fixed by its scores (no equal
    scores among the first K + 1, no candidate in an unverified ragged tile, no overflow) is FAISS's row (Theorem 1:
    identical routing to the non-graph pass 1, whose candidate set is contained in this one and contains every column
    whose exact score is >= the exact K-th); every other row goes to the caller's tie path (TDTR / FAISS)."""
    MODE = "reference"

    def __init__(self, tf, sh, M, k, xn=None):
        if not sh.fma_ok or tf.RESCORE not in ("auto", "fma"):
            raise GraphUnavailable("reference graph needs the calibrated FMA-chain re-score")
        self.Rflat = torch.arange(M, device=sh.dev, dtype=torch.int64).repeat_interleave(cap_for(k)).to(torch.int32)
        self.tail = sh.N if sh.col_tail_ok else sh.col_tail
        super().__init__(tf, sh, M, k, xn if xn is not None else torch.zeros(1, dtype=torch.float64, device=sh.dev))

    def _post_ref(self):
        tf, sh = self.tf, self.sh
        from . import _triton as _tk
        from .core import canon_zero
        S = _tk.rescore_fma(self.Q32, sh.X32, self.Rflat, self.C.view(-1))
        if sh.zero_canon:
            S = canon_zero(S)
        _selref[(self.M,)](self.C, S, self.CNT, self.FL, self.D, self.I, self.tail, CAP=self.cap,
                           CP=triton.next_power_of_2(self.cap), K=self.k, num_warps=4)


# ── probe hook: pass B (_fbg) through the add-on's Assumption-1 readout ────────────────────────────────────────────
def probe_fbg_call(q, X, thr, rows, blocks, BN, N, cap=4096):
    """emitted (row * N + col) keys of _fbg for the (row, block) hit pairs given (the probe's interface; threshold per
    row, +inf elsewhere). Work items are the distinct (row // GR, block) pairs, as in the graph."""
    dev = q.device
    M, D = q.shape
    items = torch.unique(torch.as_tensor(rows, device=dev, dtype=torch.long) // GR * (1 << 32)
                         + torch.as_tensor(blocks, device=dev, dtype=torch.long))
    WQ = (items >> 32).to(torch.int32).contiguous(); WB = (items & 0xFFFFFFFF).to(torch.int32).contiguous()
    WN = torch.tensor([len(items)], dtype=torch.int32, device=dev)
    C = torch.empty((M, cap), dtype=torch.int32, device=dev)
    CNT = torch.zeros(M, dtype=torch.int32, device=dev)
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    npg = nsm * PROGRAMS_PER_SM
    from . import _fused as fk
    _fbg[(npg,)](q, X, thr, WQ, WB, WN, C, CNT, M, N, cap, len(items), X.stride(0), NPROG=npg, D=D, BK=fk._bk(D),
                 BN=BN, GR=GR, num_warps=FB_WARPS, num_stages=FB_STAGES)
    n = CNT.clamp(max=cap)
    assert int(CNT.max()) <= cap
    r = torch.repeat_interleave(torch.arange(M, device=dev), n.long())
    off = torch.arange(int(n.sum()), device=dev) - torch.repeat_interleave(torch.cumsum(n, 0) - n, n.long())
    c = C[r, off].long()
    return r * N + c
