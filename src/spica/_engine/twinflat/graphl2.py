"""canonical squared L2 on the bounded-integer domain as one CUDA graph per (query height, k).

Same contract, domain and arithmetic as canonical.CanonicalL2._int8 (see canonical.py: exact INT8 tensor-core distances
of the centred copies, x - 128 and q - 128 in int8, ||q'||^2 + ||x'||^2 - 2 q'.x' in INT32 = the exact squared distance
<= 128 * 255^2 < 2^24, so RN32 is the identity); what changes is the execution. The non-graph path costs ~25 kernel
launches and 6 host synchronisations per call (extract's count, the work list's maximum, the sparse pass's count and
three validity tests); here every step has fixed shapes and bounded buffers, is captured once and replayed, and a call
costs one host-to-device copy, one replay and one device-to-host copy.

  1. centred int8 query copy and its exact INT32 squared norms (static ops on the static query buffer).
  2. stage 1: the engine's TMA (sm_90+) or plain block-minimum kernel (canonical._int8_blockmin[_tma], unchanged): exact
     INT32 distance minimum of every BN-wide column block, stored as fp32 (exact: < 2^24).
  3. threshold: K-th smallest of the minima of disjoint groups of G consecutive blocks (canonical._group_min, unchanged;
     the same G and BN rule as _int8). K distinct groups -> K distinct columns with exact distance <= t, so the exact
     K-th distance is <= t (the non-graph path's argument, unchanged).
  4. work list (_work_l2, comparisons only): every (GR-row group, block) in which some row's block minimum is <= its t;
     capacity = every (row group, block) pair, so the list cannot overflow. A column with distance <= t lies in a block
     whose minimum is <= t, so the listed blocks hold every such column.
  5. sparse exact recomputation (_sparse_l2): the INT32 distances of each listed block for the GR rows (the dot loop of
     canonical._int8_sparse: same operands, same BK, int32 accumulation is exact, so any order gives the same integers);
     every pair with distance <= its row's t gets a per-row slot from a per-hit atomic counter and stores the key
     distance * N + column (int64, exact: (d * 65025) * N + N < 2^63 is checked at capture).
  6. selection: torch.topk(keys, k, smallest, sorted) per row; keys are distinct (distinct columns), so the order is
     (distance asc, column asc) exactly; D = key // N (exact integer -> fp32 exact), I = key % N.
  Flags per row (any -> the row is answered by the non-graph canonical._int8 path): 1 slots overflow, 2 fewer than K
  candidates, 4 a distance outside [0, d * 65025]; 8 a query entry that is not an integer in [0, 255] (the domain test
  of canonical.uint8_valued, per row on the GPU instead of per batch on the host; such rows go to canonical.brute);
  16 a repeated key among the first k (a guard: each (row, column) is emitted at most once by construction).
  Rows are independent in every step (per-row thresholds, per-row slots), so a flagged row cannot change another row.
  The graph never returns a row it has not checked.
Guards against a stale capture as graphcanon: the graph reads the static query buffer, which every call overwrites
first; the index arrays are fixed for the life of the graph (the searcher is dropped on add / reset).
"""
import numpy as np
import torch
import triton
import triton.language as tl

GR = 16                    # rows per work item (as the non-graph sparse pass)
K_MAX = 128                # k <= 16 fixed row groups (r8); 17 <= k <= 128 the packed work list (PACKED_MIN_K)
ROWS_MAX = 16384
CELLS_MAX = 1 << 27        # rows x blocks of the captured stage-1 output (512 MB of fp32)
PROGRAMS_PER_SM = 4


def cap_for(k):
    return 1024 if k <= 16 else 2048 if k <= 64 else 4096


@triton.jit
def _int8_blockmin_xs(qd, xd, QN, XN, OUT, M, N, NB, NUM_SMS: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr,
                      BK: tl.constexpr):
    """stage 1 X-stationary: one BN-wide column tile (all of d: DP <= BK = 128, TMA zero-fills beyond DP) stays on
    chip while the query tiles stream past it; exact INT32 distances (any order of the integer sums gives the same
    integers), block minimum stored as fp32 (exact, < 2^24). Same output as canonical._int8_blockmin_tma."""
    start = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    for pid_n in range(start, NB, NUM_SMS):
        b = tl._experimental_descriptor_load(xd, [pid_n * BN, 0], [BN, BK], tl.int8)
        rn = pid_n * BN + tl.arange(0, BN)
        xn = tl.load(XN + rn, mask=rn < N, other=0)
        for pid_m in range(0, num_m):
            a = tl._experimental_descriptor_load(qd, [pid_m * BM, 0], [BM, BK], tl.int8)
            acc = tl.dot(a, b.T, tl.zeros((BM, BN), tl.int32), out_dtype=tl.int32)
            rm = pid_m * BM + tl.arange(0, BM)
            qn = tl.load(QN + rm, mask=rm < M, other=0)
            dist = qn[:, None] + xn[None, :] - 2 * acc
            dist = tl.where(rn[None, :] < N, dist, 2147483647)
            tl.store(OUT + rm.to(tl.int64) * NB + pid_n, tl.min(dist, axis=1).to(tl.float32), mask=rm < M)


XS_L2 = {"BM": 128, "num_warps": 8, "num_stages": 3, "ctas": 2}   # set from the microbenchmark (mb_int8xs.py)
XS_L2_ON = False           # measured slower than the engine TMA kernel (mb_int8xs): off


def blockmin_xs(qi, Xi, qn, xn, out, M, N, NB, BN, nsm, cfg=None):
    from triton.tools.experimental_descriptor import create_2d_tma_descriptor
    c = cfg or XS_L2
    qd = create_2d_tma_descriptor(qi.data_ptr(), M, qi.shape[1], c["BM"], 128, 1)
    xd = create_2d_tma_descriptor(Xi.data_ptr(), N, Xi.shape[1], BN, 128, 1)
    g = min(c["ctas"] * nsm, NB)
    _int8_blockmin_xs[(g,)](qd, xd, qn, xn, out, M, N, NB, NUM_SMS=g, BN=BN, BM=c["BM"], BK=128,
                            num_warps=c["num_warps"], num_stages=c["num_stages"])


@triton.jit
def _work_l2(MX, THR, WQ, WB, WN, M, NB, WCAP, QG: tl.constexpr, BC: tl.constexpr):
    g = tl.program_id(0)
    b = tl.program_id(1) * BC + tl.arange(0, BC)
    r = g * QG + tl.arange(0, QG)
    mask = (r[:, None] < M) & (b[None, :] < NB)
    v = tl.load(MX + r.to(tl.int64)[:, None] * NB + b[None, :], mask=mask, other=float("inf"))
    t = tl.load(THR + r, mask=r < M, other=float("-inf"))
    hit = (v <= t[:, None]) & mask
    active = tl.sum(hit.to(tl.int32), axis=0) > 0
    count = tl.sum(active.to(tl.int32), axis=0)
    if count > 0:
        base = tl.atomic_add(WN, count, sem="relaxed")
        pos = base + tl.cumsum(active.to(tl.int32), axis=0) - 1
        valid = active & (pos < WCAP)
        tl.store(WQ + pos, g + tl.zeros((BC,), tl.int32), mask=valid)
        tl.store(WB + pos, b, mask=valid)


@triton.jit
def _sparse_l2(Q, X, QN, XN, THR, WQ, WB, WN, KEY, CNT, FL, M, N, CAP, WCAP, DMAX, NPROG: tl.constexpr,
               DP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GR: tl.constexpr):
    total = tl.minimum(tl.load(WN), WCAP)
    for w in range(tl.program_id(0), total, NPROG):
        g = tl.load(WQ + w)
        j = tl.load(WB + w)
        rr = g * GR + tl.arange(0, GR)
        mr = rr < M
        rn = j * BN + tl.arange(0, BN)
        acc = tl.zeros((GR, BN), tl.int32)
        for k0 in range(0, DP, BK):
            rk = k0 + tl.arange(0, BK)
            a = tl.load(Q + rr.to(tl.int64)[:, None] * DP + rk[None, :], mask=mr[:, None] & (rk[None, :] < DP), other=0)
            b = tl.load(X + rn.to(tl.int64)[None, :] * DP + rk[:, None], mask=(rn[None, :] < N) & (rk[:, None] < DP),
                        other=0)
            acc = tl.dot(a, b, acc, out_dtype=tl.int32)
        qn = tl.load(QN + rr, mask=mr, other=0)
        xn = tl.load(XN + rn, mask=rn < N, other=0)
        dist = qn[:, None] + xn[None, :] - 2 * acc
        th = tl.load(THR + rr, mask=mr, other=float("-inf"))
        live = mr[:, None] & (rn[None, :] < N)
        hit = (dist.to(tl.float32) <= th[:, None]) & live
        badr = tl.sum((((dist < 0) | (dist > DMAX)) & hit).to(tl.int32), axis=1) > 0
        tl.atomic_or(FL + rr, 4, mask=badr & mr)
        pos = tl.atomic_add(CNT + rr[:, None] + tl.zeros((GR, BN), tl.int32), tl.full((GR, BN), 1, tl.int32),
                            mask=hit, sem="relaxed")
        ok = hit & (pos < CAP)
        key = dist.to(tl.int64) * N + rn[None, :].to(tl.int64)
        tl.store(KEY + rr.to(tl.int64)[:, None] * CAP + pos, key, mask=ok)


@triton.jit
def _workp_l2(MX, THR, PR, PRN, WB, WS, WC, WN, M, NB, RB: tl.constexpr, BCB: tl.constexpr, GR: tl.constexpr):
    """packed work list (the non-graph path's packing, in fixed-capacity buffers): for a tile of RB rows x BCB blocks,
    the rows whose block minimum is <= their t are compacted per block into PR, and each block gets ceil(hits / GR)
    items (block, start in PR, count <= GR). Capacities: PR holds every (row, block) pair, the item list every
    (row tile, block, GR-chunk), so neither can overflow. Comparisons and integer bookkeeping only."""
    r = tl.program_id(0) * RB + tl.arange(0, RB)
    b = tl.program_id(1) * BCB + tl.arange(0, BCB)
    mask = (r[:, None] < M) & (b[None, :] < NB)
    v = tl.load(MX + r.to(tl.int64)[:, None] * NB + b[None, :], mask=mask, other=float("inf"))
    t = tl.load(THR + r, mask=r < M, other=float("-inf"))
    hi = ((v <= t[:, None]) & mask).to(tl.int32)
    n = tl.sum(hi, axis=0)
    pos = tl.cumsum(hi, axis=0) - 1
    n64 = n.to(tl.int64)                               # one scalar reservation per program, per-block bases by
    t0 = tl.atomic_add(PRN, tl.sum(n64, axis=0), sem="relaxed")      # exclusive prefix sum (no same-address vector
    base = t0 + tl.cumsum(n64, axis=0) - n64                         # atomics: they did not return distinct bases)
    tl.store(PR + base[None, :] + pos, r[:, None] + tl.zeros((RB, BCB), tl.int32), mask=hi > 0)
    ni = (n + GR - 1) // GR
    i0 = tl.atomic_add(WN, tl.sum(ni, axis=0), sem="relaxed")
    ib = i0 + tl.cumsum(ni, axis=0) - ni
    j = tl.arange(0, RB // GR)
    im = j[:, None] < ni[None, :]
    dst = ib[None, :] + j[:, None]
    tl.store(WB + dst, b[None, :] + tl.zeros((RB // GR, BCB), tl.int32), mask=im)
    tl.store(WS + dst, base[None, :] + (j[:, None] * GR).to(tl.int64), mask=im)
    tl.store(WC + dst, tl.minimum(n[None, :] - j[:, None] * GR, GR), mask=im)


@triton.jit
def _sparsep_l2(Q, X, QN, XN, THR, PR, WB, WS, WC, WN, KEY, CNT, FL, M, N, CAP, DMAX, NPROG: tl.constexpr,
                DP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GR: tl.constexpr):
    """_sparse_l2 over packed items (rows from PR, as canonical._int8_sparse)"""
    total = tl.load(WN)
    for w in range(tl.program_id(0), total, NPROG):
        j = tl.load(WB + w)
        s0 = tl.load(WS + w)
        cnt = tl.load(WC + w)
        ir = tl.arange(0, GR)
        mr = ir < cnt
        rr = tl.load(PR + s0 + ir, mask=mr, other=0)
        rn = j * BN + tl.arange(0, BN)
        acc = tl.zeros((GR, BN), tl.int32)
        for k0 in range(0, DP, BK):
            rk = k0 + tl.arange(0, BK)
            a = tl.load(Q + rr.to(tl.int64)[:, None] * DP + rk[None, :], mask=mr[:, None] & (rk[None, :] < DP), other=0)
            b = tl.load(X + rn.to(tl.int64)[None, :] * DP + rk[:, None], mask=(rn[None, :] < N) & (rk[:, None] < DP),
                        other=0)
            acc = tl.dot(a, b, acc, out_dtype=tl.int32)
        qn = tl.load(QN + rr, mask=mr, other=0)
        xn = tl.load(XN + rn, mask=rn < N, other=0)
        dist = qn[:, None] + xn[None, :] - 2 * acc
        th = tl.load(THR + rr, mask=mr, other=float("-inf"))
        live = mr[:, None] & (rn[None, :] < N)
        hit = (dist.to(tl.float32) <= th[:, None]) & live
        badr = tl.sum((((dist < 0) | (dist > DMAX)) & hit).to(tl.int32), axis=1) > 0
        tl.atomic_or(FL + rr, 4, mask=badr & mr)
        pos = tl.atomic_add(CNT + rr[:, None] + tl.zeros((GR, BN), tl.int32), tl.full((GR, BN), 1, tl.int32),
                            mask=hit, sem="relaxed")
        ok = hit & (pos < CAP)
        key = dist.to(tl.int64) * N + rn[None, :].to(tl.int64)
        tl.store(KEY + rr.to(tl.int64)[:, None] * CAP + pos, key, mask=ok)


PACKED = True              # packed work items for k >= PACKED_MIN_K, built by workp() (two phases: counts, then
                           # prefix sums and fill). r8's one-pass _workp_l2 returned wrong rows (the
                           # bases taken from its scalar atomic adds were wrong); it is no longer called.
PACKED_MIN_K = 17
RB, BCB = 256, 16


# the packed work list built in two phases (r9/src/workp.py, )
@triton.jit
def _wp_count(MX, THR, NCNT, M, NB, NT, RB: tl.constexpr, BCB: tl.constexpr):
    """r9 packed work list, phase 1: hits per (row tile, block), stored at NCNT[block * NT + tile] (no atomics)"""
    tt = tl.program_id(0)
    r = tt * RB + tl.arange(0, RB)
    b = tl.program_id(1) * BCB + tl.arange(0, BCB)
    mask = (b[:, None] < NB) & (r[None, :] < M)
    v = tl.load(MX + r.to(tl.int64)[None, :] * NB + b[:, None], mask=mask, other=float("inf"))
    t = tl.load(THR + r, mask=r < M, other=float("-inf"))
    n = tl.sum(((v <= t[None, :]) & mask).to(tl.int32), axis=1)
    tl.store(NCNT + b.to(tl.int64) * NT + tt, n, mask=b < NB)


@triton.jit
def _wp_fill(MX, THR, NBASE, IBASE, PR, WB, WS, WC, M, NB, NT, RB: tl.constexpr, BCB: tl.constexpr, GR: tl.constexpr):
    """phase 2: rows of each (tile, block) compacted into PR at the exclusive prefix NBASE; items at IBASE"""
    tt = tl.program_id(0)
    r = tt * RB + tl.arange(0, RB)
    b = tl.program_id(1) * BCB + tl.arange(0, BCB)
    mask = (b[:, None] < NB) & (r[None, :] < M)
    v = tl.load(MX + r.to(tl.int64)[None, :] * NB + b[:, None], mask=mask, other=float("inf"))
    t = tl.load(THR + r, mask=r < M, other=float("-inf"))
    hi = ((v <= t[None, :]) & mask).to(tl.int32)
    n = tl.sum(hi, axis=1)
    pos = tl.cumsum(hi, axis=1) - 1
    e = b.to(tl.int64) * NT + tt
    base = tl.load(NBASE + e, mask=b < NB, other=0)
    ib = tl.load(IBASE + e, mask=b < NB, other=0)
    tl.store(PR + base[:, None] + pos, r[None, :] + tl.zeros((BCB, RB), tl.int32), mask=hi > 0)
    ni = (n + GR - 1) // GR
    j = tl.arange(0, RB // GR)
    im = (j[None, :] < ni[:, None]) & (b[:, None] < NB)
    dst = ib[:, None] + j[None, :]
    tl.store(WB + dst, b[:, None] + tl.zeros((BCB, RB // GR), tl.int32), mask=im)
    tl.store(WS + dst, base[:, None] + (j[None, :] * GR).to(tl.int64), mask=im)
    tl.store(WC + dst, tl.minimum(n[:, None] - j[None, :] * GR, GR), mask=im)


def workp(MX, THR, PR, WB, WS, WC, WN, NCNT, M, NB, RB=256, BCB=16, GR=16):
    """packed work list (graph-capturable: fixed shapes, no host sync). NCNT: int32 buffer of NB * cdiv(M, RB)."""
    NT = triton.cdiv(M, RB)
    grid = (NT, triton.cdiv(NB, BCB))
    _wp_count[grid](MX, THR, NCNT, M, NB, NT, RB=RB, BCB=BCB, num_warps=4)
    n = NCNT.to(torch.int64)
    cs = torch.cumsum(n, 0)
    nbase = cs - n
    ni = (n + GR - 1) // GR
    ci = torch.cumsum(ni, 0)
    ibase = ci - ni
    WN.copy_(ci[-1:].to(WN.dtype))
    _wp_fill[grid](MX, THR, nbase, ibase, PR, WB, WS, WC, M, NB, NT, RB=RB, BCB=BCB, GR=GR, num_warps=4)


@triton.jit
def _flags_l2(CNT, FL, M, CAP, K: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0) * B + tl.arange(0, B)
    m = r < M
    n = tl.load(CNT + r, mask=m, other=0)
    f = tl.load(FL + r, mask=m, other=0)
    f = f | tl.where(n > CAP, 1, 0) | tl.where(n < K, 2, 0)
    tl.store(FL + r, f, mask=m)


class GraphUnavailable(RuntimeError):
    pass


class GraphCanonL2:
    """one captured canonical integer-L2 batch of M query rows, k results, for the CanonicalL2 searcher `cl`"""

    def __init__(self, cl, M, k):
        from . import canonical as cn
        if not (1 <= k <= K_MAX and 1 <= M <= ROWS_MAX):
            raise GraphUnavailable("shape outside the graph envelope")
        if not cl.int_ok:
            raise GraphUnavailable("index outside the integer domain")
        self.cl, self.M, self.k = cl, M, k
        dev = cl.dev
        self.N, self.d, self.DP = cl.N, cl.d, cl.DP
        bn = cn.INT8_BN
        while bn > 32 and self.N // bn < k:                # as _int8
            bn //= 2
        self.BN = bn
        self.NB = triton.cdiv(self.N, bn)
        if self.NB < k:
            raise GraphUnavailable("fewer blocks than k")
        if M * self.NB > CELLS_MAX:
            raise GraphUnavailable("stage-1 output too large for a captured batch")
        group = 32
        while group > 1 and triton.cdiv(self.NB, group) < k:
            group //= 2
        self.G = group
        self.NG = triton.cdiv(self.NB, group)
        self.cap = cap_for(k)
        self.dmax = self.d * 65025
        if (self.dmax + 1) * self.N >= (1 << 62):
            raise GraphUnavailable("key range")
        self.WCAP = triton.cdiv(M, GR) * self.NB
        if self.WCAP >= (1 << 31):
            raise GraphUnavailable("work list too long")
        self.nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        self.Q32 = torch.zeros((M, self.d), dtype=torch.float32, device=dev)
        self.qi = torch.zeros((M, self.DP), dtype=torch.int8, device=dev)
        self.qn = torch.zeros(M, dtype=torch.int32, device=dev)
        self.MX = torch.empty((M, self.NB), dtype=torch.float32, device=dev)
        self.GM = torch.empty((M, self.NG), dtype=torch.float32, device=dev)
        self.packed = PACKED and k >= PACKED_MIN_K
        if self.packed:
            self.NCNT = torch.empty(self.NB * triton.cdiv(M, RB), dtype=torch.int32, device=dev)
            self.PR = torch.empty(M * self.NB, dtype=torch.int32, device=dev)
            self.PRN = torch.zeros(1, dtype=torch.int64, device=dev)
            self.PCAP = triton.cdiv(M, RB) * self.NB * (RB // GR)
            self.WS = torch.empty(self.PCAP, dtype=torch.int64, device=dev)
            self.WC = torch.empty(self.PCAP, dtype=torch.int32, device=dev)
            self.WCAP = self.PCAP
        self.WQ = torch.empty(self.WCAP, dtype=torch.int32, device=dev)
        self.WB = torch.empty(self.WCAP, dtype=torch.int32, device=dev)
        self.WN = torch.zeros(1, dtype=torch.int32, device=dev)
        self.KEY = torch.empty((M, self.cap), dtype=torch.int64, device=dev)
        self.CNT = torch.zeros(M, dtype=torch.int32, device=dev)
        self.FL = torch.zeros(M, dtype=torch.int32, device=dev)
        self.D = torch.empty((M, k), dtype=torch.float32, device=dev)
        self.I = torch.empty((M, k), dtype=torch.int64, device=dev)
        self.hD = torch.empty((M, k), dtype=torch.float32, pin_memory=True)
        self.hI = torch.empty((M, k), dtype=torch.int64, pin_memory=True)
        self.hF = torch.empty(M, dtype=torch.int32, pin_memory=True)
        self.BK = 128 if self.DP % 128 == 0 else 32
        self.tma = cl.tma
        self.xs = self.tma and XS_L2_ON and self.DP <= 128
        if self.xs:                                        # X-stationary stage 1 (descriptors live with the graph)
            from triton.tools.experimental_descriptor import create_2d_tma_descriptor
            self.xcfg = dict(XS_L2)
            self.xqd = create_2d_tma_descriptor(self.qi.data_ptr(), M, self.DP, self.xcfg["BM"], 128, 1)
            self.xxd = create_2d_tma_descriptor(cl.Xi.data_ptr(), self.N, self.DP, bn, 128, 1)
            self.xg = min(self.xcfg["ctas"] * self.nsm, self.NB)
        if self.tma:
            from triton.tools.experimental_descriptor import create_2d_tma_descriptor
            self.qd = create_2d_tma_descriptor(self.qi.data_ptr(), M, self.DP, 128, 128, 1)
            self.xd = create_2d_tma_descriptor(cl.Xi.data_ptr(), self.N, self.DP, bn, 128, 1)
        self.cn = cn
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
        cn, cl = self.cn, self.cl
        M, k, d, N = self.M, self.k, self.d, self.N
        self.CNT.zero_(); self.WN.zero_()
        q = self.Q32                                       # domain test per row (flag 8: the caller's brute force)
        dom = ((q >= 0) & (q <= 255) & (q == torch.floor(q))).all(1)
        self.FL.copy_(torch.where(dom, 0, 8).to(torch.int32))
        self.qi[:, :d].copy_((self.Q32.to(torch.int16) - 128).to(torch.int8))
        qq = self.qi.to(torch.int32)
        self.qn.copy_((qq * qq).sum(1).to(torch.int32))
        if self.xs:
            c = self.xcfg
            _int8_blockmin_xs[(self.xg,)](self.xqd, self.xxd, self.qn, cl.xnorm, self.MX, M, N, self.NB, NUM_SMS=self.xg,
                                          BN=self.BN, BM=c["BM"], BK=128, num_warps=c["num_warps"],
                                          num_stages=c["num_stages"])
        elif self.tma:
            grid = (min(self.nsm, triton.cdiv(M, 128) * self.NB),)
            cn._int8_blockmin_tma[grid](self.qd, self.xd, self.qn, cl.xnorm, self.MX, M, N, self.NB, NUM_SMS=self.nsm,
                                        DP=self.DP, BN=self.BN, BM=128, BK=128, num_warps=8, num_stages=2)
        else:
            cn._int8_blockmin[(triton.cdiv(M, 64) * self.NB,)](self.qi, cl.Xi, self.qn, cl.xnorm, self.MX, M, N,
                                                               self.NB, DP=self.DP, BN=self.BN, BM=64,
                                                               BK=128 if self.DP % 128 == 0 else 32, num_warps=4,
                                                               num_stages=3)
        cn._group_min[(triton.cdiv(M, 4), triton.cdiv(self.NB, 1024))](self.MX, self.GM, M, self.NB, self.NG,
                                                                      G=self.G, BR=4, BC=1024, num_warps=4)
        thr = (self.GM.amin(1) if k == 1 else torch.topk(self.GM, k, dim=1, largest=False).values[:, -1]).contiguous()
        npg = self.nsm * PROGRAMS_PER_SM
        if self.packed:
            workp(self.MX, thr, self.PR, self.WB, self.WS, self.WC, self.WN, self.NCNT, M, self.NB, RB, BCB, GR)
            self.KEY.fill_(torch.iinfo(torch.int64).max)
            _sparsep_l2[(npg,)](self.qi, cl.Xi, self.qn, cl.xnorm, thr, self.PR, self.WB, self.WS, self.WC, self.WN,
                                self.KEY, self.CNT, self.FL, M, N, self.cap, self.dmax, NPROG=npg, DP=self.DP, BN=self.BN,
                                BK=self.BK, GR=GR, num_warps=4, num_stages=3)
        else:
            _work_l2[(triton.cdiv(M, GR), triton.cdiv(self.NB, 128))](self.MX, thr, self.WQ, self.WB, self.WN, M,
                                                                     self.NB, self.WCAP, QG=GR, BC=128, num_warps=4)
            self.KEY.fill_(torch.iinfo(torch.int64).max)
            _sparse_l2[(npg,)](self.qi, cl.Xi, self.qn, cl.xnorm, thr, self.WQ, self.WB, self.WN, self.KEY, self.CNT,
                               self.FL, M, N, self.cap, self.WCAP, self.dmax, NPROG=npg, DP=self.DP, BN=self.BN,
                               BK=self.BK, GR=GR, num_warps=4, num_stages=3)
        _flags_l2[(triton.cdiv(M, 1024),)](self.CNT, self.FL, M, self.cap, K=k, B=1024, num_warps=4)
        key = torch.topk(self.KEY, k, dim=1, largest=False, sorted=True).values
        if k > 1:                                          # guard: a repeated (distance, column) key -> flag 16
            dup = (key[:, 1:] == key[:, :-1]).any(1)
            self.FL.bitwise_or_(torch.where(dup, 16, 0).to(torch.int32))
        self.D.copy_(torch.div(key, N, rounding_mode="floor").float())
        self.I.copy_(torch.remainder(key, N))

    def run(self, q):
        """q: (M x d) finite float32 numpy rows. Returns (D, I, flags) (int32 per row, 0 = certified)."""
        self.Q32.copy_(torch.from_numpy(q))
        self.graph.replay()
        self.hD.copy_(self.D, non_blocking=True); self.hI.copy_(self.I, non_blocking=True)
        self.hF.copy_(self.FL, non_blocking=True)
        torch.cuda.current_stream(self.cl.dev).synchronize()
        return self.hD.numpy().copy(), self.hI.numpy().copy(), self.hF.numpy().copy()
