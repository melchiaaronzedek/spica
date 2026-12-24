"""Fused certified top-K pass 1 for TwinFlat. The fp16 score matrix is never written.

  pass A  _fa_blockmax: one Triton program per (BM query rows x BN index columns) tile computes the tile's scores
          on tensor cores (fp16 x fp16, one fp32 register accumulator across the k-loop, no split-K) and stores
          only the per-row maximum of the tile (fp32): MX (M x ceil(N / BN)). Columns past N count as -inf.
  cut     tau_r = K-th largest of MX[r, :] (K distinct blocks -> K distinct real columns with s^ >= tau_r);
          theta_r = fl32_down(fl64_down(tau_r - 2 m_r)) (twinflat.core.cut_down), m_r >= E_thr (the fp32-accumulator
          bound of Lemma 3(a): no output rounding term, the accumulator is compared as it is).
  pass B  _fb_sparse: only the (row, block) pairs with MX >= theta_r are re-computed, in work items of GR rows that
          share one block (BN columns); every column whose fp32 accumulator is >= theta_r is appended to one global
          list (one 64-bit atomic per work item, in-tile exclusive prefix sum). Rows with more than HB_LIMIT hit
          blocks are not re-computed: they are reported as overflow rows (the caller delegates them).
Soundness (Theorem 2 with two evaluations): pass A and pass B evaluate the same pair possibly with different tile
shapes / k-chunking; each evaluation is the root of a summation tree of block FMAs and is within E_thr of FAISS's
score when Assumption 1 (F >= 24, fp32 adds) holds for that kernel configuration -- which the probe
(fused_probe.py) checks for EVERY configuration listed below, as calibrate()'s probe does for the release kernels.

Operands: Q (M x D) fp16/bf16 row-major (D = padded dimension, multiple of 32); X (rows x SX-strided) fp16/bf16
padded copy, or the fp32 index (rows x DX, DX <= D) rounded to fp16 in registers (XF32; k range past DX masked).
"""
import torch
import triton
import triton.language as tl

# pass A configurations (all of them are probed; autotune may pick any). BN is the block width of the cut and of
# pass B; it is fixed by the caller (key), not tuned here.
FA_CONFIGS = [
    triton.Config({"BM": 128}, num_warps=8, num_stages=3),
    triton.Config({"BM": 128}, num_warps=8, num_stages=4),
    triton.Config({"BM": 128}, num_warps=4, num_stages=4),
    triton.Config({"BM": 64}, num_warps=4, num_stages=4),
    triton.Config({"BM": 256}, num_warps=8, num_stages=3),
]
FB_CONFIGS = [
    triton.Config({}, num_warps=4, num_stages=3),
    triton.Config({}, num_warps=8, num_stages=3),
]


@triton.jit
def _fa_body(Q, X, OUT, M, N, NB, scale, SX, DX, pid_m, pid_n,
             D: tl.constexpr, BK: tl.constexpr, XF32: tl.constexpr, KMASK: tl.constexpr, SCALE1: tl.constexpr,
             XPAD: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr, NS: tl.constexpr):
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, D, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(Q + rm.to(tl.int64)[:, None] * D + rk[None, :], mask=rm[:, None] < M, other=0.0)
        if KMASK:
            b = tl.load(X + rn.to(tl.int64)[None, :] * SX + rk[:, None], mask=(rn[None, :] < N) & (rk[:, None] < DX),
                        other=0.0)
        elif XPAD:                                  # padded copy: rows [N, NP) exist and are zero -> no row mask
            b = tl.load(X + rn.to(tl.int64)[None, :] * SX + rk[:, None])
        else:
            b = tl.load(X + rn.to(tl.int64)[None, :] * SX + rk[:, None], mask=rn[None, :] < N, other=0.0)
        if XF32:
            b = b.to(tl.float16)
        acc = tl.dot(a, b, acc)
    if not SCALE1:
        acc = acc * scale
    acc = tl.where(rn[None, :] < N, acc, float("-inf"))
    if NS == 1:
        mx = tl.max(acc, axis=1)
        tl.store(OUT + rm.to(tl.int64) * NB + pid_n, mx, mask=rm < M)
    else:                                           # NS sub-block maxima per tile row (comparisons only)
        sb = tl.arange(0, BN) // (BN // NS)
        for s_ in tl.static_range(NS):
            ms = tl.max(tl.where(sb[None, :] == s_, acc, float("-inf")), axis=1)
            tl.store(OUT + rm.to(tl.int64) * (NB * NS) + pid_n * NS + s_, ms, mask=rm < M)


@triton.autotune(configs=FA_CONFIGS, key=["N", "D", "BK", "BN", "XF32", "KMASK", "XPAD", "NS"])
@triton.jit
def _fa_blockmax(Q, X, OUT, M, N, NB, scale, SX, DX,
                 D: tl.constexpr, BK: tl.constexpr, XF32: tl.constexpr, KMASK: tl.constexpr, SCALE1: tl.constexpr,
                 XPAD: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr, NS: tl.constexpr = 1):
    """OUT[row, j] = max over real columns of [j BN, (j + 1) BN) of the fp32 accumulator <q_row, x_col> (x scale)"""
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    pid_m = pid % num_m                             # query tiles fastest: each index tile is reused from L2
    pid_n = pid // num_m
    _fa_body(Q, X, OUT, M, N, NB, scale, SX, DX, pid_m, pid_n, D, BK, XF32, KMASK, SCALE1, XPAD, BN, BM, NS)


@triton.autotune(configs=FB_CONFIGS, key=["D", "BK", "XF32", "BN", "GR", "KMASK"], reset_to_zero=["CNT"])
@triton.jit
def _fb_sparse(Q, X, THR, PR, WJ, WS, WC, R, C, CNT, N, cap, scale, SX, DX,
               D: tl.constexpr, BK: tl.constexpr, XF32: tl.constexpr, KMASK: tl.constexpr, SCALE1: tl.constexpr,
               BN: tl.constexpr, GR: tl.constexpr):
    """work item w: rows PR[WS[w] + i] (i < WC[w], <= GR) against column block WJ[w] (BN columns); appends
    (row, col) of every pair with fp32 accumulator (x scale) >= THR[row] to R, C (one atomic per work item)"""
    w = tl.program_id(0)
    j = tl.load(WJ + w)
    s0 = tl.load(WS + w)
    cnt = tl.load(WC + w)
    i = tl.arange(0, GR)
    mrow = i < cnt
    rr = tl.load(PR + s0 + i, mask=mrow, other=0)
    rn = j * BN + tl.arange(0, BN)
    acc = tl.zeros((GR, BN), dtype=tl.float32)
    for k0 in range(0, D, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(Q + rr.to(tl.int64)[:, None] * D + rk[None, :], mask=mrow[:, None], other=0.0)
        if KMASK:
            b = tl.load(X + rn.to(tl.int64)[None, :] * SX + rk[:, None], mask=(rn[None, :] < N) & (rk[:, None] < DX),
                        other=0.0)
        else:
            b = tl.load(X + rn.to(tl.int64)[None, :] * SX + rk[:, None], mask=rn[None, :] < N, other=0.0)
        if XF32:
            b = b.to(tl.float16)
        acc = tl.dot(a, b, acc)
    if not SCALE1:
        acc = acc * scale
    th = tl.load(THR + rr, mask=mrow, other=float("inf"))
    hit = (acc >= th[:, None]) & mrow[:, None] & (rn[None, :] < N)
    nhit = tl.sum(tl.sum(hit.to(tl.int32), axis=1), axis=0)
    if nhit > 0:
        base = tl.atomic_add(CNT, nhit.to(tl.int64), sem="relaxed")
        h = tl.reshape(hit.to(tl.int64), (GR * BN,))
        pos = base + tl.cumsum(h, 0) - 1
        okf = tl.reshape(hit, (GR * BN,)) & (pos < cap)
        rfl = tl.reshape(rr[:, None] + tl.zeros((GR, BN), tl.int32), (GR * BN,))
        cfl = tl.reshape(rn[None, :] + tl.zeros((GR, BN), tl.int32), (GR * BN,))
        tl.store(R + pos, rfl, mask=okf)
        tl.store(C + pos, cfl, mask=okf)


# pass A, Hopper TMA + persistent variant (fp16/bf16 padded copy only): NUM_SMS programs walk the output tiles
# (query tiles fastest, as above); operand tiles arrive by TMA (out-of-bounds rows read as zero); the k-loop and the
# tile loop are flattened so loads of the next tile overlap the current tile's epilogue. Same per-element
# accumulation (tl.dot k16 chain, one fp32 register accumulator, no split-K) and the same epilogue as _fa_blockmax.
# TMA descriptors carry the block shape, so this kernel is not autotuned: one configuration per block width BN,
# chosen by the kerneltune measurements; both are probed.
FA_TMA_CONFIGS = [
    {"BM": 128, "BK": 64, "num_warps": 8, "num_stages": 3},
    {"BM": 128, "BK": 64, "num_warps": 8, "num_stages": 4},
]
FA_TMA_BY_BN = {256: 1, 128: 0}


@triton.jit
def _fa_blockmax_tma(qd, xd, OUT, M, N, NB, scale, NUM_SMS: tl.constexpr, D: tl.constexpr, BN: tl.constexpr,
                     BM: tl.constexpr, BK: tl.constexpr, DT: tl.constexpr, SCALE1: tl.constexpr,
                     NS: tl.constexpr = 1, EPI: tl.constexpr = 1, OUT2=0, DUAL: tl.constexpr = False):
    start = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_tiles = num_m * NB
    k_tiles = tl.cdiv(D, BK)
    tiles_here = num_tiles // NUM_SMS
    if start < num_tiles % NUM_SMS:
        tiles_here += 1
    tile = start - NUM_SMS
    ki = -1
    pid_m = 0
    pid_n = 0
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, k_tiles * tiles_here):
        ki = tl.where(ki == k_tiles - 1, 0, ki + 1)
        if ki == 0:
            tile += NUM_SMS
            pid_m = tile % num_m
            pid_n = tile // num_m
        a = tl._experimental_descriptor_load(qd, [pid_m * BM, ki * BK], [BM, BK], DT)
        b = tl._experimental_descriptor_load(xd, [pid_n * BN, ki * BK], [BN, BK], DT)
        acc = tl.dot(a, b.T, acc)
        if ki == k_tiles - 1:
            rm = pid_m * BM + tl.arange(0, BM)
            rn = pid_n * BN + tl.arange(0, BN)
            if not SCALE1:
                acc = acc * scale
            v = tl.where(rn[None, :] < N, acc, float("-inf"))
            if NS == 1:
                tl.store(OUT + rm.to(tl.int64) * NB + pid_n, tl.max(v, axis=1), mask=rm < M)
            elif EPI == 0:                          # maxima of NS sub-blocks of BN // NS columns (comparisons only)
                sm = tl.max(tl.reshape(v, (BM, NS, BN // NS)), axis=2)
                rs = pid_n * NS + tl.arange(0, NS)
                tl.store(OUT + rm.to(tl.int64)[:, None] * (NB * NS) + rs[None, :], sm, mask=(rm < M)[:, None])
            else:                                   # same maxima without a layout change: one masked row max per sub-block
                sb = tl.arange(0, BN) // (BN // NS)
                bm = tl.full((BM,), float("-inf"), tl.float32)
                for s_ in tl.static_range(NS):
                    ms = tl.max(tl.where(sb[None, :] == s_, v, float("-inf")), axis=1)
                    tl.store(OUT + rm.to(tl.int64) * (NB * NS) + pid_n * NS + s_, ms, mask=rm < M)
                    bm = tl.maximum(bm, ms)
                if DUAL:                            # also the block maximum (= max of the sub-block maxima)
                    tl.store(OUT2 + rm.to(tl.int64) * NB + pid_n, bm, mask=rm < M)
            acc = tl.zeros((BM, BN), dtype=tl.float32)


FA_IMPL = "tma"          # pass A: "plain" (_fa_blockmax, autotuned) | "tma" (_fa_blockmax_tma, FA_TMA_BY_BN config;
                         # used for the fp16/bf16 padded copy and BN in FA_TMA_BY_BN, else plain)
_NSM = {}

# ---- v6 (fusedB) additions --------------------------------------------------------------------------
# (a) pass A at a padded dimension that is not a multiple of BK = 64 (e.g. 96): the TMA kernel with BK = 64 runs
#     ceil(D / 64) k-steps and multiplies zero padding (D = 96 -> 128 effective). FA_TMA_BY_D_BN picks a BK = 32
#     configuration there (3 k-steps at D = 96, no padding products). Same per-element accumulation rule (tl.dot k16
#     chain into one fp32 register accumulator, no split-K); every configuration in FA_TMA_CONFIGS is probed.
# (b) two-level block maxima: pass A stores the maxima of NS sub-blocks of SUB = BN / NS columns per tile (a max over
#     the same accumulator values; no arithmetic changes), the cut takes tau = K-th largest sub-block maximum (K
#     distinct sub-blocks -> K distinct real columns with s^ >= tau, the condition Theorem 2 needs) and pass B
#     re-computes only hit sub-blocks (SUB columns instead of BN).
# (c) two-stage exact K-th largest: group maxima GM over CUT_G consecutive (sub-)block maxima; t0 = K-th largest of GM
#     (a K-th largest of a sub-multiset, so t0 <= tau); every entry >= lo = cut(t0) (<= cut(tau)) is extracted in one
#     streaming pass with its value; tau = K-th largest extracted value of the row (exact: all entries >= tau are
#     extracted and there are >= K of them); hits = extracted entries >= cut(tau). Identical tau, cut and hit set to a
#     dense torch.topk over the whole row; any NaN / +inf maximum in a sub-batch -> the v5 dense path for it.
FA_TMA_CONFIGS = FA_TMA_CONFIGS + [
    {"BM": 128, "BK": 32, "num_warps": 8, "num_stages": 3},
    {"BM": 128, "BK": 32, "num_warps": 8, "num_stages": 5},
]
# (D % 64 != 0, BN) -> config index (fusedB micro-benchmark, Deep 50M sub-batch: BK 64 st 4 43.3 ms, BK 32 st 5 38.8 ms)
FA_TMA_BY_D_BN = {(True, 256): 3, (True, 128): 2}
NSUB = 1                 # sub-blocks per pass-A tile (1 = v5: one maximum per BN-wide block)
SUB_MIN = 64             # never split below this width
CUT_IMPL = "two_stage"   # "topk" (v5: dense torch.topk over the row) | "two_stage" (c)
CUT_G = 32               # (sub-)blocks per group of the first stage
CUT_DUAL = True          # NS > 1 with TMA: pass A also stores the block maxima; the first stage runs on them
EXT_BR, EXT_BC = 2, 1024  # extraction program tile (rows x entries; fusedB micro-benchmark choice)
GMX_BR, GMX_BC = 4, 1024  # group-maximum program tile


def tma_cfg_index(D, BN):
    if D % 64 != 0 and (True, BN) in FA_TMA_BY_D_BN:
        return FA_TMA_BY_D_BN[(True, BN)]
    return FA_TMA_BY_BN.get(BN, 0)


def nsub_for(BN):
    """sub-blocks per tile for block width BN (power of two; 1 keeps v5's one maximum per block)"""
    ns = NSUB
    while ns > 1 and BN // ns < SUB_MIN:
        ns //= 2
    return max(ns, 1)


def tma_ok(q, X, BN):
    M, D = q.shape
    return (X.dtype == q.dtype and q.dtype in (torch.float16, torch.bfloat16) and X.shape[1] == D
            and BN in FA_TMA_BY_BN and (D * q.element_size()) % 16 == 0)


def block_max_tma(q, X, N, BN, out=None, cfg=None, scale=1.0, NS=1, EPI=1, out2=None):
    """pass A by TMA (operand rows / k columns beyond the tensors read as zero: padding products are zero).
    Output M x (NB * NS): the maxima of NS sub-blocks of BN / NS columns per block (NS = 1: block maxima)"""
    from triton.tools.experimental_descriptor import create_2d_tma_descriptor
    M, D = q.shape
    cfg = dict(cfg or FA_TMA_CONFIGS[tma_cfg_index(D, BN)])
    NB = triton.cdiv(N, BN)
    if out is None:
        out = torch.empty((M, NB * NS), dtype=torch.float32, device=q.device)
    key = q.device.index or 0
    if key not in _NSM:
        _NSM[key] = torch.cuda.get_device_properties(q.device).multi_processor_count
    if R9_QS_HOOK is not None and NS == 1 and out2 is None and float(scale) == 1.0:   # canonical calls only
        r9out = R9_QS_HOOK(q, X, N, BN, out, _NSM[key])
        if r9out is not None:
            return r9out
    if xs_ok(D, BN, NS, out2):                       # X-stationary pass A (same per-score arithmetic)
        es = q.element_size()
        qd = create_2d_tma_descriptor(q.data_ptr(), M, D, XS_CFG[BN]["BM"], _bk(D), es)
        xd = create_2d_tma_descriptor(X.data_ptr(), X.shape[0], D, BN, _bk(D), es)
        xs_launch(qd, xd, out, M, N, NB, BN, D, _NSM[key], scale,
                  tl.float16 if q.dtype == torch.float16 else tl.bfloat16)
        return out
    BM, BK = cfg.pop("BM"), cfg.pop("BK")
    es = q.element_size()
    qd = create_2d_tma_descriptor(q.data_ptr(), M, D, BM, BK, es)
    xd = create_2d_tma_descriptor(X.data_ptr(), X.shape[0], D, BN, BK, es)
    nsm = _NSM[key]
    grid = (min(nsm, triton.cdiv(M, BM) * NB),)
    dt = tl.float16 if q.dtype == torch.float16 else tl.bfloat16
    _fa_blockmax_tma[grid](qd, xd, out, M, N, NB, float(scale), NUM_SMS=nsm, D=D, BN=BN, BM=BM, BK=BK, DT=dt,
                           SCALE1=float(scale) == 1.0, NS=NS, EPI=EPI, OUT2=out if out2 is None else out2, DUAL=out2 is not None, **cfg)
    return out


def _bk(D):
    return 64 if D % 64 == 0 else 32


# ---- r7: X-stationary pass A (one column tile on chip, the query tiles stream past it; same per-score arithmetic) ----
@triton.jit
def _fa_blockmax_xs(qd, xd, OUT, M, N, NB, scale, NUM_SMS: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr,
                    BK: tl.constexpr, KT: tl.constexpr, DT: tl.constexpr, SCALE1: tl.constexpr):
    start = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    for pid_n in range(start, NB, NUM_SMS):
        b0 = tl._experimental_descriptor_load(xd, [pid_n * BN, 0], [BN, BK], DT)
        if KT > 1:
            b1 = tl._experimental_descriptor_load(xd, [pid_n * BN, BK], [BN, BK], DT)
        if KT > 2:
            b2 = tl._experimental_descriptor_load(xd, [pid_n * BN, 2 * BK], [BN, BK], DT)
        if KT > 3:
            b3 = tl._experimental_descriptor_load(xd, [pid_n * BN, 3 * BK], [BN, BK], DT)
        rn = pid_n * BN + tl.arange(0, BN)
        for pid_m in range(0, num_m):
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            a0 = tl._experimental_descriptor_load(qd, [pid_m * BM, 0], [BM, BK], DT)
            acc = tl.dot(a0, b0.T, acc)
            if KT > 1:
                a1 = tl._experimental_descriptor_load(qd, [pid_m * BM, BK], [BM, BK], DT)
                acc = tl.dot(a1, b1.T, acc)
            if KT > 2:
                a2 = tl._experimental_descriptor_load(qd, [pid_m * BM, 2 * BK], [BM, BK], DT)
                acc = tl.dot(a2, b2.T, acc)
            if KT > 3:
                a3 = tl._experimental_descriptor_load(qd, [pid_m * BM, 3 * BK], [BM, BK], DT)
                acc = tl.dot(a3, b3.T, acc)
            if not SCALE1:
                acc = acc * scale
            rm = pid_m * BM + tl.arange(0, BM)
            v = tl.where(rn[None, :] < N, acc, float("-inf"))
            tl.store(OUT + rm.to(tl.int64) * NB + pid_n, tl.max(v, axis=1), mask=rm < M)


R9_QS_HOOK = None          # set only while CanonicalIP._batch runs (graphcanon.qs_pass_a); FAISS-order calls see None
XS_ON = True
XS_CFG = {256: {"BM": 64, "num_warps": 4, "num_stages": 4, "ctas": 2},     # (best or within 2%)
          128: {"BM": 64, "num_warps": 4, "num_stages": 3, "ctas": 3}}


def xs_ok(D, BN, NS=1, out2=None):
    return XS_ON and NS == 1 and out2 is None and BN in XS_CFG and triton.cdiv(D, _bk(D)) <= 4


def xs_launch(qd, xd, out, M, N, NB, BN, D, nsm, scale=1.0, dt=None):
    c = XS_CFG[BN]
    g = min(c["ctas"] * nsm, NB)
    _fa_blockmax_xs[(g,)](qd, xd, out, M, N, NB, float(scale), NUM_SMS=g, BN=BN, BM=c["BM"], BK=_bk(D),
                          KT=triton.cdiv(D, _bk(D)), DT=tl.float16 if dt is None else dt, SCALE1=float(scale) == 1.0,
                          num_warps=c["num_warps"], num_stages=c["num_stages"])


SPARSE_GR = 32           # rows per pass-B work item
HB_LIMIT_MIN = 16384     # rows with more hit blocks than max(HB_LIMIT_MIN, HB_LIMIT_K * K) are overflow rows
HB_LIMIT_K = 16
MX_BYTES = 4 << 30       # block-maximum matrix per sub-batch of rows (sub-batches re-read the index)
MAX_PAIRS = 1 << 30


class FusedOverflow(RuntimeError):
    pass


def block_max(q, X, N, BN, scale=1.0, out=None, NS=1):
    """(M x ceil(N / BN) * NS) fp32 (sub-)block maxima of the fp32 accumulators (pass A)"""
    M, D = q.shape
    NB = triton.cdiv(N, BN)
    if out is None:
        out = torch.empty((M, NB * NS), dtype=torch.float32, device=q.device)
    xf32 = X.dtype == torch.float32
    kmask = X.shape[1] < D
    xpad = (not xf32) and (not kmask) and X.shape[0] >= NB * BN
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * NB,)  # noqa: E731
    _fa_blockmax[grid](q, X, out, M, N, NB, float(scale), X.stride(0), X.shape[1], D=D, BK=_bk(D), XF32=xf32,
                       KMASK=kmask, SCALE1=float(scale) == 1.0, XPAD=xpad, BN=BN, NS=NS)
    return out


class SparseBuf:
    """reusable output list of pass B"""

    def __init__(self, dev, cap=1 << 22):
        self.dev, self.cap = dev, cap
        self.R = self.C = None
        self.cnt = torch.zeros(1, dtype=torch.int64, device=dev)

    def ensure(self, cap):
        if self.R is None or self.R.numel() < cap:
            self.R = self.C = None
            self.cap = max(cap, self.cap)
            self.R = torch.empty(self.cap, dtype=torch.int32, device=self.dev)
            self.C = torch.empty(self.cap, dtype=torch.int32, device=self.dev)


def work_items(hr, hb, M, GR):
    """(row, block) hit pairs -> work items of <= GR rows sharing one block. Returns PR (rows grouped by block),
    WJ (block of item), WS (first slot of item in PR), WC (rows in item)"""
    o = torch.argsort(hb * M + hr)
    hr, hb = hr[o], hb[o]
    nb = int(hb.max()) + 1 if len(hb) else 1
    cnt_j = torch.bincount(hb, minlength=nb)
    start_j = torch.cumsum(cnt_j, 0) - cnt_j
    pos = torch.arange(len(hb), device=hb.device) - start_j[hb]
    WS = torch.nonzero((pos % GR) == 0).flatten()
    WJ = hb[WS].to(torch.int32).contiguous()
    WC = torch.minimum(cnt_j[hb[WS]] - pos[WS], torch.full_like(WS, GR)).to(torch.int32).contiguous()
    return hr.to(torch.int32).contiguous(), WJ, WS.to(torch.int32).contiguous(), WC


def sparse_pairs(buf, q, X, N, thr, hr, hb, BN, scale=1.0, GR=None):
    """pass B on the given hit (row, block) pairs; returns candidate rows and columns (int64, any order)"""
    GR = GR or SPARSE_GR
    M, D = q.shape
    dev = q.device
    if len(hr) == 0:
        e = torch.zeros(0, dtype=torch.long, device=dev)
        return e, e
    PR, WJ, WS, WC = work_items(hr, hb, M, GR)
    xf32 = X.dtype == torch.float32
    kmask = X.shape[1] < D
    need = max(1 << 20, 2 * len(hr) * 8)                 # first guess: ~8 pairs per hit block (grown below)
    buf.ensure(min(need, MAX_PAIRS))
    while True:
        buf.cnt.zero_()
        _fb_sparse[(len(WS),)](q, X, thr, PR, WJ, WS, WC, buf.R, buf.C, buf.cnt, N, buf.cap, float(scale),
                               X.stride(0), X.shape[1], D=D, BK=_bk(D), XF32=xf32, KMASK=kmask,
                               SCALE1=float(scale) == 1.0, BN=BN, GR=GR)
        n = int(buf.cnt.item())
        if n < 0 or n > MAX_PAIRS:
            raise FusedOverflow(f"{n} candidate pairs")
        if n <= buf.cap:
            return buf.R[:n].long(), buf.C[:n].long()
        buf.cap = 0
        buf.R = buf.C = None
        buf.ensure(int(n * 1.25) + 1024)


# ---- (c) two-stage exact cut ----
@triton.jit
def _nanmax(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _gmax(MX, GM, M, NBS, NG, BR: tl.constexpr, BC: tl.constexpr, G: tl.constexpr):
    """GM[r, g] = max of MX[r, g G : (g + 1) G] (entries past NBS count as -inf), NaN-propagating: a NaN entry makes
    its group maximum NaN (the caller then uses the dense path)"""
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rr = pid_r * BR + tl.arange(0, BR)
    cc = pid_c * BC + tl.arange(0, BC)
    m = (rr[:, None] < M) & (cc[None, :] < NBS)
    x = tl.load(MX + rr.to(tl.int64)[:, None] * NBS + cc[None, :], mask=m, other=float("-inf"))
    g = tl.reduce(tl.reshape(x, (BR, BC // G, G)), 2, _nanmax)
    gg = pid_c * (BC // G) + tl.arange(0, BC // G)
    tl.store(GM + rr.to(tl.int64)[:, None] * NG + gg[None, :], g, mask=(rr[:, None] < M) & (gg[None, :] < NG))


@triton.jit
def _extract(MX, LO, R, B, V, CNT, M, NBS, cap, BR: tl.constexpr, BC: tl.constexpr):
    """append (row, column, value) of every MX[row, column] >= LO[row] to R, B, V (one atomic per program)"""
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rr = pid_r * BR + tl.arange(0, BR)
    cc = pid_c * BC + tl.arange(0, BC)
    m = (rr[:, None] < M) & (cc[None, :] < NBS)
    x = tl.load(MX + rr.to(tl.int64)[:, None] * NBS + cc[None, :], mask=m, other=float("-inf"))
    lo = tl.load(LO + rr, mask=rr < M, other=float("inf"))
    hit = (x >= lo[:, None]) & m
    n = tl.sum(tl.sum(hit.to(tl.int32), axis=1), axis=0)
    if n > 0:
        base = tl.atomic_add(CNT, n.to(tl.int64), sem="relaxed")
        h = tl.reshape(hit.to(tl.int32), (BR * BC,))
        pos = base + tl.cumsum(h, 0).to(tl.int64) - 1
        ok = tl.reshape(hit, (BR * BC,)) & (pos < cap)
        rfl = tl.reshape(rr[:, None] + tl.zeros((BR, BC), tl.int32), (BR * BC,))
        cfl = tl.reshape(cc[None, :] + tl.zeros((BR, BC), tl.int32), (BR * BC,))
        tl.store(R + pos, rfl, mask=ok)
        tl.store(B + pos, cfl, mask=ok)
        tl.store(V + pos, tl.reshape(x, (BR * BC,)), mask=ok)


class CutBuf:
    """reusable buffers of the two-stage cut"""

    def __init__(self, dev, cap=1 << 22):
        self.dev, self.cap = dev, cap
        self.R = self.B = self.V = None
        self.cnt = torch.zeros(1, dtype=torch.int64, device=dev)
        self.flag = torch.zeros(1, dtype=torch.int32, device=dev)

    def ensure(self, cap):
        if self.R is None or self.R.numel() < cap:
            self.R = self.B = self.V = None
            self.cap = max(cap, self.cap)
            self.R = torch.empty(self.cap, dtype=torch.int32, device=self.dev)
            self.B = torch.empty(self.cap, dtype=torch.int32, device=self.dev)
            self.V = torch.empty(self.cap, dtype=torch.float32, device=self.dev)


def group_max(MX, G):
    """(GM, bad): group maxima and whether any of them is NaN or +inf (then the dense path is used)"""
    M, NBS = MX.shape
    NG = triton.cdiv(NBS, G)
    GM = torch.empty((M, NG), dtype=torch.float32, device=MX.device)
    BC = max(GMX_BC, G)
    _gmax[(triton.cdiv(M, GMX_BR), triton.cdiv(NBS, BC))](MX, GM, M, NBS, NG, BR=GMX_BR, BC=BC, G=G, num_warps=4)
    bad = bool((~(GM <= 3.4028234663852886e38) & (GM != float("-inf"))).any())
    return GM, bad


def extract(MX, lo, cb):
    """(rows int32, columns int32, values fp32) of the entries MX[r, c] >= lo[r], any order"""
    M, NBS = MX.shape
    grid = (triton.cdiv(M, EXT_BR), triton.cdiv(NBS, EXT_BC))
    while True:
        cb.cnt.zero_()
        _extract[grid](MX, lo, cb.R, cb.B, cb.V, cb.cnt, M, NBS, cb.cap, BR=EXT_BR, BC=EXT_BC, num_warps=4)
        n = int(cb.cnt.item())
        if n <= cb.cap:
            return cb.R[:n], cb.B[:n], cb.V[:n]
        cb.cap = 0
        cb.R = cb.B = cb.V = None
        cb.ensure(int(n * 1.25) + 1024)


def _desc_key(R, V):
    """int64 key ordering (row ascending, value descending) for finite / -inf fp32 values"""
    u = V.contiguous().view(torch.int32).to(torch.int64)
    o = torch.where(u < 0, u ^ 0x7FFFFFFF, u)          # signed-int order = float order
    return (R.to(torch.int64) << 32) + ((1 << 31) - 1 - o)


def cut_dense(MX, k, m2, cut_fn, hb_limit):
    """v5's cut: dense topk over the row, threshold, hit blocks; returns (thr, hr, hb, ov)"""
    tau = torch.topk(MX, k, dim=1).values[:, -1]
    thr = cut_fn(tau, m2).contiguous()
    hit = MX >= thr[:, None]
    nh = hit.sum(1)
    ov = nh > hb_limit
    if bool(ov.any()):
        hit &= ~ov[:, None]
    hr, hb = torch.nonzero(hit, as_tuple=True)
    return thr, hr, hb, ov


def _group_for(nbs, k):
    G = CUT_G
    while G > 1 and triton.cdiv(nbs, G) < 4 * k:
        G //= 2
    return G


def _finish(R, B, V, t0, lo, k, m2, cut_fn, hb_limit, M, stats):
    """(R, B, V) = every entry >= lo of the row (lo = cut(t0), t0 <= tau): exact tau, thr, hits, overflow rows"""
    if k == 1:
        tau = t0                                        # the row maximum is the maximum of the group maxima
    else:
        key = _desc_key(R, V)
        _, o = torch.sort(key)
        Vs = V[o]
        cnt = torch.bincount(R.long(), minlength=M)[:M]
        start = torch.cumsum(cnt, 0) - cnt
        ok = cnt >= k
        idx = torch.clamp(start + (k - 1), max=max(len(Vs) - 1, 0))
        tau = torch.where(ok, Vs[idx] if len(Vs) else t0, t0)
        # rows with fewer than k extracted entries: only rows with lo = +inf (m2 = -inf, padded rows: thr = +inf
        # whatever tau is); anything else would contradict t0 <= tau -> dense path
        if not bool((ok | (lo == float("inf"))).all()):
            return None
    thr = cut_fn(tau, m2).contiguous()
    hit = V >= thr[R.long()]
    Rh = R[hit].long()
    nh = torch.bincount(Rh, minlength=M)[:M]
    ov = nh > hb_limit
    hb = B[hit].long()
    if bool(ov.any()):
        keep = ~ov[Rh]
        Rh, hb = Rh[keep], hb[keep]
    if stats is not None:
        stats["cut_extracted"] = stats.get("cut_extracted", 0) + len(R)
    return thr, Rh, hb, ov


def cut_two_stage(MX, k, m2, cut_fn, hb_limit, cb, stats=None):
    """(c): the same (thr, hr, hb, ov) as cut_dense (hr, hb in another order), or None (non-finite maxima: use
    cut_dense). Needs ceil(NBS / G) >= 4 k for some G >= 2 (else None)."""
    M, NBS = MX.shape
    G = _group_for(NBS, k)
    if G < 2:
        return None
    GM, bad = group_max(MX, G)
    if bad:
        return None
    t0 = GM.amax(1) if k == 1 else torch.topk(GM, k, dim=1).values[:, -1]
    lo = cut_fn(t0, m2).contiguous()
    cb.ensure(max(1 << 20, 4 * M * k))
    R, B, V = extract(MX, lo, cb)
    if stats is not None:
        stats["cut_group"] = G
    return _finish(R, B, V, t0, lo, k, m2, cut_fn, hb_limit, M, stats)


def cut_two_stage_dual(MX, MXB, NS, k, m2, cut_fn, hb_limit, cb, stats=None):
    """(c) with pass A's two outputs: MX (M x NB NS sub-block maxima) and MXB (M x NB block maxima, MXB[r, b] =
    max of MX[r, b NS : (b + 1) NS]). Group maxima, t0 and the extraction run on MXB; the sub-block maxima of the
    extracted blocks are gathered from MX and kept if >= lo (every sub-block maximum >= lo lies in a block whose
    maximum is >= lo, so the kept set is every MX entry >= lo of the row). tau = K-th largest SUB-block maximum
    (exact), thr, hits (sub-blocks) as cut_dense(MX)."""
    M, NB = MXB.shape
    G = _group_for(NB, k)
    if G < 2:
        return None
    GM, bad = group_max(MXB, G)
    if bad:
        return None
    t0 = GM.amax(1) if k == 1 else torch.topk(GM, k, dim=1).values[:, -1]
    lo = cut_fn(t0, m2).contiguous()
    cb.ensure(max(1 << 20, 4 * M * k))
    R, Bk, _ = extract(MXB, lo, cb)
    Rl, Bl = R.long(), Bk.long()
    V4 = MX.view(M, NB, NS)[Rl, Bl].reshape(-1)
    R4 = Rl.repeat_interleave(NS)
    S4 = (Bl[:, None] * NS + torch.arange(NS, device=MX.device)[None, :]).reshape(-1)
    keep = V4 >= lo[R4]
    if stats is not None:
        stats["cut_group"] = G
        stats["cut_blocks_extracted"] = stats.get("cut_blocks_extracted", 0) + len(R)
    return _finish(R4[keep], S4[keep], V4[keep], t0, lo, k, m2, cut_fn, hb_limit, M, stats)


def fused_topk(q, X, N, k, m2, cut_fn, buf, BN, scale=1.0, stats=None, plain=False):
    """certified top-K candidates without the score matrix. q (M x D) low precision; X the index operand
    (padded fp16/bf16 copy or fp32); m2 (M,) fp64 = 2 x margin (margin >= E_thr per row, -inf for padded rows);
    cut_fn(tau fp32, m2 fp64) -> fp32 cut rounded down (twinflat.core.cut_down). Returns (r, c, overflow_rows bool).
    plain (r5, port of ): pass A by block_max_plain (a shard whose TMA pass A cannot run; NS = 1)."""
    M, D = q.shape
    dev = q.device
    NB = triton.cdiv(N, BN)
    NS = 1 if plain else nsub_for(BN)
    SUBW = BN // NS
    hb_limit = max(HB_LIMIT_MIN, HB_LIMIT_K * k)
    rows_per = max(1, min(M, MX_BYTES // (4 * NB * (NS + (1 if NS > 1 else 0)))))
    rs, cs = [], []
    over = torch.zeros(M, dtype=torch.bool, device=dev)
    nhit_total = 0
    cb = None
    if CUT_IMPL == "two_stage":
        cb = getattr(buf, "cutbuf", None)
        if cb is None:
            cb = buf.cutbuf = CutBuf(dev)
    for a in range(0, M, rows_per):
        b = min(M, a + rows_per)
        qa = q[a:b]
        MXB = None
        if plain:                                       # no TMA on this GPU
            MX = block_max_plain(qa, X, N, BN, scale=scale)
        elif FA_IMPL == "tma" and tma_ok(qa, X, BN):
            if NS > 1 and cb is not None and CUT_DUAL:
                MXB = torch.empty((b - a, NB), dtype=torch.float32, device=dev)
            MX = block_max_tma(qa.contiguous(), X, N, BN, scale=scale, NS=NS, out2=MXB)
        else:
            MX = block_max(qa, X, N, BN, scale, NS=NS)
        if cb is None:
            res = None
        elif MXB is not None:
            res = cut_two_stage_dual(MX, MXB, NS, k, m2[a:b], cut_fn, hb_limit, cb, stats)
        else:
            res = cut_two_stage(MX, k, m2[a:b], cut_fn, hb_limit, cb, stats)
        if res is None:
            res = cut_dense(MX, k, m2[a:b], cut_fn, hb_limit)
            if stats is not None and cb is not None:
                stats["cut_dense_fallbacks"] = stats.get("cut_dense_fallbacks", 0) + 1
        thr, hr, hb, ov = res
        over[a:b] = ov
        del MX, MXB
        nhit_total += len(hr)
        r, c = sparse_pairs(buf, qa, X, N, thr, hr, hb, SUBW, scale)
        rs.append(r + a); cs.append(c)
    if stats is not None:
        stats["fused_hit_blocks"] = stats.get("fused_hit_blocks", 0) + nhit_total
        stats["fused_overflow_rows"] = stats.get("fused_overflow_rows", 0) + int(over.sum())
        stats["fused_subbatches"] = stats.get("fused_subbatches", 0) + -(-M // rows_per)
    return torch.cat(rs), torch.cat(cs), over


def warm(q, X, N, BN, plain=False):
    """compile / autotune pass A and pass B once at this (N, D, BN, layout): q are zeros (the autotune key does not
    hold the number of rows); pass B on one dummy work item with an infinite threshold (no output). plain
    (r5, port of ): the plain pass A, the only pass A such a shard launches"""
    M, D = q.shape
    NS = 1 if plain else nsub_for(BN)
    if plain:
        block_max_plain(q, X, N, BN)
    else:
        if FA_IMPL == "tma" and tma_ok(q, X, BN):
            block_max_tma(q, X, N, BN, NS=NS)
        block_max(q, X, N, BN, NS=NS)
    buf = SparseBuf(q.device, cap=1 << 16)
    thr = torch.full((M,), float("inf"), device=q.device)
    hr = torch.zeros(1, dtype=torch.long, device=q.device)
    sparse_pairs(buf, q, X, N, thr, hr, hr.clone(), BN // NS)


# ---- pass A without TMA (GPUs before sm_90, e.g. the RTX A6000, sm_86) -----------------------------
# Fallback order of a fused shard (twinflat.FUSED_PLAIN): the TMA pass A above -> this plain pass A -> FUSED_FALLBACK.
# A shard reaches it only when its TMA pass A cannot run, and uses it only after the probe add-on (addon/v2p_calib.py, part (d))
# ran the fused probe on it and the probe passed (fa_plain = True). Shards whose TMA pass A runs (H200) never launch it.
# _fa_blockmax_plain = _fa_blockmax without the autotuner: the same program order and the same body (_fa_body: tl.dot
# k16 chain into one fp32 register accumulator per element, no split-K), launched with one fixed configuration per
# padded-dimension class (FA_PLAIN_BY_D, chosen on an RTX A6000, where every measured
# configuration gave block maxima bit-identical to the package's reference configuration). BK = 32 divides every
# padded dimension; the shared memory of both entries is <= 48 KiB (sm_86: 99 KiB per block). Block width BN = the
# caller's (the cut's and pass B's); one maximum per block (NS = 1).
FA_PLAIN_BY_D = {True: {'BM': 64, 'BK': 32, 'num_warps': 8, 'num_stages': 3},      # D % 64 != 0 (Deep, d = 96)
                 False: {'BM': 128, 'BK': 32, 'num_warps': 8, 'num_stages': 3}}     # D % 64 == 0


def plain_cfg(D, BN):
    """the plain pass-A configuration at padded dimension D (a multiple of 32), block width BN"""
    c = dict(FA_PLAIN_BY_D[D % 64 != 0])
    while D % c["BK"]:
        c["BK"] //= 2
    return c


@triton.jit
def _fa_blockmax_plain(Q, X, OUT, M, N, NB, scale, SX, DX,
                       D: tl.constexpr, BK: tl.constexpr, XF32: tl.constexpr, KMASK: tl.constexpr,
                       SCALE1: tl.constexpr, XPAD: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr):
    """= _fa_blockmax (NS = 1) with the configuration given by the caller instead of the autotuner"""
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    pid_m = pid % num_m                             # query tiles fastest: each index tile is reused from L2
    pid_n = pid // num_m
    _fa_body(Q, X, OUT, M, N, NB, scale, SX, DX, pid_m, pid_n, D, BK, XF32, KMASK, SCALE1, XPAD, BN, BM, 1)


def block_max_plain(q, X, N, BN, cfg=None, scale=1.0, out=None):
    """(M x ceil(N / BN)) fp32 block maxima of the fp32 accumulators: pass A without TMA, one configuration"""
    M, D = q.shape
    c = dict(cfg or plain_cfg(D, BN))
    BM, BK = c.pop("BM"), c.pop("BK")
    assert D % BK == 0, (D, BK)
    NB = triton.cdiv(N, BN)
    if out is None:
        out = torch.empty((M, NB), dtype=torch.float32, device=q.device)
    xf32 = X.dtype == torch.float32
    kmask = X.shape[1] < D
    xpad = (not xf32) and (not kmask) and X.shape[0] >= NB * BN
    _fa_blockmax_plain[(triton.cdiv(M, BM) * NB,)](q, X, out, M, N, NB, float(scale), X.stride(0), X.shape[1], D=D,
                                                   BK=BK, XF32=xf32, KMASK=kmask, SCALE1=float(scale) == 1.0,
                                                   XPAD=xpad, BN=BN, BM=BM, **c)
    return out


from ._tlock import serialise as _serialise  # noqa: E402  (thread-safe launches, see _tlock.py)
_serialise(globals())
