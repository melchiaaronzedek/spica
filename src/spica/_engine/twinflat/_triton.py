"""Triton kernels: low-precision GEMM fused with a per-row threshold filter, and GEMM fused with block maxima.
Operands are fp16, bf16 or fp8-e4m3 (any dtype tl.dot accepts); accumulation in fp32; the score matrix is never
written to memory. Q is (M x D) row-major, X is (N x D) row-major (so each X tile is K-contiguous). 1-D launch grid (no 65,535 limit on
the index dimension), query tiles fastest so each index tile is reused from L2 by all query tiles."""
import torch
import triton
import triton.language as tl

_CONFIGS = [
    triton.Config({"BM": 128, "BN": 128}, num_warps=4, num_stages=4),
    triton.Config({"BM": 128, "BN": 256}, num_warps=8, num_stages=3),
    triton.Config({"BM": 256, "BN": 128}, num_warps=8, num_stages=3),
    triton.Config({"BM": 64, "BN": 256}, num_warps=4, num_stages=4),
]


# warp-aggregated compaction (C5), one register slot of the tile per asm invocation: vote.ballot over the warp's 32
# lanes; the lowest hitting lane reserves popc(ballot) slots with ONE relaxed 64-bit atomic; the base is broadcast by
# shfl; each hitting lane writes (row, col) at base + popc(ballot & lanemask_lt) if that is < cap. The stores are
# inside the asm on purpose: Triton re-materialises an asm result consumed in several layouts (an earlier version
# that returned the slot ran the atomic 4 times per slot). The asm returns a dummy 0. All 32 lanes of a warp run it
# (straight-line code, no divergence inside the tile epilogue).
_WARP_ASM = tl.constexpr("""
{
.reg .pred p, ld, w;
.reg .b32 m, lt, rk, c, lane, ldr, lo, hi;
.reg .b64 base, inc, a;
setp.ne.s32 p, $1, 0;
vote.sync.ballot.b32 m, p, -1;
mov.u32 lane, %laneid;
neg.s32 ldr, m;
and.b32 ldr, ldr, m;
bfind.u32 ldr, ldr;
setp.eq.u32 ld, lane, ldr;
popc.b32 c, m;
cvt.u64.u32 inc, c;
mov.b64 base, 0;
@ld atom.global.relaxed.gpu.add.u64 base, [$4], inc;
mov.b64 {lo, hi}, base;
and.b32 ldr, ldr, 31;
shfl.sync.idx.b32 lo, lo, ldr, 31, -1;
shfl.sync.idx.b32 hi, hi, ldr, 31, -1;
mov.b64 base, {lo, hi};
mov.u32 lt, %lanemask_lt;
and.b32 rk, m, lt;
popc.b32 rk, rk;
cvt.u64.u32 inc, rk;
add.u64 base, base, inc;
setp.lt.u64 w, base, $7;
and.pred w, w, p;
shl.b64 a, base, 2;
add.u64 a, a, $5;
@w st.global.u32 [a], $2;
shl.b64 a, base, 2;
add.u64 a, a, $6;
@w st.global.u32 [a], $3;
mov.u32 $0, 0;
}
""")


@triton.autotune(configs=_CONFIGS, key=["D", "BK", "XF32", "TILE_ATOMIC", "KMASK", "COMPACT"], reset_to_zero=["CNT"])
@triton.jit
def _gemm_rowthr(Q, X, THR, R, C, CNT, M, N, cap, scale, SX, DX,
                 D: tl.constexpr, BK: tl.constexpr, FP8: tl.constexpr, XF32: tl.constexpr, TILE_ATOMIC: tl.constexpr,
                 KMASK: tl.constexpr, COMPACT: tl.constexpr, RMAX: tl.constexpr, NSH: tl.constexpr, BM: tl.constexpr,
                 BN: tl.constexpr):
    """emit (row, col) of every pair with scale * <q_row, x_col> >= THR[row]. Slots in R, C are in no particular
    order (the caller sorts). COMPACT: 0 = the released code (TILE_ATOMIC selects one acq_rel atomic per hit or
    one per tile + in-tile prefix sum); 2 = one relaxed atomic per hit; 3 = row rounds (each round takes the largest
    remaining hit column of every row of the tile: one relaxed atomic per round, prefix sum over BM rows; tiles with
    more than RMAX hits in one row use per-hit relaxed atomics); 4 = warp ballot (see _WARP_ASM); 5 = warp ballot
    into NSH counter shards (tile pid % NSH owns counter CNT[shard] and output region [shard * cap/NSH, ...)), so
    concurrent warps rarely hit the same counter address; the caller gathers the NSH regions"""
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    pid_m = pid % num_m
    pid_n = pid // num_m
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, D, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(Q + rm.to(tl.int64)[:, None] * D + rk[None, :], mask=rm[:, None] < M, other=0.0)
        if KMASK:                                  # fp32 source with d < D: mask the padded k range
            b = tl.load(X + rn.to(tl.int64)[None, :] * SX + rk[:, None], mask=(rn[None, :] < N) & (rk[:, None] < DX),
                        other=0.0)
        else:                                      # padded low-precision copy: row mask only (as before)
            b = tl.load(X + rn.to(tl.int64)[None, :] * SX + rk[:, None], mask=rn[None, :] < N, other=0.0)
        if XF32:                                   # fp32 index tile rounded to fp16 in registers (no fp16 copy)
            b = b.to(tl.float16)
        if FP8:
            acc = tl.dot(a, b, acc, max_num_imprecise_acc=32)
        else:
            acc = tl.dot(a, b, acc)
    acc = acc * scale
    th = tl.load(THR + rm, mask=rm < M, other=float("inf"))
    hit = (acc >= th[:, None]) & (rm[:, None] < M) & (rn[None, :] < N)
    nhit = tl.sum(hit.to(tl.int32))
    if nhit > 0:
        if COMPACT == 0:
            if TILE_ATOMIC:
                # one atomic per tile: reserve nhit slots, place hits by an exclusive prefix sum inside the tile
                # (64-bit counter: a 32-bit one wraps past 2^32 hits and can come back as a plausible positive count)
                base = tl.atomic_add(CNT, nhit.to(tl.int64))
                h = tl.reshape(hit.to(tl.int64), (BM * BN,))
                pos = base + tl.cumsum(h, 0) - 1
                okf = (tl.reshape(hit, (BM * BN,))) & (pos < cap)
                rr = tl.reshape(rm[:, None] + tl.zeros((BM, BN), tl.int32), (BM * BN,))
                cc = tl.reshape(rn[None, :] + tl.zeros((BM, BN), tl.int32), (BM * BN,))
                tl.store(R + pos, rr, mask=okf)
                tl.store(C + pos, cc, mask=okf)
            else:
                pos = tl.atomic_add(CNT + tl.zeros((BM, BN), tl.int32), tl.full((BM, BN), 1, tl.int64), mask=hit)
                ok = hit & (pos >= 0) & (pos < cap)
                tl.store(R + pos, rm[:, None] + tl.zeros((BM, BN), tl.int32), mask=ok)
                tl.store(C + pos, rn[None, :] + tl.zeros((BM, BN), tl.int32), mask=ok)
        elif COMPACT == 2:
            pos = tl.atomic_add(CNT + tl.zeros((BM, BN), tl.int32), tl.full((BM, BN), 1, tl.int64), mask=hit,
                                sem="relaxed")
            ok = hit & (pos >= 0) & (pos < cap)
            tl.store(R + pos, rm[:, None] + tl.zeros((BM, BN), tl.int32), mask=ok)
            tl.store(C + pos, rn[None, :] + tl.zeros((BM, BN), tl.int32), mask=ok)
        elif COMPACT == 3:
            rowc = tl.sum(hit.to(tl.int32), axis=1)
            if tl.max(rowc, axis=0) > RMAX:          # dense tile: per-hit relaxed atomics
                pos = tl.atomic_add(CNT + tl.zeros((BM, BN), tl.int32), tl.full((BM, BN), 1, tl.int64), mask=hit,
                                    sem="relaxed")
                ok = hit & (pos >= 0) & (pos < cap)
                tl.store(R + pos, rm[:, None] + tl.zeros((BM, BN), tl.int32), mask=ok)
                tl.store(C + pos, rn[None, :] + tl.zeros((BM, BN), tl.int32), mask=ok)
            else:
                key = tl.where(hit, rn[None, :], -1)
                rem = nhit
                while rem > 0:
                    cmax = tl.max(key, axis=1)                    # largest remaining hit column per row (-1: none)
                    has = cmax >= 0
                    nr = tl.sum(has.to(tl.int32), axis=0)
                    base = tl.atomic_add(CNT, nr.to(tl.int64), sem="relaxed")
                    pos = base + tl.cumsum(has.to(tl.int64), 0) - 1
                    ok = has & (pos < cap)
                    tl.store(R + pos, rm, mask=ok)
                    tl.store(C + pos, cmax, mask=ok)
                    key = tl.where(key == cmax[:, None], -1, key)
                    rem -= nr
        else:
            z = tl.zeros((BM, BN), tl.int32)
            if COMPACT == 5:
                shard = pid % NSH
                caps = cap // NSH
                off = shard.to(tl.int64) * caps
                tl.inline_asm_elementwise(_WARP_ASM, "=r,r,r,r,l,l,l,l",
                                          [hit.to(tl.int32), rm[:, None] + z, rn[None, :] + z, CNT + shard + z,
                                           R + off + z, C + off + z, caps + z.to(tl.int64)],
                                          dtype=tl.int32, is_pure=False, pack=1)
            else:
                tl.inline_asm_elementwise(_WARP_ASM, "=r,r,r,r,l,l,l,l",
                                          [hit.to(tl.int32), rm[:, None] + z, rn[None, :] + z, CNT + z, R + z, C + z,
                                           cap + z.to(tl.int64)],
                                          dtype=tl.int32, is_pure=False, pack=1)


@triton.autotune(configs=[triton.Config({"BM": 128}, num_warps=8, num_stages=3),
                          triton.Config({"BM": 64}, num_warps=4, num_stages=4),
                          triton.Config({"BM": 128}, num_warps=4, num_stages=4)],
                 key=["N", "D", "BK", "BN", "XF32", "KMASK"])
@triton.jit
def _gemm_blockmax(Q, X, OUT, M, N, NB, scale, SX, DX,
                   D: tl.constexpr, BK: tl.constexpr, FP8: tl.constexpr, XF32: tl.constexpr, KMASK: tl.constexpr,
                   BN: tl.constexpr, BM: tl.constexpr):
    """OUT[row, j] = max over columns [j*BN, (j+1)*BN) of scale * <q_row, x_col>  (-inf past N)"""
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    pid_m = pid % num_m
    pid_n = pid // num_m
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, D, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(Q + rm.to(tl.int64)[:, None] * D + rk[None, :], mask=rm[:, None] < M, other=0.0)
        if KMASK:                                  # fp32 source with d < D: mask the padded k range
            b = tl.load(X + rn.to(tl.int64)[None, :] * SX + rk[:, None], mask=(rn[None, :] < N) & (rk[:, None] < DX),
                        other=0.0)
        else:                                      # padded low-precision copy: row mask only (as before)
            b = tl.load(X + rn.to(tl.int64)[None, :] * SX + rk[:, None], mask=rn[None, :] < N, other=0.0)
        if XF32:                                   # fp32 index tile rounded to fp16 in registers (no fp16 copy)
            b = b.to(tl.float16)
        if FP8:
            acc = tl.dot(a, b, acc, max_num_imprecise_acc=32)
        else:
            acc = tl.dot(a, b, acc)
    acc = tl.where(rn[None, :] < N, acc * scale, float("-inf"))
    mx = tl.max(acc, axis=1)
    tl.store(OUT + rm.to(tl.int64) * NB + pid_n, mx, mask=rm < M)


@triton.autotune(configs=_CONFIGS, key=["N", "D", "BK"], reset_to_zero=["CNT"])
@triton.jit
def _gemm_rowthr_i8(Q, X, THR, SQ, L1Q, SX, L1X, R, C, CNT, M, N, cap,
                    D: tl.constexpr, BK: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """int8 x int8 -> int32 (exact), dequantised s = sq_row * sx_col * acc; per-pair bound on |s - q.x|:
    0.5 (sx_col ||q_row||_1 + sq_row ||x^_col||_1) (symmetric round-to-nearest, both sides) plus 4 * 2^-24 |s|
    (int -> fp32 is exact for |acc| < 2^24, then two products and the sum below). Keep if s + bound >= THR[row]."""
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    pid_m = pid % num_m
    pid_n = pid // num_m
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for k0 in range(0, D, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(Q + rm.to(tl.int64)[:, None] * D + rk[None, :], mask=rm[:, None] < M, other=0)
        b = tl.load(X + rn.to(tl.int64)[None, :] * D + rk[:, None], mask=rn[None, :] < N, other=0)
        acc = tl.dot(a, b, acc)
    sq = tl.load(SQ + rm, mask=rm < M, other=0.0)
    l1q = tl.load(L1Q + rm, mask=rm < M, other=0.0)
    sx = tl.load(SX + rn, mask=rn < N, other=0.0)
    l1x = tl.load(L1X + rn, mask=rn < N, other=0.0)
    s = acc.to(tl.float32) * sq[:, None] * sx[None, :]
    bnd = 0.5 * (sx[None, :] * l1q[:, None] + sq[:, None] * l1x[None, :]) * 1.00001 + tl.abs(s) * 2.4e-7
    th = tl.load(THR + rm, mask=rm < M, other=float("inf"))
    hit = (s + bnd >= th[:, None]) & (rm[:, None] < M) & (rn[None, :] < N)
    if tl.sum(hit.to(tl.int32)) > 0:
        pos = tl.atomic_add(CNT + tl.zeros((BM, BN), tl.int32), tl.full((BM, BN), 1, tl.int64), mask=hit)
        ok = hit & (pos >= 0) & (pos < cap)
        tl.store(R + pos, rm[:, None] + tl.zeros((BM, BN), tl.int32), mask=ok)
        tl.store(C + pos, rn[None, :] + tl.zeros((BM, BN), tl.int32), mask=ok)


def _bk(D):
    return 64 if D % 64 == 0 else 32


TILE_ATOMIC = True         # one atomic per output tile + in-tile prefix sum instead of one atomic per hit
COMPACT = 0                # hit compaction of the fused threshold filter (see _gemm_rowthr): 0 released, 2 relaxed
                           # per-hit, 3 row rounds, 4 warp ballot
RMAX = 16                  # COMPACT 3: tiles with more hits than this in one row use per-hit relaxed atomics
_COMPACT_ID = {0: 0, 2: 2, 3: 3, 4: 4, 5: 5, "released": 0, "hit": 2, "rows": 3, "warp": 4, "warpsh": 5}
NSH = 256                  # COMPACT 5: counter shards
MAX_PAIRS = 1 << 30        # candidate pairs per call; beyond this the caller splits the batch


class CandidateOverflow(RuntimeError):
    pass


class RowThreshold:
    """reusable output buffers for _gemm_rowthr"""

    def __init__(self, dev, cap=1 << 22):
        self.dev = dev
        self.cap = cap
        self._alloc()
        self.cnt = torch.zeros(1024, dtype=torch.int64, device=dev)

    def _alloc(self):
        self.R = torch.empty(self.cap, dtype=torch.int32, device=self.dev)
        self.C = torch.empty(self.cap, dtype=torch.int32, device=self.dev)

    def __call__(self, q, X, N, thr_rows, scale=1.0, i8=None):
        """q: (M x D) low precision; X: (rows x D) same dtype, or fp32 (rows x d <= D), rounded to fp16 in-kernel.
        i8 = (sq, l1q, sx, l1x): int8 operands with the per-pair bound in the epilogue (see _gemm_rowthr_i8)"""
        M, D = q.shape
        fp8 = q.dtype == torch.float8_e4m3fn
        xf32 = X.dtype == torch.float32
        while True:
            self.cnt.zero_()
            grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)  # noqa: E731
            if i8 is not None:
                sq, l1q, sx, l1x = i8
                _gemm_rowthr_i8[grid](q, X, thr_rows, sq, l1q, sx, l1x, self.R, self.C, self.cnt, M, N, self.cap,
                                      D=D, BK=_bk(D))
            else:
                cid = _COMPACT_ID[COMPACT]
                nsh = NSH if cid == 5 else 1
                _gemm_rowthr[grid](q, X, thr_rows, self.R, self.C, self.cnt, M, N, self.cap, float(scale),
                                   X.stride(0), X.shape[1], D=D, BK=_bk(D), FP8=fp8, XF32=xf32,
                                   TILE_ATOMIC=TILE_ATOMIC, KMASK=X.shape[1] < D,
                                   COMPACT=cid, RMAX=RMAX, NSH=nsh)
                if nsh > 1:
                    ns = self.cnt[:nsh]
                    caps = self.cap // nsh
                    n = int(ns.sum())
                    nmax = int(ns.max())
                    if n < 0 or n > MAX_PAIRS:
                        raise CandidateOverflow(f"{n} candidate pairs")
                    if nmax <= caps:
                        start = torch.arange(nsh, device=self.dev, dtype=torch.int64) * caps
                        first = torch.cumsum(ns, 0) - ns                 # exclusive prefix: output position
                        rep = torch.repeat_interleave(torch.arange(nsh, device=self.dev), ns, output_size=n)
                        idx = start[rep] + (torch.arange(n, device=self.dev) - first[rep])
                        return self.R[idx].long(), self.C[idx].long()
                    self.cap = nsh * (int(nmax * 1.3) + 1024)          # grow (per shard) and redo this batch
                    self._alloc()
                    continue
            n = int(self.cnt[0].item())
            if n < 0 or n > MAX_PAIRS:
                raise CandidateOverflow(f"{n} candidate pairs")
            if n <= self.cap:
                return self.R[:n].long(), self.C[:n].long()
            self.cap = int(n * 1.3) + 1024              # grow and redo this batch
            self._alloc()


def block_max(q, X, N, BN, scale=1.0):
    """(M x ceil(N/BN)) fp32 block maxima"""
    M, D = q.shape
    NB = triton.cdiv(N, BN)
    out = torch.empty((M, NB), dtype=torch.float32, device=q.device)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * NB,)  # noqa: E731
    _gemm_blockmax[grid](q, X, out, M, N, NB, float(scale), X.stride(0), X.shape[1], D=D, BK=_bk(D),
                         FP8=q.dtype == torch.float8_e4m3fn, XF32=X.dtype == torch.float32, KMASK=X.shape[1] < D, BN=BN)
    return out


@triton.jit
def _rescore_fma(Q, X, R, C, OUT, P, D: tl.constexpr, BLOCK: tl.constexpr):
    """OUT[p] = the sequential fp32 FMA chain acc = fma(q[R[p], k], x[C[p], k], acc), k = 0..D-1, acc = 0 --
    the exact operation order of a cuBLAS FFMA SGEMM kernel without split-K (checked by calibrate())"""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < P
    r = tl.load(R + offs, mask=m, other=0).to(tl.int64) * D
    c = tl.load(C + offs, mask=m, other=0).to(tl.int64) * D
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in range(D):
        acc = tl.fma(tl.load(Q + r + k, mask=m, other=0.0), tl.load(X + c + k, mask=m, other=0.0), acc)
    tl.store(OUT + offs, acc, mask=m)


def rescore_fma(q32, X32, r, c, block=128):
    """fp32 scores of pairs (r, c) by the sequential FMA chain; q32 (B x d), X32 (N x d) contiguous fp32"""
    P = len(r)
    out = torch.empty(P, dtype=torch.float32, device=q32.device)
    if P:
        _rescore_fma[(triton.cdiv(P, block),)](q32, X32, r, c, out, P, D=q32.shape[1], BLOCK=block)
    return out


from ._tlock import serialise as _serialise  # noqa: E402  (thread-safe launches, see _tlock.py)
_serialise(globals())
