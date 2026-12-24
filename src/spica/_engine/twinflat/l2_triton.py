"""Triton kernels of TwinFlat L2 (imported only when Triton has a GPU driver): g^ = fl(Xn + (-2) v) fused with block
minima / a per-row threshold filter. v = fp16 x fp16 -> fp32 tensor-core dot."""
import sys

import torch
import triton
import triton.language as tl

_tf = sys.modules[__package__]


# ── Triton kernels: g^ = fl(Xn + (-2) v) fused with block minima / a per-row threshold ───────────────────────────
_CONFIGS = [
    triton.Config({"BM": 128, "BN": 128}, num_warps=4, num_stages=4),
    triton.Config({"BM": 128, "BN": 256}, num_warps=8, num_stages=3),
    triton.Config({"BM": 256, "BN": 128}, num_warps=8, num_stages=3),
    triton.Config({"BM": 64, "BN": 256}, num_warps=4, num_stages=4),
]


@triton.autotune(configs=_CONFIGS, key=["N", "D", "BK", "XF32", "TILE_ATOMIC"], reset_to_zero=["CNT"])
@triton.jit
def _l2_rowthr(Q, X, XN, THR, R, C, CNT, M, N, cap, SX, DX,
               D: tl.constexpr, BK: tl.constexpr, XF32: tl.constexpr, TILE_ATOMIC: tl.constexpr, BM: tl.constexpr,
               BN: tl.constexpr):
    """emit (row, col) of every pair with g^ = fl(xn[col] + (-2) <q_row, x_col>) <= THR[row]"""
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
        b = tl.load(X + rn.to(tl.int64)[None, :] * SX + rk[:, None], mask=(rn[None, :] < N) & (rk[:, None] < DX),
                    other=0.0)
        if XF32:
            b = b.to(tl.float16)
        acc = tl.dot(a, b, acc)
    xn = tl.load(XN + rn, mask=rn < N, other=0.0)
    g = xn[None, :] + acc * -2.0
    th = tl.load(THR + rm, mask=rm < M, other=float("-inf"))
    hit = (g <= th[:, None]) & (rm[:, None] < M) & (rn[None, :] < N)
    nhit = tl.sum(hit.to(tl.int32))
    if nhit > 0 and not TILE_ATOMIC:              # sparse hits: one atomic per hit
        pos = tl.atomic_add(CNT + tl.zeros((BM, BN), tl.int32), tl.full((BM, BN), 1, tl.int64), mask=hit)
        ok = hit & (pos >= 0) & (pos < cap)
        tl.store(R + pos, rm[:, None] + tl.zeros((BM, BN), tl.int32), mask=ok)
        tl.store(C + pos, rn[None, :] + tl.zeros((BM, BN), tl.int32), mask=ok)
    if nhit > 0 and TILE_ATOMIC:                  # dense hits: one atomic per tile + in-tile prefix sum
        base = tl.atomic_add(CNT, nhit.to(tl.int64))
        h = tl.reshape(hit.to(tl.int64), (BM * BN,))
        pos = base + tl.cumsum(h, 0) - 1
        okf = (tl.reshape(hit, (BM * BN,))) & (pos < cap)
        rr = tl.reshape(rm[:, None] + tl.zeros((BM, BN), tl.int32), (BM * BN,))
        cc = tl.reshape(rn[None, :] + tl.zeros((BM, BN), tl.int32), (BM * BN,))
        tl.store(R + pos, rr, mask=okf)
        tl.store(C + pos, cc, mask=okf)


@triton.autotune(configs=_CONFIGS, key=["N", "D", "BK", "XF32"], reset_to_zero=["CNT"])
@triton.jit
def _l2_rowthr_rows(Q, X, XN, THR, C, CNT, M, N, capr, SX, DX,
                    D: tl.constexpr, BK: tl.constexpr, XF32: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """as _l2_rowthr, but every query row has its own counter CNT[row] and slots C[row * capr + j]: the atomics of
    different rows go to different addresses (one global counter serialises ~10^6 hits)"""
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
        b = tl.load(X + rn.to(tl.int64)[None, :] * SX + rk[:, None], mask=(rn[None, :] < N) & (rk[:, None] < DX),
                    other=0.0)
        if XF32:
            b = b.to(tl.float16)
        acc = tl.dot(a, b, acc)
    xn = tl.load(XN + rn, mask=rn < N, other=0.0)
    g = xn[None, :] + acc * -2.0
    th = tl.load(THR + rm, mask=rm < M, other=float("-inf"))
    hit = (g <= th[:, None]) & (rm[:, None] < M) & (rn[None, :] < N)
    if tl.sum(hit.to(tl.int32)) > 0:
        pos = tl.atomic_add(CNT + rm[:, None] + tl.zeros((BM, BN), tl.int32), tl.full((BM, BN), 1, tl.int32),
                            mask=hit)
        ok = hit & (pos >= 0) & (pos < capr)
        tl.store(C + rm.to(tl.int64)[:, None] * capr + pos, rn[None, :] + tl.zeros((BM, BN), tl.int32), mask=ok)


@triton.autotune(configs=[triton.Config({"BM": 128}, num_warps=8, num_stages=3),
                          triton.Config({"BM": 64}, num_warps=4, num_stages=4),
                          triton.Config({"BM": 128}, num_warps=4, num_stages=4)],
                 key=["N", "D", "BK", "BN", "XF32"])
@triton.jit
def _l2_blockmin(Q, X, XN, OUT, M, N, NB, SX, DX,
                 D: tl.constexpr, BK: tl.constexpr, XF32: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr):
    """OUT[row, j] = min over columns [j*BN, (j+1)*BN) of g^ (+inf past N)"""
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
        b = tl.load(X + rn.to(tl.int64)[None, :] * SX + rk[:, None], mask=(rn[None, :] < N) & (rk[:, None] < DX),
                    other=0.0)
        if XF32:
            b = b.to(tl.float16)
        acc = tl.dot(a, b, acc)
    xn = tl.load(XN + rn, mask=rn < N, other=0.0)
    g = tl.where(rn[None, :] < N, xn[None, :] + acc * -2.0, float("inf"))
    mn = tl.min(g, axis=1)
    tl.store(OUT + rm.to(tl.int64) * NB + pid_n, mn, mask=rm < M)


def _bk(D):
    return 64 if D % 64 == 0 else 32


@triton.autotune(configs=[triton.Config({}, num_warps=4, num_stages=3), triton.Config({}, num_warps=8, num_stages=3)],
                 key=["D", "BK", "XF32", "BN", "GR"], reset_to_zero=["CNT"])
@triton.jit
def _l2_sparse(Q, X, XN, THR, PR, WJ, WS, WC, C, CNT, N, capr, SX, DX,
               D: tl.constexpr, BK: tl.constexpr, XF32: tl.constexpr, BN: tl.constexpr, GR: tl.constexpr):
    """second pass over the active (row, column block) pairs only: work item w = up to GR rows PR[WS[w] + i]
    (i < WC[w]) against column block WJ[w] (BN columns); emits (row, col) with g^ <= THR[row] into per-row slots"""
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
        b = tl.load(X + rn.to(tl.int64)[None, :] * SX + rk[:, None], mask=(rn[None, :] < N) & (rk[:, None] < DX),
                    other=0.0)
        if XF32:
            b = b.to(tl.float16)
        acc = tl.dot(a, b, acc)
    xn = tl.load(XN + rn, mask=rn < N, other=0.0)
    g = xn[None, :] + acc * -2.0
    th = tl.load(THR + rr, mask=mrow, other=float("-inf"))
    hit = (g <= th[:, None]) & mrow[:, None] & (rn[None, :] < N)
    if tl.sum(hit.to(tl.int32)) > 0:
        pos = tl.atomic_add(CNT + rr[:, None] + tl.zeros((GR, BN), tl.int32), tl.full((GR, BN), 1, tl.int32),
                            mask=hit)
        ok = hit & (pos >= 0) & (pos < capr)
        tl.store(C + rr.to(tl.int64)[:, None] * capr + pos, rn[None, :] + tl.zeros((GR, BN), tl.int32), mask=ok)


SPARSE_GR = 32


def sparse_pairs(rt, q16, X, xn, N, thr, blk, BN):
    """candidates from the active blocks: blk (M x ceil(N/BN)) block minima of g^, thr (M,) fp32. Uses the per-row
    slot buffers of rt (a _RowThrL2)."""
    M, D = q16.shape
    dev = q16.device
    ar, aj = torch.nonzero(blk <= thr[:, None], as_tuple=True)
    if len(ar) == 0:
        e = torch.zeros(0, dtype=torch.long, device=dev)
        return e, e
    o = torch.argsort(aj * M + ar)
    ar, aj = ar[o].to(torch.int32).contiguous(), aj[o]
    GR = SPARSE_GR
    # group the rows of every block into work items of <= GR rows
    nb = blk.shape[1]
    cnt_j = torch.bincount(aj, minlength=nb)
    start_j = torch.cumsum(cnt_j, 0) - cnt_j
    pos = torch.arange(len(aj), device=dev) - start_j[aj]
    head = (pos % GR) == 0
    WS = torch.nonzero(head).flatten()
    WJ = aj[WS].to(torch.int32).contiguous()
    WC = torch.minimum(cnt_j[aj[WS]] - pos[WS], torch.full_like(WS, GR)).to(torch.int32).contiguous()
    WS = WS.to(torch.int32).contiguous()
    while True:
        if rt.Cr is None or rt.Cr.numel() < M * rt.capr:
            rt.Cr = None
            rt.Cr = torch.empty(M * rt.capr, dtype=torch.int32, device=dev)
        cnt = torch.zeros(M, dtype=torch.int32, device=dev)
        _l2_sparse[(len(WS),)](q16, X, xn, thr, ar, WJ, WS, WC, rt.Cr, cnt, N, rt.capr, X.stride(0), X.shape[1],
                               D=D, BK=_bk(D), XF32=X.dtype == torch.float32, BN=BN, GR=GR)
        mx = int(cnt.max())
        tot = int(cnt.sum(dtype=torch.int64))
        if mx < 0 or tot > _tf._tk.MAX_PAIRS or M * max(rt.capr, mx) > 4 * _tf._tk.MAX_PAIRS:
            raise _tf.CandidateOverflow(f"{tot} candidate pairs (max {mx} in a row)")
        if mx <= rt.capr:
            C2 = rt.Cr[:M * rt.capr].view(M, rt.capr)
            r, jj = torch.nonzero(torch.arange(rt.capr, device=dev)[None, :] < cnt[:, None], as_tuple=True)
            return r, C2[r, jj].long()
        rt.capr = 1 << (int(mx * 1.25) + 64).bit_length()


class _RowThrL2:
    """candidate pairs (row, col) with g^ <= thr[row]; per-row slots (default) or one shared list (L2_TILE_ATOMIC
    set to "global")"""

    def __init__(self, dev, cap=1 << 22):
        self.dev, self.cap = dev, cap
        self.R = self.C = None
        self.cnt = torch.zeros(1, dtype=torch.int64, device=dev)
        self.capr = 256
        self.Cr = None

    def __call__(self, q16, X, xn, N, thr):
        if _tf.L2_TILE_ATOMIC in (True, False):
            return self._global(q16, X, xn, N, thr)
        M, D = q16.shape
        while True:
            if self.Cr is None or self.Cr.numel() < M * self.capr:
                self.Cr = None
                self.Cr = torch.empty(M * self.capr, dtype=torch.int32, device=self.dev)
            cnt = torch.zeros(M, dtype=torch.int32, device=self.dev)
            grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)  # noqa: E731
            _l2_rowthr_rows[grid](q16, X, xn, thr, self.Cr, cnt, M, N, self.capr, X.stride(0), X.shape[1],
                                  D=D, BK=_bk(D), XF32=X.dtype == torch.float32)
            mx = int(cnt.max()) if M else 0
            tot = int(cnt.sum(dtype=torch.int64)) if M else 0
            if mx < 0 or tot > _tf._tk.MAX_PAIRS or M * max(self.capr, mx) > 4 * _tf._tk.MAX_PAIRS:
                raise _tf.CandidateOverflow(f"{tot} candidate pairs (max {mx} in a row)")
            if mx <= self.capr:
                C2 = self.Cr[:M * self.capr].view(M, self.capr)
                r, j = torch.nonzero(torch.arange(self.capr, device=self.dev)[None, :] < cnt[:, None], as_tuple=True)
                return r, C2[r, j].long()
            self.capr = 1 << (int(mx * 1.25) + 64).bit_length()      # grow and redo this batch

    def _global(self, q16, X, xn, N, thr):
        M, D = q16.shape
        if self.R is None:
            self.R = torch.empty(self.cap, dtype=torch.int32, device=self.dev)
            self.C = torch.empty(self.cap, dtype=torch.int32, device=self.dev)
        while True:
            self.cnt.zero_()
            grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)  # noqa: E731
            _l2_rowthr[grid](q16, X, xn, thr, self.R, self.C, self.cnt, M, N, self.cap, X.stride(0), X.shape[1],
                             D=D, BK=_bk(D), XF32=X.dtype == torch.float32, TILE_ATOMIC=bool(_tf.L2_TILE_ATOMIC))
            n = int(self.cnt.item())
            if n < 0 or n > _tf._tk.MAX_PAIRS:
                raise _tf.CandidateOverflow(f"{n} candidate pairs")
            if n <= self.cap:
                return self.R[:n].long(), self.C[:n].long()
            self.cap = int(n * 1.3) + 1024
            self.R = torch.empty(self.cap, dtype=torch.int32, device=self.dev)
            self.C = torch.empty(self.cap, dtype=torch.int32, device=self.dev)


def block_min(q16, X, xn, N, BN):
    M, D = q16.shape
    NB = triton.cdiv(N, BN)
    out = torch.empty((M, NB), dtype=torch.float32, device=q16.device)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * NB,)  # noqa: E731
    _l2_blockmin[grid](q16, X, xn, out, M, N, NB, X.stride(0), X.shape[1], D=D, BK=_bk(D),
                       XF32=X.dtype == torch.float32, BN=BN)
    return out




from ._tlock import serialise as _serialise  # noqa: E402  (thread-safe launches, see _tlock.py)
_serialise(globals())
