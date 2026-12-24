"""extensions (canonical contract only; nothing here is imported by the search paths).

  * screens   certified low-precision screens: fp8 (E4M3), int8, bf16, fp16, TF32 (Lemma S, CHANGES_r10.md)
  * search    certified_topk(): screen -> certified two-pass filter -> exact re-score in the reference precision
              (fp32 reference: RN32 canonical values via canonical.canonical_values; fp64 reference: Dot2 re-score,
              RN64 certificate (Lemma D2), exact integer escalation)
  * range     range_search(): all columns with canonical value >= r (inner product), (D desc, id asc) per row
  * oracles   cpu_oracle_topk / cpu_oracle_range: numpy fp64 filter + exact integer values (independent of the GPU code)
  * Segments  append-only index: segment searches merged in canonical order (Lemma M); an append rebuilds only the
              tail segment
Contracts (inner product; X, Q finite):
  fp32 reference: D[i,r] = RN32(q_i . x_I[i,r]) (exact real product rounded once; zero written +0), order (D desc, id asc)
  fp64 reference: D[i,r] = RN64(q_i . x_I[i,r]), same order. Inputs fp64.
"""
import math
import time
from fractions import Fraction

import numpy as np
import torch
import triton
import triton.language as tl

from . import canonical as _cn

U24 = 2.0 ** -24
U53 = 2.0 ** -53
SAFE = 1.0 + 2.0 ** -20          # multiplicative safety on every computed bound constant
UP64 = 1.0 + 2.0 ** -50


def gamma(n, u):
    return n * u / (1.0 - n * u)


# ── screen precisions ────────────────────────────────────────────────────────────────────────────────────────────────
# u: relative rounding of an entry (truncation allowed), eta: absolute error (subnormal flush allowed) in the scaled
# units, emax: entries are scaled by a power of two per row so that max |entry| < 2^emax, acc: unit of the
# accumulation (Assumption S: |fl(qh . xh) - qh . xh| <= gamma_d(acc) ||qh|| ||xh||, probed by probe_screen()).
PREC = {
    "tf32": dict(u=2.0 ** -10, eta=2.0 ** -126, emax=30, acc=2.0 ** -23),
    "bf16": dict(u=2.0 ** -7, eta=2.0 ** -126, emax=30, acc=2.0 ** -23),
    "fp16": dict(u=2.0 ** -10, eta=2.0 ** -14, emax=15, acc=2.0 ** -23),
    "fp8": dict(u=2.0 ** -3, eta=2.0 ** -6, emax=8, acc=2.0 ** -13),
    "int8": dict(u=0.0, eta=None, emax=None, acc=None),      # per-row affine scale, exact int32 sums (see quantize)
    "fp32": dict(u=0.0, eta=0.0, emax=None, acc=2.0 ** -23),  # plain fp32 GEMM (no tensor cores): the fp32 screen
    "fp64": dict(u=0.0, eta=0.0, emax=None, acc=2.0 ** -52),  # DGEMM screen (fp64 reference only)
}


SCREEN_LO, SCREEN_HI = 2.0 ** -40, 2.0 ** 40


QCHUNK_BYTES = 1 << 30     # fp64 working set of one row chunk (Screen._quant, norms, domain checks)
QCHUNK_MIN_ROWS = 4096     # no chunk shorter than this (a short tail joins the chunk before it)


def _row_chunks(n, d):
    """row ranges [(a, b)] covering 0..n whose fp64 copy stays near QCHUNK_BYTES"""
    step = max(QCHUNK_MIN_ROWS, QCHUNK_BYTES // (8 * max(int(d), 1)))
    b = list(range(0, n, step)) + [n]
    if len(b) > 2 and b[-1] - b[-2] < QCHUNK_MIN_ROWS:
        del b[-2]
    return [(b[i], b[i + 1]) for i in range(len(b) - 1)]


def _norm64(A):
    """per-row fp64 2-norms of A, the values of A.double().norm(dim=1), computed in row chunks"""
    ch = _row_chunks(A.shape[0], A.shape[1])
    if len(ch) <= 1:
        return A.double().norm(dim=1)
    return torch.cat([A[a:b].double().norm(dim=1) for a, b in ch])


def check_screen_domain(A):
    """Lemma S domain for the low-precision screens: finite; every nonzero row's max |entry| in [2^-40, 2^40]"""
    ch = _row_chunks(A.shape[0], A.shape[1])
    if len(ch) <= 1:
        fin = bool(torch.isfinite(A).all())
        m = A.abs().amax(dim=1).double()
    else:                                    # the same tests in row chunks
        fin = all(bool(torch.isfinite(A[a:b]).all()) for a, b in ch)
        m = torch.cat([A[a:b].abs().amax(dim=1) for a, b in ch]).double()
    if not fin:
        raise ValueError("screen domain: non-finite entries")
    nz = m[m > 0]
    if len(nz) and (float(nz.min()) < SCREEN_LO or float(nz.max()) >= SCREEN_HI):
        raise ValueError(f"screen domain: row max |entry| in [{float(nz.min()):.3g}, {float(nz.max()):.3g}], "
                         "outside [2^-40, 2^40): use the fp64 screen")


def _pow2_exp(a, emax):
    """per-row integer e with max |a_row| * 2^e < 2^emax (zero rows: e = 0)"""
    m = a.abs().amax(dim=1).double()
    e = torch.zeros(len(a), dtype=torch.float64, device=a.device)
    nz = m > 0
    _, kexp = torch.frexp(m[nz])
    e[nz] = (emax - kexp).double()
    return e


@triton.jit
def _screen_mm(A, B, SA, SB, OUT, M, N, KP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
               PREC: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    if PREC == 4:
        acc = tl.zeros([BM, BN], dtype=tl.int32)
    else:
        acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, KP, BK):
        a = tl.load(A + rm[:, None].to(tl.int64) * KP + (k0 + rk)[None, :], mask=rm[:, None] < M, other=0)
        b = tl.load(B + rn[:, None].to(tl.int64) * KP + (k0 + rk)[None, :], mask=rn[:, None] < N, other=0)
        if PREC == 3:                       # fp8 operands arrive as uint8 bit patterns
            a = a.to(tl.float8e4nv, bitcast=True)
            b = b.to(tl.float8e4nv, bitcast=True)
        if PREC == 0:
            acc += tl.dot(a, tl.trans(b), input_precision="tf32")
        elif PREC == 5:
            acc += tl.dot(a, tl.trans(b), input_precision="ieee")
        else:
            acc += tl.dot(a, tl.trans(b))
    sa = tl.load(SA + rm, mask=rm < M, other=1.0)
    sb = tl.load(SB + rn, mask=rn < N, other=1.0)
    out = (acc.to(tl.float32) * sa[:, None]) * sb[None, :]
    tl.store(OUT + rm[:, None].to(tl.int64) * N + rn[None, :], out, mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _tile(A, B, SA, SB, M, N, pid_m, pid_n, KP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
          PREC: tl.constexpr):
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    if PREC == 4:
        acc = tl.zeros([BM, BN], dtype=tl.int32)
    else:
        acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, KP, BK):
        a = tl.load(A + rm[:, None].to(tl.int64) * KP + (k0 + rk)[None, :], mask=rm[:, None] < M, other=0)
        b = tl.load(B + rn[:, None].to(tl.int64) * KP + (k0 + rk)[None, :], mask=rn[:, None] < N, other=0)
        if PREC == 3:
            a = a.to(tl.float8e4nv, bitcast=True)
            b = b.to(tl.float8e4nv, bitcast=True)
        if PREC == 0:
            acc += tl.dot(a, tl.trans(b), input_precision="tf32")
        elif PREC == 5:
            acc += tl.dot(a, tl.trans(b), input_precision="ieee")
        else:
            acc += tl.dot(a, tl.trans(b))
    sa = tl.load(SA + rm, mask=rm < M, other=1.0)
    sb = tl.load(SB + rn, mask=rn < N, other=1.0)
    return (acc.to(tl.float32) * sa[:, None]) * sb[None, :], rm, rn


@triton.jit
def _screen_pass1(A, B, SA, SB, EQ, QN, GQ, XHN, EX, BLK, M, N, NB, KP: tl.constexpr, BM: tl.constexpr,
                  BN: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr):
    """BLK[i, j-block] = max over the block's columns of (sh - E) (fp32; the caller subtracts tau)"""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    s, rm, rn = _tile(A, B, SA, SB, M, N, pid_m, pid_n, KP, BM, BN, BK, PREC)
    eq = tl.load(EQ + rm, mask=rm < M, other=0.0)
    qn = tl.load(QN + rm, mask=rm < M, other=0.0)
    gq = tl.load(GQ + rm, mask=rm < M, other=0.0)
    xh = tl.load(XHN + rn, mask=rn < N, other=0.0)
    ex = tl.load(EX + rn, mask=rn < N, other=0.0)
    e = (eq[:, None] + gq[:, None]) * xh[None, :] + qn[:, None] * ex[None, :]
    l = tl.where(rn[None, :] < N, s - e, float("-inf"))
    bm = tl.max(l, axis=1)
    tl.store(BLK + rm.to(tl.int64) * NB + pid_n, bm, mask=rm < M)


@triton.jit
def _screen_pass2(A, B, SA, SB, EQ, QN, GQ, XHN, EX, TAU, CUT, OR, OC, CNT, CAP, M, N, KP: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr):
    """append every (i, j) with sh + E + tau >= cut_i to (OR, OC) (compacted; CNT counts all, even past CAP)"""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    s, rm, rn = _tile(A, B, SA, SB, M, N, pid_m, pid_n, KP, BM, BN, BK, PREC)
    eq = tl.load(EQ + rm, mask=rm < M, other=0.0)
    qn = tl.load(QN + rm, mask=rm < M, other=0.0)
    gq = tl.load(GQ + rm, mask=rm < M, other=0.0)
    tau = tl.load(TAU + rm, mask=rm < M, other=0.0)
    cut = tl.load(CUT + rm, mask=rm < M, other=float("inf"))
    xh = tl.load(XHN + rn, mask=rn < N, other=0.0)
    ex = tl.load(EX + rn, mask=rn < N, other=0.0)
    e = (eq[:, None] + gq[:, None]) * xh[None, :] + qn[:, None] * ex[None, :]
    keep = ((s + e) + tau[:, None] >= cut[:, None]) & (rm[:, None] < M) & (rn[None, :] < N)
    k1 = tl.reshape(keep.to(tl.int32), [BM * BN])
    tot = tl.sum(k1, axis=0)
    if tot > 0:
        base = tl.atomic_add(CNT, tot.to(tl.int64))
        pos = base + tl.cumsum(k1, axis=0) - 1
        ri = tl.reshape(tl.broadcast_to(rm[:, None], [BM, BN]), [BM * BN])
        ci = tl.reshape(tl.broadcast_to(rn[None, :], [BM, BN]), [BM * BN])
        ok = (k1 > 0) & (pos < CAP)
        tl.store(OR + pos, ri, mask=ok)
        tl.store(OC + pos, ci, mask=ok)


_PCODE = {"tf32": 0, "bf16": 1, "fp16": 2, "fp8": 3, "int8": 4, "fp32": 5}


def screen_mm(Ah, Bh, sa, sb, prec):
    M, KP = Ah.shape
    N = Bh.shape[0]
    out = torch.empty(M, N, dtype=torch.float32, device=Ah.device)
    BM, BN = (128, 128)
    BK = 64 if prec in ("fp8", "int8") else 32
    if prec in ("tf32", "fp32"):
        BK = 32
    grid = (triton.cdiv(N, BN), triton.cdiv(M, BM))
    if prec == "fp8":
        Ah, Bh = Ah.view(torch.uint8), Bh.view(torch.uint8)
    _screen_mm[grid](Ah, Bh, sa, sb, out, M, N, KP=KP, BM=BM, BN=BN, BK=BK, PREC=_PCODE[prec],
                     num_warps=8, num_stages=3)
    return out


class Screen:
    """A database quantized for one screen precision. X: fp32 or fp64 CUDA tensor (N x d)."""

    def __init__(self, X, prec):
        if prec == "auto":                          # int8 screen for wide rows (Lemma S, int8 constants)
            prec = "int8" if X.shape[1] >= AUTO_INT8_D else "fp16"
        self.prec = prec
        self.p = PREC[prec]
        self.d = X.shape[1]
        self.KP = ((self.d + 63) // 64) * 64
        self.xn = _norm64(X) * UP64
        self.xmax = float(self.xn.max()) if len(X) else 0.0
        self.Xh, self.ex, self.xhn, self.sx = self._quant(X)

    def _pad(self, A):
        if A.shape[1] == self.KP:
            return A.contiguous()
        out = torch.zeros(A.shape[0], self.KP, dtype=A.dtype, device=A.device)
        out[:, :A.shape[1]] = A
        return out

    def _quant(self, A):
        """-> (quantized padded tensor, ||a - ah|| bound, ||ah|| bound, fp32 unscale factor per row).
        Screen domain (every screen except fp64): finite entries and every nonzero row's max |entry| in
        [2^-40, 2^40] (checked; outside it use the fp64 screen). fp64 sources are scaled by the row's power of two IN
        fp64 and then rounded to fp32: relative 2^-23 (rounding, truncation allowed) plus absolute 2^-126 per entry
        in the scaled units (fp32 underflow; no overflow since the scaled max is < 2^emax <= 2^30)."""
        pr = self.prec
        if pr == "fp64":
            an = A.double().norm(dim=1)
            return A.double().contiguous(), torch.zeros_like(an), an * UP64, None
        check_screen_domain(A)
        ch = _row_chunks(A.shape[0], A.shape[1])
        if len(ch) <= 1:
            Ah, err, xhn, sx = self._quant_rows(A)
            return self._pad(Ah), err, xhn, sx
        # row chunks written into the padded output (same values as _pad of the whole result)
        shared = pr == "fp32" and A.dtype == torch.float32 and A.shape[1] == self.KP
        out = A.contiguous() if shared else None      # as before: the fp32 source itself when no padding is needed
        errs, xhns, sxs = [], [], []
        for a, b in ch:
            Ah, err, xhn, sx = self._quant_rows(A[a:b])
            if out is None:
                out = torch.zeros(A.shape[0], self.KP, dtype=Ah.dtype, device=A.device)
            if not shared:
                out[a:b, :A.shape[1]] = Ah
            errs.append(err); xhns.append(xhn); sxs.append(sx)
            del Ah
        return out, torch.cat(errs), torch.cat(xhns), torch.cat(sxs)

    def _quant_rows(self, A):
        """_quant of a block of rows, unpadded: (quantized rows, error bound, norm bound, unscale factor)"""
        d = A.shape[1]
        pr = self.prec
        an = A.double().norm(dim=1)
        src64 = A.dtype == torch.float64
        u_src = 2.0 ** -23 if src64 else 0.0
        eta_src = 2.0 ** -126 if src64 else 0.0
        if pr == "fp32":
            A32 = A.float()                     # domain: no overflow; underflow below 2^-126 absolute
            err = (u_src * an + eta_src * math.sqrt(d)) * SAFE
            return A32, err, (an + err) * UP64, torch.ones(len(A), dtype=torch.float32, device=A.device)
        if pr == "int8":
            A32 = A.float()
            s = (A32.abs().amax(dim=1) / 127.0).clamp_min(2.0 ** -60)          # fp32 per-row scale (normal)
            c = torch.round(A32 / s[:, None]).clamp(-127, 127).to(torch.int8)
            err = (s.double() * (0.5 + 2.0 ** -17) * math.sqrt(d) + u_src * an + eta_src * math.sqrt(d)) * SAFE
            return c, err, (an + err) * UP64, s.float()
        p = self.p
        e = _pow2_exp(A, p["emax"])                                              # from the source (fp64 or fp32)
        As = (A.double() * torch.pow(2.0, e)[:, None]).float()                  # scale exactly in fp64, then round
        if pr == "tf32":
            Ah = As
        elif pr == "bf16":
            Ah = As.to(torch.bfloat16)
        elif pr == "fp16":
            Ah = As.to(torch.float16)
        elif pr == "fp8":
            Ah = As.to(torch.float8_e4m3fn)
        else:
            raise ValueError(pr)
        eta_r = (p["eta"] + eta_src) * torch.pow(2.0, -e)
        err = ((p["u"] + u_src) * an + eta_r * math.sqrt(d)) * SAFE
        return Ah, err, (an + err) * UP64, torch.pow(2.0, -e).float()

    def quant_q(self, Q):
        return self._quant(Q)

    def scores(self, Qh, qs, c0, c1):
        """fp32 screen scores (M x (c1 - c0)), unscaled"""
        if self.prec == "fp64":
            return Qh @ self.Xh[c0:c1].T
        return screen_mm(Qh, self.Xh[c0:c1], qs, self.sx[c0:c1], self.prec)

    def acc_unit(self):
        if self.prec == "int8":
            return 2.0 ** -21                      # exact int32 sums; fp32 conversion and two scale products
        if self.prec == "fp64":
            return gamma(self.d, U53)
        # fp32 accumulation (any order, truncation allowed) + the two exact power-of-two scalings + fp32 output
        return gamma(self.KP, self.p["acc"]) + 2.0 ** -22


AUTO_INT8_D = 1024         # Screen(X, "auto") uses int8 from this width (prof_range)
RANGE_P2_CFG = {"int8": (128, 64, 64, 4, 4), "fp8": (128, 64, 64, 4, 4)}   # (BM, BN, BK, warps, stages)
RANGE_P2_CFG_16 = (256, 128, 64, 8, 3)            # fp16 / bf16 / tf32 range pass 2 at d >= 512
MAX_PAIRS = 60_000_000      # candidate pairs per call beyond this: the screen is reported as too loose
TAU_ABS = 2.0 ** -100            # absolute slack for fp32 underflow of unscaled scores and bound arithmetic


# ── the certified filter ──────────────────────────────────────────────────────────────────────────────────────────────
def certified_candidates(scr, Q, k, chunk=1 << 20, ref="fp32", thr=None, st=None, fused=True):
    """Candidate pairs (r, c) for the canonical top-k (thr None) or range (thr = r) answer of Q.
    Lemma S: every column whose reference-rounded value can reach the answer is returned. fused: the bound is
    applied in the GEMM epilogue (pass 1: block maxima of sh - E; pass 2: compacted pairs), else torch ops."""
    if not fused or scr.prec == "fp64":
        return _candidates_torch(scr, Q, k, chunk, ref, thr, st)
    st = {} if st is None else st
    M, d = Q.shape
    N = scr.Xh.shape[0]
    dev = Q.device
    qn = Q.double().norm(dim=1) * UP64
    Qh, eq, qhn, qs = scr.quant_q(Q)
    if scr.prec == "fp8":
        Qh8 = Qh.view(torch.uint8); Xh8 = scr.Xh.view(torch.uint8)
    else:
        Qh8, Xh8 = Qh, scr.Xh
    g = scr.acc_unit() * SAFE
    u_ref = U24 if ref == "fp32" else U53
    tau = (2.0 ** -21) * (qhn * float(scr.xhn.max()) + qn * scr.xmax) + TAU_ABS
    eq32 = (eq * SAFE).float(); qn32 = (qn * SAFE).float(); gq32 = (g * qhn * SAFE).float(); tau32 = (tau * SAFE).float()
    xh32 = (scr.xhn * SAFE).float(); ex32 = (scr.ex * SAFE).float()
    BM, BN = 128, 128
    BK = 64 if scr.prec in ("fp8", "int8") else 32
    NB = triton.cdiv(N, BN)
    grid = (NB, triton.cdiv(M, BM))
    sync = torch.cuda.synchronize
    sync(); t0 = time.perf_counter()
    if thr is None:
        kk = min(k, N)
        blk = torch.empty(M, NB, dtype=torch.float32, device=dev)
        _screen_pass1[grid](Qh8, Xh8, qs, scr.sx, eq32, qn32, gq32, xh32, ex32, blk, M, N, NB, KP=scr.KP, BM=BM,
                            BN=BN, BK=BK, PREC=_PCODE[scr.prec], num_warps=8, num_stages=3)
        if NB >= kk:
            Lk = torch.topk(blk, kk, dim=1).values[:, -1].double()
        else:                                    # fewer blocks than K: use the column-level torch path
            return _candidates_torch(scr, Q, k, chunk, ref, thr, st)
        Lk = Lk - tau
        cut = Lk - (2 * u_ref * qn * scr.xmax + 2.0 ** -1070) * SAFE - tau
    else:
        cut = torch.full((M,), float(thr), dtype=torch.float64, device=dev) - \
            (2 * u_ref * abs(float(thr)) + 2.0 ** -1070) * SAFE - tau
    cut32 = _f32_down(cut)
    sync(); t1 = time.perf_counter()
    cap = MAX_PAIRS                                   # one fixed buffer: no second GEMM pass for a short buffer
    nw2, ns2 = 8, 3
    if thr is not None and d >= 512 and scr.prec in ("int8", "fp8", "fp16", "bf16"):   # tuned range pass 2 (same bound, same kept set)
        BM, BN, BK, nw2, ns2 = RANGE_P2_CFG.get(scr.prec, RANGE_P2_CFG_16)
        grid = (triton.cdiv(N, BN), triton.cdiv(M, BM))
    while True:
        cnt = torch.zeros(1, dtype=torch.int64, device=dev)   # int64 pair counter
        orr, occ = _pair_buffers(cap, dev)
        _screen_pass2[grid](Qh8, Xh8, qs, scr.sx, eq32, qn32, gq32, xh32, ex32, tau32, cut32, orr, occ, cnt, cap, M,
                            N, KP=scr.KP, BM=BM, BN=BN, BK=BK, PREC=_PCODE[scr.prec], num_warps=nw2, num_stages=ns2)
        n = int(cnt.item())
        if n > MAX_PAIRS:
            raise RuntimeError(f"screen admits {n} candidate pairs (> MAX_PAIRS {MAX_PAIRS}): too loose for this cell")
        if n <= cap:
            break
        if n > (1 << 31) - 1 or n * 8 > torch.cuda.mem_get_info()[0] // 2:
            raise RuntimeError(f"{n} candidate pairs: screen too loose for this cell")
        cap = int(n * 1.05) + 1024
        st["pass2_retries"] = st.get("pass2_retries", 0) + 1
    r = orr[:n].long(); c = occ[:n].long()
    sync(); t2 = time.perf_counter()
    st["t_pass1"] = st.get("t_pass1", 0.0) + (t1 - t0)
    st["t_pass2"] = st.get("t_pass2", 0.0) + (t2 - t1)
    st["survivors"] = st.get("survivors", 0) + n
    return r, c, qn


def _candidates_torch(scr, Q, k, chunk=1 << 20, ref="fp32", thr=None, st=None):
    """Candidate pairs (r, c) for the canonical top-k (thr None) or range (thr = r) answer of Q (fp32/fp64 CUDA).
    Lemma S: every column whose reference-rounded value can reach the answer is returned."""
    st = {} if st is None else st
    M, d = Q.shape
    N = scr.Xh.shape[0]
    dev = Q.device
    qn = Q.double().norm(dim=1) * UP64
    Qh, eq, qhn, qsx = scr.quant_q(Q)
    g = scr.acc_unit() * SAFE
    u_ref = U24 if ref == "fp32" else U53
    sync = torch.cuda.synchronize
    # per-pair bound E_ij = eq_i xhn_j + qn_i ex_j + g qhn_i xhn_j ; plus tau_i (fp32 rounding of S and of S +- E)
    tau = (2.0 ** -21) * (qhn * float(scr.xhn.max()) + qn * scr.xmax) + TAU_ABS
    eq32, qn32, qhn32, tau32 = eq.float() * SAFE, qn.float() * SAFE, (g * qhn).float() * SAFE, tau.float() * SAFE
    sync(); t0 = time.perf_counter()
    t_gemm = 0.0
    if thr is None:
        kk = min(k, N)
        tops = []
        for c0 in range(0, N, chunk):
            c1 = min(N, c0 + chunk)
            ta = time.perf_counter()
            S = scr.scores(Qh, qsx, c0, c1)
            sync(); t_gemm += time.perf_counter() - ta
            xhn, ex = scr.xhn[c0:c1].float() * SAFE, scr.ex[c0:c1].float() * SAFE
            E = eq32[:, None] * xhn[None, :] + qn32[:, None] * ex[None, :] + qhn32[:, None] * xhn[None, :]
            L = S - E
            tops.append(torch.topk(L, min(kk, c1 - c0), dim=1).values)
            del S, E, L
        T = torch.cat(tops, 1)
        Lk = torch.topk(T, kk, dim=1).values[:, -1].double() - tau.double()
        # rounding slack: RN(s_j) >= RN(v_K) needs s_j >= v_K - 2 u_ref |v_K| - tiny ; |v_K| <= qn_i xmax
        cut = Lk - (2 * u_ref * qn * scr.xmax + 2.0 ** -1070) * SAFE - tau.double()
    else:
        cut = torch.full((M,), float(thr), dtype=torch.float64, device=dev) - \
            (2 * u_ref * abs(float(thr)) + 2.0 ** -1070) * SAFE - tau.double()
    cut32 = _cn.f32_down(cut) if hasattr(_cn, "f32_down") else _f32_down(cut)
    sync(); t1 = time.perf_counter()
    rs, cs = [], []
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        ta = time.perf_counter()
        S = scr.scores(Qh, qsx, c0, c1)
        sync(); t_gemm += time.perf_counter() - ta
        xhn, ex = scr.xhn[c0:c1].float() * SAFE, scr.ex[c0:c1].float() * SAFE
        U = S + (eq32[:, None] * xhn[None, :] + qn32[:, None] * ex[None, :] + qhn32[:, None] * xhn[None, :]) + tau32[:, None]
        nz = torch.nonzero(U >= cut32[:, None])
        rs.append(nz[:, 0]); cs.append(nz[:, 1] + c0)
        del S, U
    r = torch.cat(rs); c = torch.cat(cs)
    sync(); t2 = time.perf_counter()
    st["t_pass1"] = st.get("t_pass1", 0.0) + (t1 - t0)
    st["t_pass2"] = st.get("t_pass2", 0.0) + (t2 - t1)
    st["t_gemm"] = st.get("t_gemm", 0.0) + t_gemm
    st["survivors"] = st.get("survivors", 0) + int(len(r))
    return r, c, qn


_BUF = {}


def _pair_buffers(cap, dev):
    key = (str(dev), cap)
    if key not in _BUF:
        _BUF.clear()
        _BUF[key] = (torch.empty(cap, dtype=torch.int32, device=dev), torch.empty(cap, dtype=torch.int32, device=dev))
    return _BUF[key]


def _f32_down(c64):
    c32 = c64.float()
    return torch.where(c32.double() > c64, torch.nextafter(c32, torch.full_like(c32, float("-inf"))), c32)


# ── fp64 reference: Dot2 re-score (Ogita, Rump, Oishi 2005) and the RN64 certificate ─────────────────────────────────
@triton.jit
def _dot2_kernel(Q, X, R, C, PH, PL, ABS, P, D: tl.constexpr, BP: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BP + tl.arange(0, BP)
    m = offs < P
    r = tl.load(R + offs, mask=m, other=0).to(tl.int64)
    c = tl.load(C + offs, mask=m, other=0).to(tl.int64)
    p = tl.zeros([BP], dtype=tl.float64)
    s = tl.zeros([BP], dtype=tl.float64)
    a = tl.zeros([BP], dtype=tl.float64)
    for kk in range(D):
        x = tl.load(Q + r * D + kk, mask=m, other=0.0)
        y = tl.load(X + c * D + kk, mask=m, other=0.0)
        h = x * y
        rr = tl.fma(x, y, -h)                    # TwoProduct: x y = h + rr exactly (no underflow: domain check)
        t = p + h                                # TwoSum(p, h)
        z = t - p
        q = (p - (t - z)) + (h - z)
        p = t
        s = s + (q + rr)
        a = a + tl.abs(h)
    tl.store(PH + offs, p, mask=m)
    tl.store(PL + offs, s, mask=m)
    tl.store(ABS + offs, a, mask=m)


def dot2_pairs(Q64, X64, r, c, BP=128):
    P = len(r)
    ph = torch.empty(P, dtype=torch.float64, device=Q64.device)
    pl = torch.empty_like(ph); ab = torch.empty_like(ph)
    if P:
        _dot2_kernel[(triton.cdiv(P, BP),)](Q64.contiguous(), X64, r.contiguous(), c.contiguous(), ph, pl, ab, P,
                                            D=Q64.shape[1], BP=BP, enable_fp_fusion=False)
    return ph, pl, ab


def certify64(ph, pl, ab, d):
    """(v, ok): v = RN64(exact) where ok (Lemma D2)"""
    g = gamma(2 * d, U53)
    E = 2.0 * g * g * ab * (1 + 2.0 ** -40) * (1 + d * U53) + 2.0 ** -1060   # bound on |ph + pl - exact|
    v = ph + pl                                                    # fl(ph + pl)
    t1 = ph - v                                                    # exact when v in [ph/2, 2 ph] (Sterbenz)
    ster = (v != 0) & (torch.sign(v) == torch.sign(ph)) & (v.abs() * 2 >= ph.abs()) & (v.abs() <= 2 * ph.abs())
    t2 = t1 + pl                                                   # = (ph + pl) - v up to u |t2|
    lo = torch.nextafter(v, torch.full_like(v, float("-inf")))
    hi = torch.nextafter(v, torch.full_like(v, float("inf")))
    half = torch.minimum(v - lo, hi - v) * 0.5                     # exact (neighbouring doubles)
    ok = ster & (t2.abs() * (1 + 2.0 ** -50) + E < half) & torch.isfinite(v)
    return v, ok


def _exact_ip64(q, x):
    """sum(q_k x_k) exactly as a Fraction (fp64 entries)"""
    SH = 2148
    tot = 0
    for a, b in zip(q.tolist(), x.tolist()):
        if a == 0.0 or b == 0.0:
            continue
        na, da = a.as_integer_ratio()
        nb, db = b.as_integer_ratio()
        tot += (na * nb) * ((1 << SH) // (da * db))
    return Fraction(tot, 1 << SH)


def rn64(F):
    v = float(F)              # CPython: correctly rounded (nearest-even) int / int division
    return v + 0.0


def values64(Q64, X64, r, c, st):
    """RN64(q . x) for the pairs (r, c), correctly rounded (Lemma D2 certificate, else exact integer escalation).
    Domain: Lemma D2 (checked by the callers certified_topk / range_search; checked here on the rows used)."""
    if len(r) and not (check_domain64(Q64[torch.unique(r)]) and check_domain64(X64[torch.unique(c)])):
        raise ValueError("values64: entries outside Lemma D2's domain: not covered")
    ph, pl, ab = dot2_pairs(Q64, X64, r, c)
    v, ok = certify64(ph, pl, ab, Q64.shape[1])
    bad = torch.nonzero(~ok).flatten()
    if len(bad):
        t0 = time.perf_counter()
        rr, cc = r[bad].cpu().numpy(), c[bad].cpu().numpy()
        qh = Q64.cpu().numpy(); xs = X64[c[bad]].cpu().numpy()
        vals = np.array([rn64(_exact_ip64(qh[rr[i]], xs[i])) for i in range(len(bad))], dtype=np.float64)
        v[bad] = torch.from_numpy(vals).to(v.device)
        st["escalated"] = st.get("escalated", 0) + len(bad)
        st["t_escalate"] = st.get("t_escalate", 0.0) + time.perf_counter() - t0
    return v + 0.0


def assemble_sorted(r, c, D, B, k, nan=float("nan")):
    """top-k per row in (D desc, id asc) for any float dtype (stable sorts: id, then D desc, then row)"""
    dev = r.device
    o = torch.argsort(c, stable=True)
    o = o[torch.sort(D[o], descending=True, stable=True).indices]
    o = o[torch.argsort(r[o], stable=True)]
    r, c, D = r[o], c[o], D[o]
    cnt = torch.bincount(r, minlength=B)
    first = torch.cumsum(cnt, 0) - cnt
    rank = torch.arange(len(r), device=dev) - first[r]
    kk = rank < k
    Do = torch.full((B, k), nan, dtype=D.dtype, device=dev)
    Io = torch.full((B, k), -1, dtype=torch.int64, device=dev)
    Do[r[kk], rank[kk]] = D[kk]
    Io[r[kk], rank[kk]] = c[kk]
    return Do, Io, cnt


def check_domain64(A):
    """Lemma D2 domain: finite, and every nonzero |entry| in [2^-480, 2^480] (TwoProduct exact, no overflow)"""
    ch = _row_chunks(A.shape[0], A.shape[1])
    if len(ch) <= 1:
        a = A.abs()
        nz = a[a > 0]
        return bool(torch.isfinite(A).all()) and (len(nz) == 0 or (float(nz.min()) >= 2.0 ** -480 and float(nz.max()) <= 2.0 ** 480))
    for r0, r1 in ch:                             # the same test in row chunks
        a = A[r0:r1].abs()
        nz = a[a > 0]
        if not (bool(torch.isfinite(A[r0:r1]).all()) and (len(nz) == 0 or (float(nz.min()) >= 2.0 ** -480 and float(nz.max()) <= 2.0 ** 480))):
            return False
    return True


# ── public entry points ─────────────────────────────────────────────────────────────────────────────────────────────
def certified_topk(scr, X, Q, k, ref="fp32", chunk=1 << 20, st=None):
    """canonical top-k of Q against X (the tensor scr was built from) through screen scr. ref fp32: X, Q fp32;
    ref fp64: X, Q fp64."""
    st = {} if st is None else st
    if ref == "fp64" and not (check_domain64(X) and check_domain64(Q)):
        raise ValueError("fp64 reference: entries outside Lemma D2's domain (nonzero |entry| in [2^-480, 2^480]): not covered")
    sync = torch.cuda.synchronize
    r, c, qn = certified_candidates(scr, Q, k, chunk=chunk, ref=ref, st=st)
    sync(); t0 = time.perf_counter()
    if ref == "fp32":
        xn = scr.xn if X.dtype == torch.float32 else X.double().norm(dim=1) * UP64
        D32 = _cn.canonical_values(Q, X, r, c, qn, xn, "ip", st)
        D, I, cnt = _cn.assemble(r, c, D32, len(Q), k, "ip")
    else:
        V = values64(Q, X, r, c, st)
        D, I, cnt = assemble_sorted(r, c, V, len(Q), k)
    sync(); st["t_rescore"] = st.get("t_rescore", 0.0) + time.perf_counter() - t0
    st["min_candidates_per_row"] = int(cnt.min()) if len(cnt) else 0
    return D, I


def range_search(scr, X, Q, thr, ref="fp32", chunk=1 << 20, st=None):
    """canonical range answer: per row every column with value >= thr, in (D desc, id asc).
    -> (lims (M+1,), D, I) as CPU numpy arrays (FAISS range_search layout)"""
    st = {} if st is None else st
    if ref == "fp64" and not (check_domain64(X) and check_domain64(Q)):
        raise ValueError("fp64 reference: entries outside Lemma D2's domain (nonzero |entry| in [2^-480, 2^480]): not covered")
    sync = torch.cuda.synchronize
    r, c, qn = certified_candidates(scr, Q, None, chunk=chunk, ref=ref, thr=thr, st=st)
    sync(); t0 = time.perf_counter()
    if ref == "fp32":
        V = _cn.canonical_values(Q, X, r, c, qn, scr.xn, "ip", st)
    else:
        V = values64(Q, X, r, c, st)
    keep = V.double() >= float(thr)                 # contract: RN(s) >= r with r real (compared in fp64)
    r, c, V = r[keep], c[keep], V[keep]
    o = torch.argsort(c, stable=True)
    o = o[torch.sort(V[o], descending=True, stable=True).indices]
    o = o[torch.argsort(r[o], stable=True)]
    r, c, V = r[o], c[o], V[o]
    cnt = torch.bincount(r, minlength=len(Q))
    lims = torch.zeros(len(Q) + 1, dtype=torch.int64, device=r.device)
    lims[1:] = torch.cumsum(cnt, 0)
    sync(); st["t_rescore"] = st.get("t_rescore", 0.0) + time.perf_counter() - t0
    return lims.cpu().numpy(), V.cpu().numpy(), c.cpu().numpy()


# ── CPU oracles (numpy fp64 filter + exact integer values; independent of every GPU kernel above) ──────────────────
def _exact_ip32(q, x):
    return Fraction(_cn.exact_ip_int(q, x), 1 << _cn.SHIFT)


def cpu_oracle_rows(X, q, k=None, thr=None, ref="fp32"):
    """canonical answer of one query row (numpy). X: (N, d) float32/float64 numpy; returns (D, I) sorted."""
    Xd = X.astype(np.float64, copy=False)
    qd = q.astype(np.float64)
    s = Xd @ qd                                              # error <= gamma_d(2^-53) sum|q x| <= ... (any BLAS order)
    d = X.shape[1]
    xn = np.sqrt((Xd * Xd).sum(1)) * (1 + 2.0 ** -40)
    qn = float(np.sqrt((qd * qd).sum())) * (1 + 2.0 ** -40)
    e = 2 * gamma(d + 2, U53) * qn * xn + 2.0 ** -1000         # covers the fp64 dot and the norm rounding
    u_ref = U24 if ref == "fp32" else U53
    if thr is None:
        kth = np.partition(s - e, -k)[-k]
        cut = kth - 2 * u_ref * qn * float(xn.max()) * 1.01 - 2.0 ** -1000
    else:
        cut = thr - 2 * u_ref * abs(thr) * 1.01 - 2.0 ** -1000
    cand = np.nonzero(s + e >= cut)[0]
    vals = []
    for j in cand:
        if ref == "fp32":
            v = float(_cn.rn32(_exact_ip32(q.astype(np.float32), X[j].astype(np.float32))))
        else:
            v = rn64(_exact_ip64(qd, Xd[j]))
        vals.append((v + 0.0, int(j)))
    if thr is not None:
        vals = [t for t in vals if t[0] >= thr]
    vals.sort(key=lambda t: (-t[0], t[1]))
    if k is not None:
        vals = vals[:k]
    D = np.array([t[0] for t in vals], dtype=np.float32 if ref == "fp32" else np.float64)
    I = np.array([t[1] for t in vals], dtype=np.int64)
    return D, I


# ── append-only segmented index (canonical order; Lemma M) ───────────────────────────────────────────────────────────
class Segments:
    """Canonical-mode index made of segments, each an engine GPU index over a contiguous id range. add() appends to
    the tail segment (rebuilding only the tail); a tail longer than seg_rows is sealed and a new tail starts.
    search() merges the segments' canonical top-k answers in (D desc, id asc) order."""

    def __init__(self, tf, d, metric="ip", seg_rows=1 << 22, ngpu=1):
        self.tf, self.d, self.metric, self.seg_rows, self.ngpu = tf, d, metric, seg_rows, ngpu
        self.segs = []            # (id0, gpu index)
        self.ntotal = 0
        self.tail = None          # list of numpy parts of the open tail
        self.stats = {"tail_rebuilds": 0, "t_add": 0.0}

    def _mk(self, X):
        host = (self.tf.IndexFlatIP if self.metric == "ip" else self.tf.IndexFlatL2)(self.d)
        ix = self.tf.index_cpu_to_all_gpus(host, ngpu=self.ngpu)
        ix.add(X)
        return ix

    def add(self, X):
        t0 = time.perf_counter()
        X = np.ascontiguousarray(X, np.float32)
        if self.segs and self.tail is not None and len(self.tail) + len(X) <= self.seg_rows:
            id0, _ = self.segs[-1]
            self.tail = np.concatenate([self.tail, X])
            self.segs[-1] = (id0, self._mk(self.tail))
            self.stats["tail_rebuilds"] += 1
        else:
            self.segs.append((self.ntotal, self._mk(X)))
            self.tail = X if len(X) < self.seg_rows else None
        self.ntotal += len(X)
        self.stats["t_add"] += time.perf_counter() - t0

    def search(self, Q, k):
        Ds, Is = [], []
        for id0, ix in self.segs:
            D, I = ix.search(Q, k)
            D = torch.as_tensor(np.ascontiguousarray(D)); I = torch.as_tensor(np.ascontiguousarray(I)).to(torch.int64)
            I = torch.where(I >= 0, I + id0, I)
            Ds.append(D); Is.append(I)
        D = torch.cat(Ds, 1); I = torch.cat(Is, 1)
        if len(self.segs) == 1:
            return D.numpy(), I.numpy()
        valid = I >= 0
        key = torch.where(valid, D, torch.full_like(D, float("-inf") if self.metric == "ip" else float("inf")))
        # segments are concatenated in id order and each is (D, id asc)-sorted: a stable sort on D keeps id asc
        o = torch.sort(key, dim=1, descending=(self.metric == "ip"), stable=True).indices[:, :k]
        return torch.gather(D, 1, o).numpy(), torch.gather(I, 1, o).numpy()


# ── portable fixed-contract re-score (plain PyTorch; no Triton, no tensor cores, no TMA) ─────────────────────────────
def canonical_values_torch(Q32, X32, r, c, qn, xn, st, chunk=1 << 18):
    """RN32 canonical inner-product values of the pairs (r, c), any backend (CUDA, ROCm/HIP, CPU): fp32 x fp32
    products are exact in fp64; their fp64 sum in ANY order is within gamma_d(2^-53) ||q|| ||x|| of the real value
    (Lemma C2 of the canonical notes), so the certificate and the escalation give RN32(q . x) whatever the reduction
    order of the backend."""
    d = Q32.shape[1]
    out = torch.empty(len(r), dtype=torch.float32, device=Q32.device)
    oks = torch.empty(len(r), dtype=torch.bool, device=Q32.device)
    for a in range(0, len(r), chunk):
        rr, cc = r[a:a + chunk], c[a:a + chunk]
        s64 = (Q32[rr].double() * X32[cc].double()).sum(1)
        e64 = (gamma(d, U53) * (1 + 2.0 ** -50)) * qn[rr] * xn[cc]
        lo = torch.nextafter(s64 - e64, torch.full_like(s64, float("-inf")))
        hi = torch.nextafter(s64 + e64, torch.full_like(s64, float("inf")))
        flo, fhi = lo.float(), hi.float()
        out[a:a + chunk] = flo + 0.0
        oks[a:a + chunk] = (flo == fhi) & torch.isfinite(flo)      # an infinite key is never certified
    bad = torch.nonzero(~oks).flatten()
    if len(bad):
        out[bad] = _cn.escalate(Q32, X32, r[bad], c[bad], "ip", st)
    return out


def brute_candidates_torch(Q32, X32, k, chunk=1 << 20):
    """portable candidate filter: fp64 GEMM (any order) with the certified slack; -> (r, c, qn, xn)"""
    d = Q32.shape[1]
    qn = Q32.double().norm(dim=1) * UP64
    xn = _norm64(X32) * UP64
    xmax = float(xn.max())
    g = gamma(d, U53) * SAFE
    tops = []
    Q64 = Q32.double()
    for c0 in range(0, len(X32), chunk):
        S = Q64 @ X32[c0:c0 + chunk].double().T
        S -= g * qn[:, None] * xn[c0:c0 + chunk][None, :]
        tops.append(torch.topk(S, min(k, S.shape[1]), dim=1).values)
    Lk = torch.topk(torch.cat(tops, 1), k, dim=1).values[:, -1]
    cut = Lk - (2 * U24 * qn * xmax + 2.0 ** -1000) * SAFE
    rs, cs = [], []
    for c0 in range(0, len(X32), chunk):
        S = Q64 @ X32[c0:c0 + chunk].double().T
        S += g * qn[:, None] * xn[c0:c0 + chunk][None, :]
        nz = torch.nonzero(S >= cut[:, None])
        rs.append(nz[:, 0]); cs.append(nz[:, 1] + c0)
    return torch.cat(rs), torch.cat(cs), qn, xn


def portable_topk(Q32, X32, k, st=None):
    """canonical top-k with plain PyTorch only (the reference path for other GPU vendors)"""
    st = {} if st is None else st
    r, c, qn, xn = brute_candidates_torch(Q32, X32, k)
    D32 = canonical_values_torch(Q32, X32, r, c, qn, xn, st)
    D, I, _ = assemble_sorted(r, c, D32, len(Q32), k)
    return D, I


def probe_screen(scr, Q, npairs=1 << 16, seed=0):
    """Assumption S check: max |sh - qh.xh| / (||qh|| ||xh||) over sampled pairs, against the bound g.
    qh, xh are dequantized exactly into fp64 (every screen value times a power of two / an fp32 scale is exact in
    fp64 for these formats); qh.xh is then summed in fp64 (error gamma_d(2^-53), far below g)."""
    if scr.prec == "fp64":
        return {"ok": True, "ratio": 0.0, "g": scr.acc_unit()}
    gen = torch.Generator(device="cpu").manual_seed(seed)
    M, N = len(Q), scr.Xh.shape[0]
    ri = torch.randint(0, M, (npairs,), generator=gen).to(Q.device)
    ci = torch.randint(0, N, (npairs,), generator=gen).to(Q.device)
    Qh, _, _, qs = scr.quant_q(Q)
    worst = 0.0
    # per sampled row block: screen scores of a few rows against sampled columns
    rows = torch.unique(ri)[:64]
    cols = torch.unique(ci)[:4096]
    def take(A, idx):
        if A.dtype == torch.float8_e4m3fn:
            return A.view(torch.uint8)[idx].view(torch.float8_e4m3fn).contiguous()
        return A[idx].contiguous()
    S = screen_mm(take(Qh, rows), take(scr.Xh, cols), qs[rows].contiguous(), scr.sx[cols].contiguous(), scr.prec)

    def deq(A, s):
        if scr.prec == "int8":
            return A.double() * s.double()[:, None]
        return A.double() * s.double()[:, None]
    qd = deq(take(Qh, rows).float(), qs[rows]); xd = deq(take(scr.Xh, cols).float(), scr.sx[cols])
    exact = qd @ xd.T
    den = qd.norm(dim=1)[:, None] * xd.norm(dim=1)[None, :]
    ratio = ((S.double() - exact).abs() / den.clamp_min(1e-300))
    worst = float(ratio.max())
    g = scr.acc_unit()
    if scr.prec == "tf32":       # the operands are rounded inside the tensor core: add the input term of Lemma S
        g = g + 2 * 2.0 ** -10 + 2.0 ** -19
    return {"ok": worst <= g, "ratio": worst, "g": g, "rows": int(len(rows)), "cols": int(len(cols))}
