"""canonical mode (TIE_ORDER = "canonical"): a mathematically defined output that does not depend on FAISS.

Contract: finite fp32 Q, X, K <= N,
  inner product:  D[i, r] = RN32(q_i . x_I[i,r])         (the real inner product, rounded ONCE to fp32, nearest-even;
                                                          a zero result is written +0)
                  I[i, :] = the first K identifiers in the order (D desc, identifier asc)
  squared L2:     D[i, r] = RN32(sum_k (q_ik - x_jk)^2)   order (D asc, identifier asc)
The output is a function of (Q, X, K) alone: any two implementations that meet it return the same bytes, whatever
their hardware, batching, decomposition or summation order.

Inner product (CanonicalIP), per batch of query rows:
  1. candidates: TwinFlat's certified top-K pass 1 on the shard (the fused fp16 kernels when the shard runs them --
     probed by calibrate()'s Assumption-1 probe -- else the cuBLAS / Triton top-K path), with TwinFlat's own margin
     m >= E_r + e_ref, e_ref = gamma_d(2^-24) ||q|| max||x|| + d 2^-149 >= delta = 2^-24 ||q|| max||x|| + 2^-150, the
     fp32 rounding slack of the canonical value: every column with canonical value >= the canonical K-th value is a
     candidate (PROOF_NOTES Lemma C1; unchanged margin, no new premise).
  2. exact re-score: fp32 x fp32 products are exact in fp64; their fp64 sum s (any order) satisfies
     |s - q.x| <= gamma_d(2^-53) ||q|| ||x_j|| =: e (Higham; no fp64 underflow: partial sums are multiples of 2^-298).
     If RN32(down(s - e)) == RN32(up(s + e)) that value is RN32(q.x) (RN32 is monotone; Lemma C2).
  3. escalation: other pairs are summed exactly in Python integers on the CPU and rounded to nearest-even.
  4. order by (row, D desc, id asc) and keep K (Lemma C3). Rows the fast path cannot take -- query entries outside
     the fp16 filter's range, rows whose fused pass overflowed, rows with fewer than K candidates, an index smaller
     than one FAISS tile or k > MAX_K -- are answered by brute_ip(): fp64 GEMM over every column (error <= e_g), every
     column with GEMM score >= g_(K) - 2 e_g - 2 delta kept (Lemma C1 with the GEMM as filter), then steps 2-4.
     Rows with non-finite entries are outside the contract: FAISS answers them and last_stats counts them in
     nonexact_rows (contract_met False).
Squared L2 (CanonicalL2):
  bounded-integer domain (every coordinate of X and of the query batch an integer in [0, 255], d <= 128; checked):
  exact INT8 tensor-core distances (x - 128 and q - 128 are int8; ||q'||^2 + ||x'||^2 - 2 q'.x' in INT32 equals the
  exact squared distance, <= 128 * 255^2 = 8,323,200 < 2^24, so RN32 is the identity), threshold = K-th smallest of
  disjoint group minima (each group minimum is attained by a distinct column, so the exact K-th distance is <= it),
  sparse exact re-computation of the blocks that reach it, order (distance, id).
  Outside the domain: brute_l2(), the certified fp64 brute force with exact escalation.
"""
import math
import time
from fractions import Fraction

import numpy as np
import torch
import triton
import triton.language as tl

from . import bounds as _bounds
from .core import norm64_up, down64, up64, order_pairs, cut_down

U53 = 2.0 ** -53
SHIFT = 298                    # every fp32 x fp32 product is an integer multiple of 2^-298
BRUTE_COLS = 1 << 18           # columns per fp64 GEMM chunk of the brute force
BRUTE_PAIRS = 1 << 26          # candidate pairs per brute-force row group
FMAX_KEY = float(np.finfo(np.float32).max) * (1.0 - 2.0 ** -20)   # score bound >= this: the key may overflow
ESCALATE_MAX = 1 << 16         # escalated pairs per call beyond this: error (exact CPU sums would take too long)


def gamma(n, u):
    return n * u / (1.0 - n * u)


# ── exact fp64 re-scores of candidate pairs (Triton; fp32 loads, fp64 products and sums) ─────────────────────────────
@triton.jit
def _dot64_kernel(Q, X, R, C, OUT, P, D: tl.constexpr, BP: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BP + tl.arange(0, BP)
    m = offs < P
    r = tl.load(R + offs, mask=m, other=0).to(tl.int64) * D
    c = tl.load(C + offs, mask=m, other=0).to(tl.int64) * D
    acc = tl.zeros((BP, BK), dtype=tl.float64)
    for k0 in range(0, D, BK):
        kk = k0 + tl.arange(0, BK)
        mk = m[:, None] & (kk[None, :] < D)
        a = tl.load(Q + r[:, None] + kk[None, :], mask=mk, other=0.0).to(tl.float64)
        b = tl.load(X + c[:, None] + kk[None, :], mask=mk, other=0.0).to(tl.float64)
        acc += a * b                     # products of fp32 values are exact in fp64
    tl.store(OUT + offs, tl.sum(acc, axis=1), mask=m)


@triton.jit
def _l2_64_kernel(Q, X, R, C, OUT, P, D: tl.constexpr, BP: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BP + tl.arange(0, BP)
    m = offs < P
    r = tl.load(R + offs, mask=m, other=0).to(tl.int64) * D
    c = tl.load(C + offs, mask=m, other=0).to(tl.int64) * D
    acc = tl.zeros((BP, BK), dtype=tl.float64)
    for k0 in range(0, D, BK):
        kk = k0 + tl.arange(0, BK)
        mk = m[:, None] & (kk[None, :] < D)
        a = tl.load(Q + r[:, None] + kk[None, :], mask=mk, other=0.0).to(tl.float64)
        b = tl.load(X + c[:, None] + kk[None, :], mask=mk, other=0.0).to(tl.float64)
        t = a - b
        acc += t * t
    tl.store(OUT + offs, tl.sum(acc, axis=1), mask=m)


def pairs64(q32, X32, r, c, metric="ip", BP=64, BK=32):
    P = len(r)
    out = torch.empty(P, dtype=torch.float64, device=q32.device)
    if P:
        kern = _dot64_kernel if metric == "ip" else _l2_64_kernel
        kern[(triton.cdiv(P, BP),)](q32.contiguous(), X32, r.contiguous(), c.contiguous(), out, P, D=q32.shape[1],
                                    BP=BP, BK=BK)
    return out


def certify(s64, e64):
    """(D32, ok): D32 = RN32(exact) wherever ok (the interval [s - e, s + e], made directed, rounds to one fp32
    value), -0 written as +0"""
    lo = down64(s64 - e64)
    hi = up64(s64 + e64)
    flo, fhi = lo.float(), hi.float()
    return flo + 0.0, (flo == fhi) & torch.isfinite(flo)        # an infinite key is never certified


# ── exact escalation on the CPU (Python integers; PROOF_NOTES method A) ─────────────────────────────────────────────
def _ratio(a):
    return a.as_integer_ratio()


def exact_ip_int(q, x):
    """sum(q_i x_i) * 2^SHIFT exactly (q, x: float32 1-d arrays)"""
    tot = 0
    for a, b in zip(q.tolist(), x.tolist()):
        if a == 0.0 or b == 0.0:
            continue
        na, da = _ratio(a)
        nb, db = _ratio(b)
        tot += (na * nb) * ((1 << SHIFT) // (da * db))
    return tot


def exact_l2_frac(q, x):
    """sum((q_i - x_i)^2) exactly as a Fraction"""
    tot = Fraction(0)
    for a, b in zip(q.tolist(), x.tolist()):
        t = Fraction(a) - Fraction(b)
        tot += t * t
    return tot


def rn32(F):
    """RN32 of the exact rational F (nearest-even; zero -> +0): the fp64 guess and both fp32 neighbours compared
    exactly"""
    if F == 0:
        return np.float32(0.0)
    if abs(F) >= Fraction(2 ** 128 - 2 ** 103):                  # RN32 overflows (midpoint or beyond)
        return np.float32(np.inf) if F > 0 else np.float32(-np.inf)
    c0 = np.float32(float(F))
    best, bd = None, None
    for c in (np.nextafter(c0, np.float32(-np.inf)), c0, np.nextafter(c0, np.float32(np.inf))):
        if not np.isfinite(c):
            continue
        dd = abs(Fraction(float(c)) - F)
        if best is None or dd < bd or (dd == bd and (int(np.float32(c).view(np.uint32)) & 1) == 0):
            best, bd = c, dd
    return np.float32(best) + np.float32(0.0)


def _exact_sum_int(t):
    """sum(t) * 2^SHIFT as an exact Python integer. t: float64 numpy array of exact values, each an integer
    multiple of 2^-SHIFT (products of two fp32 values, squares, twice a product). Every t_i = m_i 2^(e_i - SHIFT)
    with m_i an integer of at most 53 bits (frexp); m_i = h_i 2^26 + l_i with 0 <= l_i < 2^26, |h_i| < 2^27. The sums
    of h_i and of l_i over equal e_i are integers below 2^27 * len(t) < 2^53, so bincount's fp64 sums are exact."""
    t = np.asarray(t, dtype=np.float64)
    f, E = np.frexp(t)
    m = (f * 9007199254740992.0).astype(np.int64)              # f * 2^53: exact (f has <= 53 significant bits)
    e = E.astype(np.int64) - 53 + SHIFT
    nz = m != 0
    if not nz.any():
        return 0
    m, e = m[nz], e[nz]
    ue, inv = np.unique(e, return_inverse=True)
    h = m >> 26
    lo = m - (h << 26)
    sh_ = np.bincount(inv, weights=h.astype(np.float64), minlength=len(ue))
    sl_ = np.bincount(inv, weights=lo.astype(np.float64), minlength=len(ue))
    emin = int(ue[0])
    tot = 0
    for j in range(len(ue)):
        tot += ((int(sh_[j]) << 26) + int(sl_[j])) << (int(ue[j]) - emin)
    if emin >= 0:
        return tot << emin
    assert tot % (1 << -emin) == 0, "r11: term not a multiple of 2^-SHIFT"
    return tot >> -emin


def exact_ip_int_fast(q, x):
    """== exact_ip_int(q, x) (q, x: float32 1-d numpy): fp32 x fp32 products are exact in fp64"""
    return _exact_sum_int(q.astype(np.float64) * x.astype(np.float64))


def exact_l2_frac_fast(q, x):
    """== exact_l2_frac(q, x): sum (q_i - x_i)^2 = sum (q_i^2 + x_i^2 - 2 q_i x_i), every term exact in fp64"""
    q64, x64 = q.astype(np.float64), x.astype(np.float64)
    return Fraction(_exact_sum_int(np.concatenate([q64 * q64, x64 * x64, -2.0 * (q64 * x64)])), 1 << SHIFT)


_QDEV = {"key": None, "t": None}


def _qdev(q):
    """the device copy of the host batch q (numpy fp32, C-contiguous) for this call, uploaded once; None when there is no GPU or the batch is larger than QDEV_MAX bytes"""
    if not torch.cuda.is_available() or q.nbytes > QDEV_MAX:
        return None
    key = (q.__array_interface__["data"][0], q.shape, q.strides, torch.cuda.current_device())
    if _QDEV["key"] != key:
        _QDEV["key"] = None; _QDEV["t"] = None
        _QDEV["t"] = torch.from_numpy(np.ascontiguousarray(q)).to("cuda")
        _QDEV["key"] = key
    return _QDEV["t"]


def _qdev_clear():
    _QDEV["key"] = None; _QDEV["t"] = None


QDEV_MAX = 4 << 30         # batches up to 4 GiB get one device copy per call


def _row_finite(q):
    """per row: every entry finite (numpy bool), computed on the GPU for large batches"""
    if not torch.cuda.is_available() or q.size < (1 << 20):
        return np.isfinite(q).all(1)
    t = _qdev(q)                                               # r12-A
    if t is not None:
        return torch.isfinite(t).all(1).cpu().numpy()
    out = np.empty(len(q), bool)
    step = max(1, (1 << 26) // max(1, q.shape[1]))
    for a in range(0, len(q), step):
        out[a:a + step] = torch.isfinite(torch.from_numpy(np.ascontiguousarray(q[a:a + step])).cuda()).all(1).cpu().numpy()
    return out


def _row_norms_up(q, fin):
    """per row an fp64 upper bound of ||q_i|| (rows with non-finite entries: 0), computed on the GPU"""
    if not torch.cuda.is_available() or q.shape[1] >= (1 << 13):
        return np.sqrt(np.square(np.where(fin[:, None], q, 0).astype(np.float64)).sum(1)) * (1 + 2.0 ** -40)
    out = np.empty(len(q), np.float64)
    step = max(1, (1 << 26) // max(1, q.shape[1]))
    qd = _qdev(q)
    for a in range(0, len(q), step):
        t = qd[a:a + step] if qd is not None else torch.from_numpy(np.ascontiguousarray(q[a:a + step])).cuda()   # r12-A
        f = torch.from_numpy(fin[a:a + step]).cuda()
        t = torch.where(f[:, None], t, torch.zeros_like(t)).double()
        out[a:a + len(t)] = ((t * t).sum(1).sqrt() * (1 + 2.0 ** -40)).cpu().numpy()
    return out


def escalate(q32, X32, r, c, metric, st):
    """exact RN32 values of the pairs (r, c) on the CPU (rare: pairs whose interval holds an fp32 boundary)"""
    n = len(r)
    if n > ESCALATE_MAX:
        raise RuntimeError(f"{n} pairs need exact escalation (> ESCALATE_MAX)")
    t0 = time.perf_counter()
    uq, inv = torch.unique(r, return_inverse=True)
    rr, cc = inv.cpu().numpy(), c.cpu().numpy()
    qh = q32[uq].cpu().numpy()
    xs = X32[c].cpu().numpy()
    vals = np.empty(n, np.float32)
    for i in range(n):
        if metric == "ip":
            vals[i] = rn32(Fraction(exact_ip_int_fast(qh[rr[i]], xs[i]), 1 << SHIFT))   # r11-A
        else:
            vals[i] = rn32(exact_l2_frac_fast(qh[rr[i]], xs[i]))                    # r11-A
    st["escalated"] = st.get("escalated", 0) + n
    ninf = int(np.isinf(vals).sum())                             # overflowed exact keys: outside the contract
    if ninf:
        st["overflow_keys"] = st.get("overflow_keys", 0) + ninf
    st["t_escalate"] = st.get("t_escalate", 0.0) + time.perf_counter() - t0
    return torch.from_numpy(vals).to(q32.device)


def canonical_values(q32, X32, r, c, qn, xn, metric, st):
    """RN32 canonical values of the candidate pairs (certified on the GPU, the rest escalated)"""
    s64 = pairs64(q32, X32, r, c, metric)
    d = q32.shape[1]
    if metric == "ip":
        e64 = (gamma(d, U53) * (1 + 2.0 ** -50)) * qn[r] * xn[c]
    else:                                # direct form: |s - r| <= gamma_{d+3}(2^-53) r, r <= s / (1 - gamma)
        g = gamma(d + 3, U53)
        e64 = (g / (1 - g) * (1 + 2.0 ** -40)) * s64.abs()
    D32, ok = certify(s64, e64)
    bad = torch.nonzero(~ok).flatten()
    if len(bad):
        D32[bad] = escalate(q32, X32, r[bad], c[bad], metric, st)
    return D32


def assemble(r, c, D32, B, k, metric="ip"):
    """top-K per row in (D desc / asc, id asc); returns D, I (B x k) and the per-row candidate counts"""
    dev = r.device
    s = D32 if metric == "ip" else -D32               # ascending distance = descending -D (exact negation)
    o = order_pairs(r, c, s)
    r, c, D32 = r[o], c[o], D32[o]
    cnt = torch.bincount(r, minlength=B)
    first = torch.cumsum(cnt, 0) - cnt
    rank = torch.arange(len(r), device=dev) - first[r]
    kk = rank < k
    D = torch.full((B, k), float("nan"), dtype=torch.float32, device=dev)
    I = torch.full((B, k), -1, dtype=torch.int64, device=dev)
    D[r[kk], rank[kk]] = D32[kk]
    I[r[kk], rank[kk]] = c[kk]
    return D, I, cnt


# ── brute force (any finite rows) ────────────────────────────────────────────────────────────────────────────────
def brute(q32, X32, xn, k, metric, st, xmax=None):
    """canonical top-k of the rows q32 against all of X32 (fp64 GEMM filter with a certified slack, then the exact
    values of the kept pairs). xn: fp64 norms of X32 rounded up."""
    B, d = q32.shape
    N = len(X32)
    dev = q32.device
    kk = min(k, N)
    qn = norm64_up(q32)
    xmax = float(xn.max()) if xmax is None else xmax
    q64 = q32.double()
    ge = gamma(d, U53) * (1 + 2.0 ** -40)
    if metric == "ip":
        e = ge * qn * xmax                                     # |GEMM - q.x|
        dl = 2.0 ** -24 * qn * xmax * (1 + 2.0 ** -40) + 2.0 ** -150
    else:                                                      # g = ||q||^2 + ||x||^2 - 2 q.x in fp64
        e = gamma(d + 3, U53) * (1 + 2.0 ** -40) * (qn + xmax) ** 2
        dl = 2.0 ** -24 * (qn + xmax) ** 2 * (1 + 2.0 ** -40) + 2.0 ** -150
        qq = (q64 * q64).sum(1)
    best = None
    for a in range(0, N, BRUTE_COLS):
        Xc = X32[a:a + BRUTE_COLS].double()
        g = q64 @ Xc.T
        if metric == "l2":
            g = qq[:, None] + (Xc * Xc).sum(1)[None, :] - 2.0 * g
            g = -g
        v = torch.topk(g, min(kk, g.shape[1]), dim=1).values
        best = v if best is None else torch.topk(torch.cat([best, v], 1), min(kk, best.shape[1] + v.shape[1]),
                                                  dim=1).values
    gk = best[:, kk - 1]
    thr = down64(down64(gk - 2 * e) - 2 * dl)                # keep g >= g_(K) - 2 e - 2 delta (directed)
    rs, cs = [], []
    for a in range(0, N, BRUTE_COLS):
        Xc = X32[a:a + BRUTE_COLS].double()
        g = q64 @ Xc.T
        if metric == "l2":
            g = -(qq[:, None] + (Xc * Xc).sum(1)[None, :] - 2.0 * g)
        hr, hc = torch.nonzero(g >= thr[:, None], as_tuple=True)
        rs.append(hr); cs.append(hc + a)
    r = torch.cat(rs); c = torch.cat(cs)
    st["brute_pairs"] = st.get("brute_pairs", 0) + len(r)
    D = torch.empty((B, k), dtype=torch.float32, device=dev)
    I = torch.empty((B, k), dtype=torch.int64, device=dev)
    # exact values in row groups that fit the pair budget
    o = torch.argsort(r, stable=True)
    r, c = r[o], c[o]
    cnt = torch.bincount(r, minlength=B).cpu().numpy()
    starts = np.concatenate([[0], np.cumsum(cnt)])
    b0 = 0
    while b0 < B:
        b1 = b0 + 1
        while b1 < B and starts[b1 + 1] - starts[b0] <= BRUTE_PAIRS:
            b1 += 1
        p0, p1 = int(starts[b0]), int(starts[b1])
        rr, cc = r[p0:p1] - b0, c[p0:p1]
        vals = canonical_values(q32[b0:b1], X32, rr, cc, qn[b0:b1], xn, metric, st)
        Db, Ib, cntb = assemble(rr, cc, vals, b1 - b0, k, metric)
        D[b0:b1], I[b0:b1] = Db, Ib
        b0 = b1
    if k > N:                                                   # fewer columns than k: FAISS's padding
        D[:, N:] = -float("inf") if metric == "ip" else float("inf")
        I[:, N:] = -1
    return D, I


I8_SCREEN = False          # canonical IP through graphip8 (exact int8 screen, Lemma I8); off: slower (dev1)
GRAPH_SPLIT = False        # batches above graphcanon.SPLIT_ROWS rows (N < QS_BIG_N) -> double-buffered sub-batches through the graph (off: the non-graph path with the query-stationary pass A was as fast: 10^4 x 10 44.1 against 44.3 ms)
WARM_GRAPH = True          # capture a throw-away graph first (CanonicalIP._graph)
GRAPH = True               # batches of <= graphcanon.ROWS_MAX rows, k <= graphcanon.K_MAX on a fused shard run as one
                           # captured CUDA graph per (rows, k) (graphcanon.py); flagged rows are recomputed here


class CanonicalIP:
    """canonical top-k over the shards of a TwinFlat GpuIndexFlatIP (the package module `tf`, the index `ix`)"""

    def __init__(self, tf, ix):
        self.tf, self.ix = tf, ix
        self._xn = {}
        self._Xdev = None
        self._graphs = {}
        self.graph_notes = {}
        self._i8s = {}

    def _i8(self, sh):
        """the shard's int8 copy and Lemma I8 constants (built at first use)"""
        if sh.devno not in self._i8s:
            from . import graphip8 as _g8
            self._i8s[sh.devno] = _g8.build_i8(sh)
        return self._i8s[sh.devno]

    def _graph8(self, sh, M, k):
        """the captured int8-screen batch for (M, k) on shard sh, or None (then the r8 paths answer)"""
        from . import graphip8 as _g8
        key = (sh.devno, "i8", M, k)
        if key not in self._graphs:
            g = None
            try:
                g = _g8.GraphCanonIP8(self.tf, sh, M, k, self._xnorm(sh), self._i8(sh))
                self.graph_notes[str(key)] = "captured"
            except Exception as e:  # noqa: BLE001  (no graph: the r8 paths answer; never a wrong row)
                if self.tf._alloc_failure(e):
                    torch.cuda.empty_cache()
                self.graph_notes[str(key)] = f"not captured: {type(e).__name__}: {str(e)[:200]}"
            self._graphs[key] = g
        return self._graphs[key]

    def _run_i8(self, sh, qb, k, st):
        """qb through int8-screen graphs in equal sub-batches of <= graphip8.ROWS_MAX rows; flagged rows through
        the non-graph exact path (_batch). None when a graph cannot be captured (nothing has run then)."""
        from . import graphip8 as _g8
        n = len(qb)
        parts = -(-n // _g8.ROWS_MAX)
        h = -(-n // parts)
        gs = []
        for a in range(0, n, h):
            g = self._graph8(sh, min(h, n - a), k)
            if g is None:
                return None
            gs.append((a, g))
        D = np.empty((n, k), np.float32); I = np.empty((n, k), np.int64)
        for a, g in gs:
            sl = slice(a, a + g.M)
            Db, Ib, fl = g.run(np.ascontiguousarray(qb[sl]))
            if len(fl):
                Df, If = self._batch(sh, np.ascontiguousarray(qb[sl][fl]), k, st)
                Db[fl], Ib[fl] = Df, If
                st["graph_rows_repaired"] = st.get("graph_rows_repaired", 0) + len(fl)
            D[sl], I[sl] = Db, Ib
        st["graph8_rows"] = st.get("graph8_rows", 0) + n
        st["path"] = "canonical_i8_graph"
        return D, I

    def _run_split(self, sh, q, rows, k, st, D, I, allfin):
        """rows in equal sub-batches of <= graphcanon.SPLIT_ROWS through two alternating instances of the captured
        graph: sub-batch i is launched while the host collects sub-batch i - 2 (each instance's results are read only
        after its own event). False (nothing has run) when a graph cannot be captured."""
        from . import graphcanon as _gc
        nb_ = -(-len(rows) // _gc.SPLIT_ROWS)
        h = -(-len(rows) // nb_)
        chunks = [(a, min(h, len(rows) - a)) for a in range(0, len(rows), h)]
        inst = {}
        for m in {c[1] for c in chunks}:
            for j in range(2):
                g = self._graph(sh, m, k) if j == 0 else self._graph_inst(sh, m, k, j)
                if g is None:
                    return False
                inst[(m, j)] = g
        pend = []

        def collect(item):
            rb, qb, g = item
            Db, Ib, fl = g.collect()
            if len(fl):
                Df, If = self._batch(sh, np.ascontiguousarray(qb[fl]), k, st)
                Db[fl], Ib[fl] = Df, If
                st["graph_rows_repaired"] = st.get("graph_rows_repaired", 0) + len(fl)
            D[rb], I[rb] = Db, Ib

        for i, (a, m) in enumerate(chunks):
            rb = rows[a:a + m]
            if allfin and rb[-1] - rb[0] == len(rb) - 1:
                rb = slice(int(rb[0]), int(rb[-1]) + 1)
            qb = q[rb] if isinstance(rb, slice) else np.ascontiguousarray(q[rb])
            if len(pend) == 2:
                collect(pend.pop(0))
            g = inst[(m, i % 2)]
            g.launch(np.ascontiguousarray(qb))
            pend.append((rb, qb, g))
        while pend:
            collect(pend.pop(0))
        st["graph_rows"] = st.get("graph_rows", 0) + len(rows)
        st["graph_split"] = len(chunks)
        return True

    def _graph_inst(self, sh, M, k, j):
        """a second captured instance of the (M, k) canonical graph (own buffers) for double buffering"""
        from . import graphcanon as _gc
        key = (sh.devno, M, k, "inst", j)
        if key not in self._graphs:
            g = None
            try:
                g = _gc.GraphCanonIP(self.tf, sh, M, k, self._xnorm(sh))
            except Exception as e:  # noqa: BLE001
                if self.tf._alloc_failure(e):
                    torch.cuda.empty_cache()
                self.graph_notes[str(key)] = f"not captured: {type(e).__name__}: {str(e)[:200]}"
            self._graphs[key] = g
        return self._graphs[key]

    def _graph(self, sh, M, k):
        from . import graphcanon as _gc
        key = (sh.devno, M, k)
        if key not in self._graphs:
            g = None
            if WARM_GRAPH and not hasattr(self, "_g0"):           # r8
                try:
                    z = torch.zeros(1, device=sh.dev)
                    g0 = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g0, stream=torch.cuda.Stream(device=sh.dev)):
                        z.add_(1)
                    torch.cuda.synchronize(sh.dev)
                    self._g0 = (g0, z)
                except Exception:  # noqa: BLE001
                    self._g0 = None
            if M <= _gc.ROWS_MAX and _gc.canon_graph_ok(sh.N, M, k):
                try:
                    g = _gc.GraphCanonIP(self.tf, sh, M, k, self._xnorm(sh))
                    self.graph_notes[str(key)] = "captured"
                except Exception as e:  # noqa: BLE001  (no graph: the non-graph path answers; never a wrong row)
                    if self.tf._alloc_failure(e):
                        torch.cuda.empty_cache()
                    self.graph_notes[str(key)] = f"not captured: {type(e).__name__}: {str(e)[:200]}"
            self._graphs[key] = g
        return self._graphs[key]

    def _in_range(self, sh, q):
        """the fast path's input range (host check, fp64 norms rounded up)"""
        qn = np.sqrt((q.astype(np.float64) ** 2).sum(1)) * (1 + 2.0 ** -30)
        return bool((np.abs(q).max(initial=0.0) <= 6.0e4) and (qn * sh.xmax <= 3.0e4).all())

    def _rho_x(self, shards):
        """max ||x|| over the index, fp64 rounded up (device norms when on the GPU)"""
        if shards:
            return max(float(self._xnorm(sh).max()) for sh in shards)
        X = self.ix._array()
        if not len(X):
            return 0.0
        return float(max(np.sqrt(np.square(X[a:a + (1 << 20)].astype(np.float64)).sum(1)).max()
                         for a in range(0, len(X), 1 << 20))) * (1 + 2.0 ** -40)

    def _xnorm(self, sh):
        if sh.devno not in self._xn:
            self._xn[sh.devno] = torch.cat([norm64_up(sh.X32[a:a + (1 << 21)]) for a in range(0, sh.N, 1 << 21)])
        return self._xn[sh.devno]

    def search(self, x, k):
        tf = self.tf
        t0 = time.perf_counter()
        q = np.ascontiguousarray(x, dtype=np.float32)
        n = len(q)
        st = {"queries": n, "k": k, "tie_order": "canonical", "path": "canonical", "nonexact_rows": 0,
              "brute_rows": 0, "escalated": 0, "candidates": 0}
        D = np.empty((n, k), np.float32); I = np.empty((n, k), np.int64)
        shards = self.ix._ready(k) if n else None
        _qdev_clear()                                          # never reuse a copy across calls
        fin = _row_finite(q)                                   # r11-D
        if n:                                                  # keys that can overflow fp32: not covered
            rq = _row_norms_up(q, fin)                         # r11-D (GPU)
            rx = self._rho_x(shards)
            ovf = fin & (rq * rx * (1 + 2.0 ** -40) >= FMAX_KEY)
            if ovf.any():
                st['overflow_rows'] = int(ovf.sum())
                fin = fin & ~ovf
        if not fin.all():                                      # outside the contract: FAISS answers, counted
            rows = np.nonzero(~fin)[0]
            Df, If = self.ix._faiss_index().search(q[rows], k)
            D[rows], I[rows] = Df, If
            st["nonexact_rows"] = len(rows)
        good = np.nonzero(fin)[0]
        if len(good):
            if shards is None:
                self._brute_host(q, good, k, D, I, st)
            else:
                from . import graphcanon as _gc
                from . import graphip8 as _g8
                parts = tf.replica_parts(len(good), len(shards))
                allfin = len(good) == n
                for si, sh in enumerate(shards):
                    rows = good[parts[si]]
                    if not len(rows):
                        continue
                    with torch.cuda.device(sh.dev):
                        step = tf.BATCH
                        if GRAPH and GRAPH_SPLIT and len(rows) > _gc.SPLIT_ROWS and k <= _gc.SPLIT_MAX_K \
                                and sh.N < _gc.QS_BIG_N and sh._topk_kernel() == "fused" \
                                and getattr(sh, "Xlp", None) is not None:      # r9
                            if self._run_split(sh, q, rows, k, st, D, I, allfin):
                                continue
                        for b0 in range(0, len(rows), step):
                            rb = rows[b0:b0 + step]
                            if allfin and rb[-1] - rb[0] == len(rb) - 1:     # consecutive rows: a view, no copy
                                rb = slice(int(rb[0]), int(rb[-1]) + 1)
                            qb = q[rb] if isinstance(rb, slice) else np.ascontiguousarray(q[rb])
                            if I8_SCREEN and k <= _g8.K_MAX and sh._topk_kernel() == "fused" \
                                    and getattr(sh, "Xlp", None) is not None:   # range test per row in the graph
                                out8 = self._run_i8(sh, qb, k, st)
                                if out8 is not None:
                                    D[rb], I[rb] = out8
                                    continue
                            g = None
                            if GRAPH and len(qb) <= _gc.ROWS_MAX and _gc.canon_graph_ok(sh.N, len(qb), k) and sh._topk_kernel() == "fused" \
                                    and getattr(sh, "Xlp", None) is not None \
                                    and (_gc.RANGE_IN_GRAPH or self._in_range(sh, qb)):   # in the graph; r8: range
                                                                   # test only where a graph can run
                                g = self._graph(sh, len(qb), k)
                            if g is not None:
                                Db, Ib, fl = g.run(qb)
                                st["graph_rows"] = st.get("graph_rows", 0) + len(qb)
                                if len(fl):                    # flagged rows: the non-graph exact path
                                    Df, If = self._batch(sh, np.ascontiguousarray(qb[fl]), k, st)
                                    Db[fl], If_ = Df, If
                                    Ib[fl] = If_
                                    st["graph_rows_repaired"] = st.get("graph_rows_repaired", 0) + len(fl)
                            else:
                                Db, Ib = self._batch(sh, qb, k, st)
                            D[rb], I[rb] = Db, Ib
        _qdev_clear()                                          # r12-A
        st["wall_s"] = time.perf_counter() - t0
        st["contract_met"] = st["nonexact_rows"] == 0 and not st.get("overflow_keys")   # r10
        self.ix.last_stats = st
        return D, I

    def _brute_host(self, q, rows, k, D, I, st):
        """index below one tile / not on the GPU: brute force on a device copy of the host data"""
        X = self.ix._array()
        dev = torch.device("cuda", torch.cuda.current_device())
        if self._Xdev is None or len(self._Xdev) != len(X):
            self._Xdev = torch.from_numpy(np.ascontiguousarray(X, np.float32)).to(dev)
            self._xn_host = norm64_up(self._Xdev)
        q32 = torch.from_numpy(q[rows]).to(dev)
        Db, Ib = brute(q32, self._Xdev, self._xn_host, k, "ip", st)
        D[rows], I[rows] = Db.cpu().numpy(), Ib.cpu().numpy()
        st["brute_rows"] += len(rows)

    def _batch(self, sh, q, k, st):
        tf = self.tf
        B = len(q)
        xn = self._xnorm(sh)
        q32 = torch.from_numpy(q).to(sh.dev, non_blocking=True)
        if k > tf.MAX_K or not getattr(sh, "finite", True):
            Db, Ib = brute(q32, sh.X32, xn, k, "ip", st, sh.xmax)
            st["brute_rows"] += B
            return Db.cpu().numpy(), Ib.cpu().numpy()
        sh.build_lowp(tf.PRECISION)
        clock = tf._Clock(sh.dev, st)
        qn = norm64_up(q32)
        # the fast path's input range (as _Shard.search): other finite rows -> brute force
        bad = (qn * sh.xmax > 3.0e4) | (q32.abs().amax(dim=1) > 6.0e4)
        if tf.PRECISION != "fp16" or tf.MARGIN is not None or tf.MARGIN_MULT < 1.0 or tf.BOUND != "aposteriori":
            raise ValueError("canonical mode needs the default certified filter (fp16, a-posteriori bound, margin x1)")
        qz = torch.where(bad[:, None], torch.zeros_like(q32), q32)
        qlp, qs, dq = tf.quantize(qz, "fp16", sh.DP)
        qnz = torch.where(bad, torch.zeros_like(qn), qn)
        tk = sh._topk_kernel()
        fused = (tk == "fused" and tf._HAVE_TRITON and k <= tf.MAX_K
                 and tf.effective_block(sh.N, k, tf.FUSED_BN) >= 16)
        triton_out = fused or (tk == "triton" and tf._HAVE_TRITON and tf.effective_block(sh.N, k, tf.CH) >= 16)
        bound = _bounds.combine(dq, qnz, sh.dxmax, sh.xmax, sh.d, "fp16", "fp32" if triton_out else None,
                                cut="directed")
        m2 = 2 * tf.MARGIN_MULT * bound
        m2 = torch.where(bad, torch.full_like(m2, float("-inf")), m2)   # rows for the brute force: no candidates
        clock("quantize")
        over = None
        if fused:
            try:
                from . import graphcanon as _gc9
                tf._fk.R9_QS_HOOK = _gc9.qs_pass_a                 # canonical calls only
                try:
                    r, c, _, _ = sh.cand_topk_fused(qlp, qs, k, m2, clock, st)
                finally:
                    tf._fk.R9_QS_HOOK = None
                over = sh._fused_over
            except Exception as e:  # noqa: BLE001
                if not tf._fused_failure(e):
                    raise
                sh._fused_fail(e, "canonical search")
                return self._batch(sh, q, k, st)               # the shard now runs its fallback kernel
        elif triton_out:
            r, c, _, _ = sh.cand_topk_triton(qlp, qs, k, m2, clock)
        else:
            r, c, _, _ = sh.cand_topk_torch(qlp, qs, k, m2, clock)
        clock("select")
        st["candidates"] += len(r)
        vals = canonical_values(q32, sh.X32, r, c, qn, xn, "ip", st)
        clock("rescore")
        Db, Ib, cnt = assemble(r, c, vals, B, k, "ip")
        redo = bad | (cnt < min(k, sh.N))
        if over is not None:
            redo |= over[:B]
        clock("assemble")
        rows = torch.nonzero(redo).flatten()
        if len(rows):                                          # rare: brute force for these rows
            Dr, Ir = brute(q32[rows], sh.X32, xn, k, "ip", st, sh.xmax)
            Db[rows], Ib[rows] = Dr, Ir
            st["brute_rows"] += len(rows)
            clock("fallback")
        Dn, In = self.tf._d2h(Db), self.tf._d2h(Ib)
        clock("d2h")
        return Dn, In


# ── squared L2, bounded-integer exact path  ────────────────────────────
@triton.jit
def _int8_blockmin(Q, X, QN, XN, OUT, M, N, NB, DP: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr,
                   BK: tl.constexpr):
    pid = tl.program_id(0)
    nm = tl.cdiv(M, BM); pm = pid % nm; pn = pid // nm
    rm = pm * BM + tl.arange(0, BM); rn = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.int32)
    for k0 in range(0, DP, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(Q + rm.to(tl.int64)[:, None] * DP + rk[None, :], mask=(rm[:, None] < M) & (rk[None, :] < DP), other=0)
        b = tl.load(X + rn.to(tl.int64)[None, :] * DP + rk[:, None], mask=(rn[None, :] < N) & (rk[:, None] < DP), other=0)
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
    qn = tl.load(QN + rm, mask=rm < M, other=0)
    xn = tl.load(XN + rn, mask=rn < N, other=0)
    dist = qn[:, None] + xn[None, :] - 2 * acc
    dist = tl.where(rn[None, :] < N, dist, 2147483647)
    tl.store(OUT + rm.to(tl.int64) * NB + pn, tl.min(dist, axis=1).to(tl.float32), mask=rm < M)


@triton.jit
def _int8_blockmin_tma(qd, xd, QN, XN, OUT, M, N, NB, NUM_SMS: tl.constexpr, DP: tl.constexpr, BN: tl.constexpr,
                       BM: tl.constexpr, BK: tl.constexpr):
    start = tl.program_id(0); nm = tl.cdiv(M, BM); nt = nm * NB; nk = tl.cdiv(DP, BK)
    here = nt // NUM_SMS
    if start < nt % NUM_SMS:
        here += 1
    tile = start - NUM_SMS; ki = -1; pm = 0; pn = 0
    acc = tl.zeros((BM, BN), tl.int32)
    for _ in range(0, nk * here):
        ki = tl.where(ki == nk - 1, 0, ki + 1)
        if ki == 0:
            tile += NUM_SMS; pm = tile % nm; pn = tile // nm
        a = tl._experimental_descriptor_load(qd, [pm * BM, ki * BK], [BM, BK], tl.int8)
        b = tl._experimental_descriptor_load(xd, [pn * BN, ki * BK], [BN, BK], tl.int8)
        acc = tl.dot(a, b.T, acc, out_dtype=tl.int32)
        if ki == nk - 1:
            rm = pm * BM + tl.arange(0, BM); rn = pn * BN + tl.arange(0, BN)
            qn = tl.load(QN + rm, mask=rm < M, other=0)
            xn = tl.load(XN + rn, mask=rn < N, other=0)
            dist = qn[:, None] + xn[None, :] - 2 * acc
            dist = tl.where(rn[None, :] < N, dist, 2147483647)
            tl.store(OUT + rm.to(tl.int64) * NB + pn, tl.min(dist, axis=1).to(tl.float32), mask=rm < M)
            acc = tl.zeros((BM, BN), tl.int32)


@triton.jit
def _group_min(BLK, GM, M, NB, NG, G: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    rr = tl.program_id(0) * BR + tl.arange(0, BR)
    cc = tl.program_id(1) * BC + tl.arange(0, BC)
    v = tl.load(BLK + rr.to(tl.int64)[:, None] * NB + cc[None, :], mask=(rr[:, None] < M) & (cc[None, :] < NB),
                other=float("inf"))
    mn = tl.min(tl.reshape(v, (BR, BC // G, G)), axis=2)
    gg = tl.program_id(1) * (BC // G) + tl.arange(0, BC // G)
    tl.store(GM + rr.to(tl.int64)[:, None] * NG + gg[None, :], mn, mask=(rr[:, None] < M) & (gg[None, :] < NG))


@triton.jit
def _int8_sparse(Q, X, QN, XN, THR, PR, WJ, WS, WC, R, C, S, CNT, N, CAP, DP: tl.constexpr, BN: tl.constexpr,
                 BK: tl.constexpr, GR: tl.constexpr):
    w = tl.program_id(0); j = tl.load(WJ + w); s0 = tl.load(WS + w); cnt = tl.load(WC + w)
    ir = tl.arange(0, GR); mr = ir < cnt
    rr = tl.load(PR + s0 + ir, mask=mr, other=0)
    rn = j * BN + tl.arange(0, BN)
    acc = tl.zeros((GR, BN), tl.int32)
    for k0 in range(0, DP, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(Q + rr.to(tl.int64)[:, None] * DP + rk[None, :], mask=mr[:, None] & (rk[None, :] < DP), other=0)
        b = tl.load(X + rn.to(tl.int64)[None, :] * DP + rk[:, None], mask=(rn[None, :] < N) & (rk[:, None] < DP), other=0)
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
    qn = tl.load(QN + rr, mask=mr, other=0); xn = tl.load(XN + rn, mask=rn < N, other=0)
    dist = qn[:, None] + xn[None, :] - 2 * acc
    threshold = tl.load(THR + rr, mask=mr, other=float("-inf"))
    hit = (dist.to(tl.float32) <= threshold[:, None]) & mr[:, None] & (rn[None, :] < N)
    n = tl.sum(tl.sum(hit.to(tl.int32), axis=1), axis=0)
    if n > 0:                                         # one reservation per program
        base = tl.atomic_add(CNT, n.to(tl.int64), sem="relaxed")
        hf = tl.reshape(hit.to(tl.int64), (GR * BN,)); pos = base + tl.cumsum(hf, 0) - 1
        valid = tl.reshape(hit, (GR * BN,)) & (pos < CAP)
        rv = tl.reshape(rr[:, None] + tl.zeros((GR, BN), tl.int32), (GR * BN,))
        cv = tl.reshape(rn[None, :] + tl.zeros((GR, BN), tl.int32), (GR * BN,))
        dv = tl.reshape(dist, (GR * BN,))
        tl.store(R + pos, rv, mask=valid); tl.store(C + pos, cv, mask=valid); tl.store(S + pos, dv, mask=valid)


def _work_items(hr, hb, M, gr=16):
    o = torch.argsort(hb * M + hr); hr, hb = hr[o], hb[o]
    nb = int(hb.max()) + 1
    counts = torch.bincount(hb, minlength=nb); starts = torch.cumsum(counts, 0) - counts
    position = torch.arange(len(hb), device=hb.device) - starts[hb]
    ws = torch.nonzero(position % gr == 0).flatten()
    wj = hb[ws].to(torch.int32).contiguous()
    wc = torch.minimum(counts[hb[ws]] - position[ws], torch.full_like(ws, gr)).to(torch.int32).contiguous()
    return hr.to(torch.int32).contiguous(), wj, ws.to(torch.int32).contiguous(), wc


def uint8_valued(a):
    """every entry an exact integer in [0, 255] (numpy or torch, any float dtype)"""
    if isinstance(a, np.ndarray):
        return bool(np.isfinite(a).all() and (a >= 0).all() and (a <= 255).all() and (a == np.floor(a)).all())
    return bool((torch.isfinite(a) & (a >= 0) & (a <= 255) & (a == torch.floor(a))).all())


GRAPH_L2 = True            # integer-domain batches of <= graphl2.ROWS_MAX rows, k <= graphl2.K_MAX as one captured
                           # CUDA graph per (rows, k) (graphl2.py); flagged rows are recomputed by _int8
INT8_TMA = "auto"          # stage-1 kernel of the integer path: True (Hopper TMA) | False | "auto" (TMA on sm_90+)
INT8_BN = 256
INT8_MAX_PAIRS = 1 << 27
L2_I8 = True               # real-valued L2 screen with exact INT8 block minima (Lemma L2C8)
L2_I8_D = 1024             # from this width (d <= l2i8.D8_MAX)
L2_SCREEN = True           # real-valued rows through the certified fp16 L2 screen (else brute())


class CanonicalL2:
    """canonical squared-L2 top-k for a TwinFlat GpuIndexFlatL2 `ix` (module `tf`). Integer domain: exact INT8 path;
    otherwise the certified brute force."""

    def __init__(self, tf, ix):
        self.tf, self.ix = tf, ix
        self.dev = None
        self.ready = False
        self._graphs = {}
        self.graph_notes = {}

    def _graph(self, M, k):
        """the captured integer-domain batch for (M, k), or None (then _int8 answers)"""
        from . import graphl2 as _gl
        key = (M, k)
        if key not in self._graphs:
            g = None
            if M <= _gl.ROWS_MAX and k <= _gl.K_MAX:
                try:
                    g = _gl.GraphCanonL2(self, M, k)
                    self.graph_notes[str(key)] = "captured"
                except Exception as e:  # noqa: BLE001  (no graph: the non-graph path answers; never a wrong row)
                    if self.tf._alloc_failure(e):
                        torch.cuda.empty_cache()
                    self.graph_notes[str(key)] = f"not captured: {type(e).__name__}: {str(e)[:200]}"
            self._graphs[key] = g
        return self._graphs[key]

    def _build(self):
        X = self.ix._array() if hasattr(self.ix, "_array") else None
        if X is None:
            raise RuntimeError("canonical L2: index data unavailable")
        self.Xhost = X
        self.N, self.d = X.shape
        self.dev = torch.device("cuda", torch.cuda.current_device())
        self._X32 = None
        self.int_ok = 1 <= self.d <= 128 and 0 < self.N < (1 << 31)
        if self.int_ok:
            self.DP = triton.cdiv(self.d, 32) * 32
            self.Xi = torch.zeros((self.N, self.DP), dtype=torch.int8, device=self.dev)
            self.xnorm = torch.empty(self.N, dtype=torch.int32, device=self.dev)
            for a in range(0, self.N, 1 << 20):              # domain check and centred int8 copy, chunk by chunk
                z = torch.from_numpy(np.ascontiguousarray(X[a:a + (1 << 20)], np.float32)).to(self.dev)
                if not uint8_valued(z):
                    self.int_ok = False
                    break
                self.Xi[a:a + len(z), :self.d] = (z.to(torch.int16) - 128).to(torch.int8)
                xi = self.Xi[a:a + len(z)].to(torch.int32)
                self.xnorm[a:a + len(z)] = (xi * xi).sum(1).to(torch.int32)
                del z, xi
            if not self.int_ok:
                del self.Xi, self.xnorm
                torch.cuda.empty_cache()
        if self.int_ok:
            self.cap = 0; self.R = self.C = self.S = None
            self.counter = torch.zeros(1, dtype=torch.int64, device=self.dev)
            from . import _fused as _fk
            self.fk = _fk
            self.cutbuf = _fk.CutBuf(self.dev)
            self.tma = (INT8_TMA is True or (INT8_TMA == "auto" and torch.cuda.get_device_capability(self.dev)[0] >= 9))
        self.ready = True

    def _screen(self):
        """an fp16 L2 screen shard (l2._ShardL2) holding the index, or None (then brute() answers)"""
        if getattr(self, "_sh", None) is None:
            self._sh = False
            try:
                from . import l2 as _l2
                if not (L2_SCREEN and self.tf._HAVE_TRITON and _l2.block_min is not None):
                    raise RuntimeError("no Triton L2 kernels")
                sh = _l2._ShardL2(self.dev.index if self.dev.index is not None else torch.cuda.current_device(),
                                  np.ascontiguousarray(self.Xhost, np.float32))
                if not sh.finite or sh.N == 0:
                    raise RuntimeError("index not finite")
                with torch.cuda.device(sh.dev):
                    sh.build_lowp("fp16")
                if not getattr(sh, "fp16_normal_ok", True):
                    raise RuntimeError("fp16 copy not normal")
                self._sh = sh
                self._X32 = sh.X32
                self._i8 = None                                # int8 copy for the screen
                from . import l2i8 as _i8m
                if L2_I8 and L2_I8_D <= sh.d <= _i8m.D8_MAX:
                    DP8 = -(-sh.d // 128) * 128
                    X8 = torch.zeros((sh.N, DP8), dtype=torch.int8, device=sh.dev)
                    sx = torch.empty(sh.N, dtype=torch.float32, device=sh.dev)
                    Rm = 0.0
                    for a in range(0, sh.N, 1 << 18):
                        c8, s8, r8, _ = _i8m.quantize_rows(sh.X32[a:a + (1 << 18)], DP8)
                        X8[a:a + len(c8)] = c8; sx[a:a + len(c8)] = s8; Rm = max(Rm, float(r8.max()))
                        del c8, r8
                    if _i8m.scales_ok(sx):
                        self._i8 = {"X8": X8, "sx": sx, "R": Rm * (1.0 + 2.0 ** -40), "DP8": DP8}
                    else:
                        del X8, sx
                self.xn = norm64_up(sh.X32) if sh.N <= (1 << 22) else torch.cat(
                    [norm64_up(sh.X32[a:a + (1 << 21)]) for a in range(0, sh.N, 1 << 21)])
            except Exception as e:  # noqa: BLE001  (no screen: brute() answers; never a wrong row)
                self.screen_note = f"{type(e).__name__}: {str(e)[:200]}"
                torch.cuda.empty_cache()
        return self._sh or None

    def _l2screen(self, q, k, st):
        """canonical squared-L2 top-k of finite rows q (numpy fp32) through the certified fp16 screen
        (Lemma L2C, CHANGES_r11.md); rows the screen cannot take are answered by brute()"""
        from . import l2 as _l2
        from . import l2arith as _arith
        from .core import effective_block, fp16_normal
        T = self.tf; sh = self._sh
        if not sh:                                             # screen disabled by the probe: brute force
            q32 = q if torch.is_tensor(q) else torch.from_numpy(np.ascontiguousarray(q)).to(self.dev)   # r12-A
            Dt, It = brute(q32, self._x32(), self.xn, k, "l2", st)
            st["brute_rows"] += len(q)
            return Dt.cpu().numpy(), It.cpu().numpy()
        B, d, N = len(q), sh.d, sh.N
        q32 = q if torch.is_tensor(q) else torch.from_numpy(np.ascontiguousarray(q)).to(sh.dev)   # r12-A
        qn = norm64_up(q32)
        qnF = _arith.faiss_sqnorms(q32)
        bad = (q32.abs().amax(dim=1) > 6.0e4) | ((qn + sh.xmax) ** 2 > 1e37) | ~torch.isfinite(qnF)
        qz = torch.where(bad[:, None], torch.zeros_like(q32), q32)
        qnz = torch.where(bad, torch.zeros_like(qn), qn)
        qnFz = torch.where(bad, torch.zeros_like(qnF), qnF)
        q16 = torch.zeros((B, sh.DP), dtype=torch.float16, device=sh.dev)
        q16[:, :d] = fp16_normal(qz.half())
        dq = (q16[:, :d].double() - qz.double()).norm(dim=1) * T.UP64
        E_g, _ = _bounds.l2_terms(dq, qnz, sh.dxmax, sh.xmax, d)
        u = 2.0 ** -24
        gam = gamma(d + 4, u)
        Qi, Xi = qnz * (1.0 + gam), sh.xmax * (1.0 + gam)
        E_c = E_g + gam * Xi * Xi * (1.0 + gam) + 2.0 * (d + 4) * 2.0 ** -149    # Lemma L2C (i)
        m = (E_c + 1.0001 * u * (Qi + Xi) ** 2 + 2.0 ** -148) * _bounds.SLACK   # Lemma L2C (ii)
        ch = effective_block(N, k, T.CH)
        BN = min(ch, 256)
        i8 = getattr(self, "_i8", None)
        E8 = None
        if i8 is not None:                                     # exact INT8 block minima
            from . import l2i8 as _i8m
            q8, sq, rho, qhn = _i8m.quantize_rows(qz, i8["DP8"])
            okq = (sq >= 2.0 ** -50) & (sq <= 2.0 ** 50)
            bad = bad | ~okq
            qz = torch.where(bad[:, None], torch.zeros_like(qz), qz)
            R8 = i8["R"]
            uf = (d + 4) * 2.0 ** -149
            E8 = (2.0 * (rho * Xi + qhn * R8) + 2.0 * 2.0001 * u * qhn * (Xi + R8) + gam * Xi * Xi * (1.0 + gam) + uf
                  + u * (Xi * Xi * (1.0 + gam) + uf + 2.0 * qhn * (Xi + R8) * (1.0 + 2.0001 * u)) + 2.0 ** -149) * _bounds.SLACK   # Lemma L2C8 (i)
            m = (0.5 * (E8 + torch.maximum(E8, E_c)) + 1.0001 * u * (Qi + Xi) ** 2 + 2.0 ** -148) * _bounds.SLACK   # Lemma L2C8 (ii)
            blk = _i8m.block_min_i8(q8, sq, i8["X8"], i8["sx"], sh.xnF, N, BN)
            st["l2_screen"] = "int8"
        else:
            blk = _l2.block_min(q16, sh.xsrc, sh.xnF, N, BN)
        blk_raw = blk
        if not getattr(self, "_probed", False):                # Assumption probe (first call), as calibrate()
            self._probed = True
            pr = torch.nonzero(~bad).flatten()[:128]
            if len(pr):
                xx = torch.cat([(sh.X32[a:a + (1 << 18)].double() ** 2).sum(1) for a in range(0, N, 1 << 18)])
                gm = torch.empty((len(pr), blk_raw.shape[1]), dtype=torch.float64, device=sh.dev)
                q64 = qz[pr].double()
                nbk = blk_raw.shape[1]
                step = (1 << 18) // BN * BN
                for a in range(0, N, step):
                    G = xx[a:a + step][None, :] - 2.0 * (q64 @ sh.X32[a:a + step].double().T)
                    padc = (-G.shape[1]) % BN
                    if padc:
                        G = torch.cat([G, torch.full((len(pr), padc), float("inf"), dtype=G.dtype, device=G.device)], 1)
                    gm[:, a // BN:a // BN + G.shape[1] // BN] = G.view(len(pr), -1, BN).amin(2)
                # |g^ block min - exact block min| <= E_c + fp64 slack (gamma_{d+2}(2^-53) (Q + X)^2)
                fslack = gamma(d + 2, 2.0 ** -53) * 4.0 * (Qi[pr] + Xi) ** 2
                tol = (E8 if E8 is not None else E_c)[pr] + fslack
                viol = int(((blk_raw[pr, :nbk].double() - gm).abs() > tol[:, None]).sum())
                if E8 is not None:                             # the fp16 sparse pass's kernel too
                    b16 = _l2.block_min(q16[pr].contiguous(), sh.xsrc, sh.xnF, N, BN)
                    viol += int(((b16[:, :nbk].double() - gm).abs() > (E_c[pr] + fslack)[:, None]).sum())
                st["l2_probe_viol"] = viol
                if viol:
                    self._sh = False
                    self.screen_note = f"probe: {viol} block minima outside the bound"
                    Dt, It = brute(q32, sh.X32, self.xn, k, "l2", st)
                    st["brute_rows"] += B
                    return Dt.cpu().numpy(), It.cpu().numpy()
        gq = ch // BN
        if gq > 1:
            nb = blk.shape[1]
            pad = (-nb) % gq
            if pad:
                blk = torch.cat([blk, torch.full((B, pad), float("inf"), device=sh.dev)], 1)
            blk = blk.view(B, -1, gq).amin(2)
        if blk.shape[1] < k:                                   # too few disjoint witnesses: brute force
            Dt, It = brute(q32, sh.X32, self.xn, k, "l2", st)
            st["brute_rows"] += B
            return Dt.cpu().numpy(), It.cpu().numpy()
        tau = torch.topk(blk, k, dim=1, largest=False).values[:, -1].double()
        thr32 = T.l2_cut_up(tau, qnFz, 2.0 * m)                # >= tau + 2 m (directed)
        thr32 = torch.where(bad | torch.isnan(thr32), torch.full_like(thr32, float("-inf")), thr32).contiguous()
        r, c = _l2.sparse_pairs(sh.thr_l2, q16, sh.xsrc, sh.xnF, N, thr32, blk_raw, BN)
        if len(r) > T.MAX_CAND_PER_BATCH:
            raise T.CandidateOverflow(f"{len(r)} candidate pairs for {B} rows")
        r, c = r.long(), c.long()
        st["candidates"] += len(r)
        vals = canonical_values(q32, sh.X32, r, c, qn, self.xn, "l2", st)
        Db, Ib, cnt = assemble(r, c, vals, B, k, "l2")
        redo = torch.nonzero(bad | (cnt < min(k, N))).flatten()
        if len(redo):
            Dr, Ir = brute(q32[redo], sh.X32, self.xn, k, "l2", st)
            Db[redo], Ib[redo] = Dr, Ir
            st["brute_rows"] += len(redo)
        st["screen_rows"] = st.get("screen_rows", 0) + B
        return self.tf._d2h(Db), self.tf._d2h(Ib)

    def _x32(self):
        """device fp32 copy for the brute force (built at first use only)"""
        if self._X32 is None:
            self._X32 = torch.from_numpy(np.ascontiguousarray(self.Xhost, np.float32)).to(self.dev)
            self.xn = norm64_up(self._X32)
        return self._X32

    def search(self, x, k):
        t0 = time.perf_counter()
        if not self.ready:
            self._build()
        q = np.ascontiguousarray(x, dtype=np.float32)
        n = len(q)
        st = {"queries": n, "k": k, "tie_order": "canonical", "path": "canonical_l2", "nonexact_rows": 0,
              "brute_rows": 0, "escalated": 0, "candidates": 0}
        D = np.empty((n, k), np.float32); I = np.empty((n, k), np.int64)
        _qdev_clear()                                          # never reuse a copy across calls
        fin = _row_finite(q)                                   # r11-D
        if n:                                                  # (||q|| + max||x||)^2 can overflow fp32: not covered
            rq = _row_norms_up(q, fin)                         # r11-D (GPU)
            rx = 255.0 * math.sqrt(self.d) * (1 + 2.0 ** -40) if self.int_ok else (float(self.xn.max()) if self._x32() is not None and len(self.xn) else 0.0)   # int domain: ||x|| <= 255 sqrt(d)
            ovf = fin & (np.square(rq + rx) * (1 + 2.0 ** -40) >= FMAX_KEY)
            if ovf.any():
                st['overflow_rows'] = int(ovf.sum())
                fin = fin & ~ovf
        if not fin.all():
            rows = np.nonzero(~fin)[0]
            Df, If = self.ix._faiss_index().search(q[rows], k) if hasattr(self.ix, "_faiss_index") else \
                self.tf.IndexFlatL2.search(self.ix, q[rows], k)
            D[rows], I[rows] = Df, If
            st["nonexact_rows"] = len(rows)
        good = np.nonzero(fin)[0]
        allfin = len(good) == n
        gl = GRAPH_L2 and self.int_ok and k <= self.N
        if len(good) and gl:                                   # captured batches; domain test per row on the GPU
            use_int = None
            for b0 in range(0, len(good), self.tf.BATCH):
                rb = slice(b0, min(n, b0 + self.tf.BATCH)) if allfin else good[b0:b0 + self.tf.BATCH]
                qb = q[rb] if allfin else np.ascontiguousarray(q[rb])
                g = self._graph(len(qb), k)
                if g is None:
                    if use_int is None:
                        use_int = uint8_valued(q[good])
                    if use_int:
                        Db, Ib = self._int8(qb, k, st)
                    else:
                        q32 = torch.from_numpy(np.ascontiguousarray(qb)).to(self.dev)
                        Dt, It = brute(q32, self._x32(), self.xn, k, "l2", st)
                        Db, Ib = Dt.cpu().numpy(), It.cpu().numpy()
                        st["brute_rows"] += len(qb)
                    D[rb], I[rb] = Db, Ib
                    continue
                Db, Ib, fl = g.run(qb)
                st["graph_rows"] = st.get("graph_rows", 0) + len(qb)
                out = np.nonzero(fl & 8)[0]                    # outside the integer domain: certified brute force
                rep = np.nonzero((fl != 0) & ((fl & 8) == 0))[0]   # other flags: the non-graph integer path
                if len(rep):
                    Df, If = self._int8(np.ascontiguousarray(qb[rep]), k, st)
                    Db[rep], Ib[rep] = Df, If
                    st["graph_rows_repaired"] = st.get("graph_rows_repaired", 0) + len(rep)
                if len(out):
                    q32 = torch.from_numpy(np.ascontiguousarray(qb[out])).to(self.dev)
                    Dt, It = brute(q32, self._x32(), self.xn, k, "l2", st)
                    Db[out], Ib[out] = Dt.cpu().numpy(), It.cpu().numpy()
                    st["brute_rows"] += len(out)
                D[rb], I[rb] = Db, Ib
            st["path"] = "canonical_l2_int8_graph"
        elif len(good):
            use_int = self.int_ok and k <= self.N and uint8_valued(q if allfin else q[good])   # lazy, no copy
            scr = None if use_int or k > self.tf.MAX_K else self._screen()      # r11-B
            st["path"] = "canonical_l2_int8" if use_int else ("canonical_l2_screen" if scr is not None
                                                             else "canonical_l2_brute")
            qd = _qdev(q) if scr is not None and allfin else None             # r12-A
            for b0 in range(0, len(good), self.tf.BATCH):
                rb = good[b0:b0 + self.tf.BATCH]
                if use_int:
                    Db, Ib = self._int8(q[rb], k, st)
                elif scr is not None:
                    try:
                        with torch.cuda.device(scr.dev):
                            Db, Ib = self._l2screen(qd[b0:b0 + self.tf.BATCH] if qd is not None and qd.device == scr.dev
                                                    else q[rb], k, st)
                    except self.tf.CandidateOverflow:
                        q32 = torch.from_numpy(q[rb]).to(self.dev)
                        Dt, It = brute(q32, self._x32(), self.xn, k, "l2", st)
                        Db, Ib = Dt.cpu().numpy(), It.cpu().numpy()
                        st["brute_rows"] += len(rb)
                else:
                    q32 = torch.from_numpy(q[rb]).to(self.dev)
                    X32 = self._x32()
                    Dt, It = brute(q32, X32, self.xn, k, "l2", st)
                    Db, Ib = Dt.cpu().numpy(), It.cpu().numpy()
                    st["brute_rows"] += len(rb)
                D[rb], I[rb] = Db, Ib
        _qdev_clear()                                          # r12-A
        st["wall_s"] = time.perf_counter() - t0
        st["contract_met"] = st["nonexact_rows"] == 0 and not st.get("overflow_keys")   # r10
        self.ix.last_stats = st
        return D, I

    def _ensure(self, cap):
        cap = int(cap)
        if cap > INT8_MAX_PAIRS:
            raise RuntimeError(f"{cap} candidate pairs exceed INT8_MAX_PAIRS")
        if self.R is None or self.cap < cap:
            self.R = self.C = self.S = None
            self.R = torch.empty(cap, dtype=torch.int32, device=self.dev)
            self.C = torch.empty(cap, dtype=torch.int32, device=self.dev)
            self.S = torch.empty(cap, dtype=torch.int32, device=self.dev)
            self.cap = cap

    def _blocks(self, qi, qn, bn):
        m = len(qi); nb = triton.cdiv(self.N, bn)
        out = torch.empty((m, nb), dtype=torch.float32, device=self.dev)
        if self.tma:
            from triton.tools.experimental_descriptor import create_2d_tma_descriptor
            bm, bk = 128, 128
            qd = create_2d_tma_descriptor(qi.data_ptr(), m, self.DP, bm, bk, 1)
            xd = create_2d_tma_descriptor(self.Xi.data_ptr(), self.N, self.DP, bn, bk, 1)
            nsm = torch.cuda.get_device_properties(self.dev).multi_processor_count
            grid = (min(nsm, triton.cdiv(m, bm) * nb),)
            _int8_blockmin_tma[grid](qd, xd, qn, self.xnorm, out, m, self.N, nb, NUM_SMS=nsm, DP=self.DP, BN=bn,
                                     BM=bm, BK=bk, num_warps=8, num_stages=2)   # 2 stages (27% faster)
        else:
            _int8_blockmin[(triton.cdiv(m, 64) * nb,)](qi, self.Xi, qn, self.xnorm, out, m, self.N, nb, DP=self.DP,
                                                      BN=bn, BM=64, BK=128 if self.DP % 128 == 0 else 32,
                                                      num_warps=4, num_stages=3)
        return out

    def _int8(self, q, k, st):
        m = len(q)
        qi = torch.zeros((m, self.DP), dtype=torch.int8, device=self.dev)
        qi[:, :self.d] = (torch.from_numpy(q).to(self.dev).to(torch.int16) - 128).to(torch.int8)
        qq = qi.to(torch.int32); qn = (qq * qq).sum(1).to(torch.int32).contiguous(); del qq
        bn = INT8_BN
        while bn > 32 and self.N // bn < k:
            bn //= 2
        blocks = self._blocks(qi, qn, bn); nb = blocks.shape[1]
        group = 32
        while group > 1 and triton.cdiv(nb, group) < k:
            group //= 2
        if nb < k:                                    # too few disjoint witnesses: every block is a hit
            threshold = torch.full((m,), float("inf"), dtype=torch.float32, device=self.dev)
        else:
            ng = triton.cdiv(nb, group); gm = torch.empty((m, ng), dtype=torch.float32, device=self.dev)
            _group_min[(triton.cdiv(m, 4), triton.cdiv(nb, 1024))](blocks, gm, m, nb, ng, G=group, BR=4, BC=1024,
                                                                   num_warps=4)
            threshold = torch.topk(gm, k, dim=1, largest=False).values[:, -1].contiguous()
        self.cutbuf.ensure(1 << 20)
        hr, hb, _ = self.fk.extract((-blocks).contiguous(), (-threshold).contiguous(), self.cutbuf)
        hr, hb = hr.long(), hb.long()
        if not len(hr):
            raise RuntimeError("canonical L2: no block reaches the threshold")
        pr, wj, ws, wc = _work_items(hr, hb, m, 16)
        self._ensure(min(INT8_MAX_PAIRS, max(1 << 20, m * k * 4)))
        BK = 128 if self.DP % 128 == 0 else 32
        for _ in range(3):
            self.counter.zero_()
            _int8_sparse[(len(ws),)](qi, self.Xi, qn, self.xnorm, threshold, pr, wj, ws, wc, self.R, self.C, self.S,
                                     self.counter, self.N, self.cap, DP=self.DP, BN=bn, BK=BK, GR=16, num_warps=4,
                                     num_stages=3)
            count = int(self.counter.item())
            if count <= self.cap:
                break
            self._ensure(min(INT8_MAX_PAIRS, max(count, int(count * 1.25) + 1024)))
        else:
            raise RuntimeError("canonical L2: candidate capacity")
        r, c, dd = self.R[:count].long(), self.C[:count].long(), self.S[:count]
        st["candidates"] += count
        if bool(((dd < 0) | (dd > self.d * 65025)).any()):
            raise RuntimeError("canonical L2: invalid integer distance")
        perrow = torch.bincount(r, minlength=m)
        if bool((perrow < k).any()):
            raise RuntimeError("canonical L2: a row has fewer than k candidates")
        radix = self.d * 65025 + 1
        if m * radix * self.N < (1 << 62):
            key = (r * radix + dd.long()) * self.N + c
            o = torch.argsort(key)
        else:
            o = torch.argsort(c, stable=True); o = o[torch.argsort(dd[o], stable=True)]; o = o[torch.argsort(r[o], stable=True)]
        rr, cc, ds = r[o], c[o], dd[o]
        first = torch.searchsorted(rr, torch.arange(m, device=self.dev))
        rank = torch.arange(count, device=self.dev) - first[rr]; keep = rank < k
        D = torch.empty((m, k), dtype=torch.float32, device=self.dev); I = torch.empty((m, k), dtype=torch.int64, device=self.dev)
        D[rr[keep], rank[keep]] = ds[keep].float(); I[rr[keep], rank[keep]] = cc[keep]
        return self.tf._d2h(D), self.tf._d2h(I)
