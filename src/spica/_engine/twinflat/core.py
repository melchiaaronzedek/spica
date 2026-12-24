"""Device-agnostic pieces of twinflat (plain torch; testable on CPU)."""
import os

import numpy as np
import torch

# ── fp16 operands of the tensor-core kernels are kept normal or zero ─────────────────
# The node bound (axiom X4) is stated for normal fp16 operands; published models leave open whether a product with a
# subnormal factor is aligned on its exponent field (then the bound can fail, GAPS G3). Every fp16 copy the engine
# hands to a tensor-core kernel (index copy, query rows) therefore goes through fp16_normal(): an element whose fp16
# rounding is a nonzero subnormal (0 < |h| < 2^-14) is replaced by
#   "snap"  the nearer of 0 and +-2^-14 (|h| >= 2^-15 -> +-2^-14)      (default; extra rounding error <= 2^-15)
#   "flush" 0                                                           (extra rounding error < 2^-14)
#   "off"   itself (the behaviour)
# The certificate uses the MEASURED norms ||copy - v|| of the copy actually stored (quantize(), TieEmu.bound, the
# graph pipeline), so the larger input rounding is inside E_in; lowp_exact / exact16 stay elementwise tests of the
# stored copy. The a-priori input bound (bounds.apriori_dnorm) uses FP16_IN_FLOOR[mode] per element instead of 2^-25.
FP16_NORMAL = os.environ.get("TWINFLAT_FP16_NORMAL", "snap")
FP16_MIN_NORMAL = 2.0 ** -14
FP16_IN_FLOOR = {"off": 2.0 ** -25, "snap": 2.0 ** -15 + 2.0 ** -25, "flush": 2.0 ** -14}
# per-element absolute input error where the relative bound u_h |v| does not hold: |fl16(v) - v| <= 2^-25 (subnormal
# result), plus |snap(h) - h| <= 2^-15, or |flush(h) - h| = |h| < 2^-14 - 2^-25


def fp16_normal(h, mode=None):
    """h: fp16 tensor. Returns h with every nonzero subnormal element replaced as FP16_NORMAL says (a new tensor;
    h itself when the mode is "off" or h is not fp16). Elementwise torch operations only (no host sync), so it can
    run inside a captured CUDA graph. NaN and zero elements (either sign) are returned unchanged."""
    mode = mode or FP16_NORMAL
    if mode == "off" or h.dtype != torch.float16:
        return h
    a = h.abs()
    sub = (a < FP16_MIN_NORMAL) & (a > 0)                  # zeros (either sign) and NaN stay as they are
    z = torch.zeros_like(h)
    if mode == "flush":
        return torch.where(sub, z, h)
    if mode != "snap":
        raise ValueError(f"TWINFLAT_FP16_NORMAL = {mode!r}")
    up = torch.copysign(torch.full_like(h, FP16_MIN_NORMAL), h)
    return torch.where(sub, torch.where(a >= 0.5 * FP16_MIN_NORMAL, up, z), h)


def fp16_subnormal_count(v):
    """number of elements of v (fp32 or fp16) whose fp16 rounding is a nonzero subnormal (host sync: build time only)"""
    a = v.to(torch.float16).abs()
    return int(((a > 0) & (a < FP16_MIN_NORMAL)).sum())


def sortable_desc(s):
    """int64 key, increasing as the fp32 score decreases (-0.0 and +0.0 get the same key, as they compare equal)"""
    i = (s.float() + 0.0).contiguous().view(torch.int32).to(torch.int64)
    f = torch.where(i >= 0, i, i ^ 0x7FFFFFFF)          # monotone in s, range [-2^31, 2^31)
    return 0x7FFFFFFF - f                                # in [0, 2^32)


def order_pairs(r, c, s):
    """permutation sorting pairs by (row asc, score desc, column asc)"""
    if len(r) == 0:
        return torch.zeros(0, dtype=torch.long, device=r.device)
    o = torch.argsort(c, stable=True)
    key = (r[o].to(torch.int64) << 32) | sortable_desc(s[o])
    return o[torch.argsort(key, stable=True)]


def assemble(r, c, s, B, k):
    """r, c, s: candidate rows, columns and exact scores (any order). Returns
    D (B x k) best first with ties listed by ascending column, I (B x k) (-1.0 / -1 where a row has < k pairs),
    amb (B,) bool: rows whose answer depends on how equal scores are ordered -- two equal scores inside the first k
    positions, or the k-th equal to the (k+1)-th -- and the sorted (r, c, s, rank)."""
    dev = r.device
    o = order_pairs(r, c, s)
    r, c, s = r[o], c[o], s[o]
    D = torch.full((B, k), -1.0, dtype=torch.float32, device=dev)
    I = torch.full((B, k), -1, dtype=torch.long, device=dev)
    amb = torch.zeros(B, dtype=torch.bool, device=dev)
    if len(r) == 0:
        return D, I, amb, (r, c, s, r)
    first = torch.searchsorted(r, torch.arange(B, device=dev, dtype=r.dtype))
    rank = torch.arange(len(r), device=dev) - first[r]
    kk = rank < k
    D[r[kk], rank[kk]] = s[kk]
    I[r[kk], rank[kk]] = c[kk]
    if len(r) > 1:
        eq = (r[1:] == r[:-1]) & (s[1:] == s[:-1]) & (rank[1:] <= k)   # pair (j-1, j), j <= k
        amb[r[1:][eq]] = True
    return D, I, amb, (r, c, s, rank)


def effective_block(n, k, ch):
    """largest power-of-two block width <= ch such that the index holds at least k full blocks"""
    w = ch
    while w > 1 and n // w < k:
        w //= 2
    return w


def faiss_contract_threshold(D, I, thr):
    """FAISS's top-k with every entry whose fp32 score s fails s >= thr blanked to (-1.0, -1): what TwinFlat returns in
    threshold mode. The comparison is in float64 (Python scalar semantics: float32(s) >= t exactly), not in float32
    as NumPy 1.x array-vs-scalar comparison would do (that rounds t to float32 first)."""
    D = D.copy(); I = I.copy()
    low = ~(D.astype(np.float64) >= float(thr))
    D[low], I[low] = -1.0, -1
    return D, I


def assemble64(r, c, s64, B, k):
    """as assemble() for float64 scores: order (row asc, score desc, column asc); D holds the scores rounded to
    fp32; ties are resolved by ascending id, so no row is ambiguous"""
    dev = r.device
    D = torch.full((B, k), -1.0, dtype=torch.float32, device=dev)
    I = torch.full((B, k), -1, dtype=torch.long, device=dev)
    if len(r) == 0:
        return D, I
    o = torch.argsort(c, stable=True)
    o = o[torch.argsort(-s64[o], stable=True)]
    o = o[torch.argsort(r[o], stable=True)]
    r, c, s64 = r[o], c[o], s64[o]
    first = torch.searchsorted(r, torch.arange(B, device=dev, dtype=r.dtype))
    rank = torch.arange(len(r), device=dev) - first[r]
    kk = rank < k
    D[r[kk], rank[kk]] = s64[kk].float()
    I[r[kk], rank[kk]] = c[kk]
    return D, I


def dot64(q32, X32, r, c, chunk=1 << 20):
    """float64 inner products of pairs (products of fp32 values are exact in fp64; one fp64 summation)"""
    out = torch.empty(len(r), dtype=torch.float64, device=q32.device)
    for a in range(0, len(r), chunk):
        out[a:a + chunk] = (q32[r[a:a + chunk]].double() * X32[c[a:a + chunk]].double()).sum(1)
    return out


# ── directed rounding helpers (soundness of the certificate; validator findings F2-F4) ──
UP64 = 1.0 + 2.0 ** -30     # covers the rounding of an fp64 2-norm (relative error <= (d/2 + 1) 2^-53, d < 2^22)


def norm64_up(v):
    """||v|| per row of a CUDA/CPU tensor, computed in fp64 and rounded up (fp64 result). fp32 subnormals square
    to normal fp64 numbers, so tiny components are not lost"""
    return v.double().norm(dim=1) * UP64


def f32_down(c64):
    """the largest fp32 value <= c64 (elementwise, fp64 tensor in, fp32 tensor out; +-inf and NaN kept)"""
    c32 = c64.float()
    return torch.where(c32.double() > c64, torch.nextafter(c32, torch.full_like(c32, float("-inf"))), c32)


def down64(r):
    """one fp64 step toward -inf (+-inf and NaN kept). If r = fl(a op b) is ONE round-to-nearest fp64 operation on
    fp64 values (no overflow), the exact value lies within half an ulp of r, so down64(r) <= a op b exactly: the
    round-to-nearest result becomes a directed (toward -inf) one, at the cost of one ulp"""
    return torch.where(torch.isinf(r), r, torch.nextafter(r, torch.full_like(r, float("-inf"))))


def up64(r):
    """one fp64 step toward +inf (+-inf and NaN kept); up64(fl(a op b)) >= a op b exactly (see down64)"""
    return torch.where(torch.isinf(r), r, torch.nextafter(r, torch.full_like(r, float("inf"))))


def cut_down(tau, m):
    """the fp32 cut tau - m: fp64 subtraction made directed (toward -inf) by down64, then rounded down to fp32, so
    cut_down(tau, m) <= tau - m exactly (tau: float tensor or python float, m: fp64 tensor)"""
    t = tau.double() if torch.is_tensor(tau) else float(tau)
    m = m.double() if torch.is_tensor(m) else torch.tensor(float(m), dtype=torch.float64)
    return f32_down(down64(t - m))


def l2_cut_up(tau, qn, m2):
    """the fp32 L2 keep-cut max(0, tau + Qn) + m2 - Qn (Lemma 4, m2 = 2 E_D), rounded UP: every fp64 add/subtract is
    followed by one up64 step, then the result is rounded up to fp32, so the cut is >= the exact value
    (tau, qn: float tensors, m2: fp64 tensor)"""
    tau, qn, m2 = tau.double(), qn.double(), m2.double()
    Tc = torch.clamp(up64(tau + qn), min=0.0)
    return f32_up_t(up64(up64(Tc + m2) - qn))


def f32_up_t(c64):
    """the smallest fp32 value >= c64"""
    c32 = c64.float()
    return torch.where(c32.double() < c64, torch.nextafter(c32, torch.full_like(c32, float("inf"))), c32)


def lowp_down(c32, dt):
    """the largest value of the 16-bit format dt (fp16 / bf16) <= c32 (fp32 tensor): round to nearest, then one step
    down where that rounded up. 16-bit sign-magnitude: positive -> bits - 1, negative -> bits + 1, +-0 -> -min
    subnormal; +inf (only when c32 exceeds the format) -> the largest finite value"""
    c = c32.to(dt)
    up = c.float() > c32
    if bool(up.any()):
        b = c.view(torch.int16).clone()
        zero = (b == 0) | (b == -32768)
        b = torch.where(up & zero, torch.full_like(b, -32767), b)            # 0x8001
        b = torch.where(up & ~zero & (b > 0), b - 1, b)
        b = torch.where(up & ~zero & (b < 0), b + 1, b)
        c = b.view(dt)
    return c


SUBNORMAL_SCALES = (2.0 ** -100, 2.0 ** -118, 2.0 ** -126, 2.0 ** -134, 2.0 ** -142)


def subnormal_probe_queries(base, scales=SUBNORMAL_SCALES):
    """calibration probe for the non-FTZ assumption of the re-score (cuBLAS SGEMM / Triton tl.fma): rows of `base`
    (fp32, e.g. index rows) multiplied by powers of two so that the entries, the products and the partial sums of
    the fp32 FMA chain fall into or across the fp32 subnormal range (|v| < 2^-126). A flush-to-zero kernel returns
    different bits there than FAISS (whose FFMA has no .FTZ), so the bit comparison of calibrate() fails. Rows are
    cycled over the scales. The scaled rows are formed on the CPU (gradual underflow, no FTZ) and need not equal
    base * scale exactly: they are simply the probe values. Returns a tensor on base's device."""
    n = len(base)
    sc = torch.tensor([scales[i % len(scales)] for i in range(n)], dtype=torch.float64)
    return (base.detach().cpu().double() * sc[:, None]).float().to(base.device)


def canon_zero(s):
    """-0.0 -> +0.0; every other value (normal, subnormal, inf, NaN) unchanged. A select, no arithmetic (so no
    flush-to-zero risk). This is what cuBLAS's GEMM epilogue does to FAISS's scores: it writes
    fma(acc, alpha, bias) with alpha = 1 and bias = +0 (beta = 0 path), and (-0) * 1 + (+0) = +0 while every other
    accumulator value passes unchanged; the sequential FMA chain itself (and TwinFlat's re-score) can end in -0 when a
    negative partial sum underflows to zero (|partial| < 2^-150)."""
    return torch.where(s == 0, torch.zeros_like(s), s)


NEG_ZERO_BITS = -2147483648     # int32 view of -0.0


def count_negzero(v):
    """number of -0.0 entries of an fp32 tensor"""
    return int((v.contiguous().view(torch.int32) == NEG_ZERO_BITS).sum())


def probe_queries(base, scales=SUBNORMAL_SCALES, seed=4242):
    """calibrate()'s arithmetic probe rows (fp32, on base's device). Rows cycle over len(scales) + 1 kinds:
    kind i < len(scales): the base row times scales[i] (subnormal_probe_queries: entries, products and partial sums
    in and across the fp32 subnormal range -> detects a flush-to-zero re-score);
    kind len(scales): a sign-of-zero row: each entry +-2^-149 (random sign) with probability 1/2, else +0. Against
    index entries |x| < 1/2 every product is below 2^-150 in magnitude, so the FMA chain stays at +-0 and ends with
    the sign of its last nonzero product: -0 for about half the pairs -> detects whether FAISS's output keeps the
    sign of a zero score (raw chain) or not (cuBLAS epilogue), at every d."""
    n, d = base.shape
    nk = len(scales) + 1
    sc = torch.tensor([scales[i % nk] if i % nk < len(scales) else 1.0 for i in range(n)], dtype=torch.float64)
    out = (base.detach().cpu().double() * sc[:, None]).float()
    g = torch.Generator(device="cpu").manual_seed(seed)
    zrows = torch.tensor([i for i in range(n) if i % nk == len(scales)], dtype=torch.long)
    if len(zrows):
        sgn = torch.where(torch.rand((len(zrows), d), generator=g) < 0.5, -1.0, 1.0).double()
        keep = torch.rand((len(zrows), d), generator=g) < 0.5
        out[zrows] = torch.where(keep, sgn * 2.0 ** -149, torch.zeros_like(sgn)).float()
    return out.to(base.device)


def count_subnormal(v):
    """number of nonzero fp32 entries with |v| < 2^-126"""
    a = v.abs()
    return int(((a > 0) & (a < 2.0 ** -126)).sum())


def fp64_cut(kth, thr, e):
    """the fp64-exact mode's pass-2 cut max(kth, thr) - 2e, directed like the other cuts: one fp64 subtraction
    (round to nearest) stepped one ulp toward -inf by down64, so the result is <= the exact value (the clamp and
    the factor 2 are exact; e is already inflated for its own rounding)"""
    cut = kth if thr is None else torch.clamp(kth, min=float(thr))
    return down64(cut - 2.0 * e)


# ── fp64-exact answer without the low-precision filter (the fallback of the fp64-exact mode) ──
def fp64_topk(q32, X32, k, thr=None, budget_bytes=1 << 31, col_chunk=1 << 18):
    """The fp64-exact answer for these query rows by brute force, under the same arithmetic as the fast path of the
    fp64-exact mode: every pair is finally scored by dot64() and the rows are assembled by assemble64() (score desc,
    ties by ascending id, D = fp64 score rounded to fp32; threshold: entries with s64 >= thr, rest (-1.0, -1)).
    q32 must be finite. Two passes of fp64 GEMMs over column chunks: pass 1 finds the k-th largest GEMM score per
    row; pass 2 keeps every pair with GEMM score >= max(kth, thr) - 2e, e = gamma_d ||q|| max||x|| (both the GEMM
    and dot64 are fp64 sums of the same exact fp32 x fp32 products, each within e of the real value), so every pair
    of the dot64 answer is kept whatever summation order the GEMM uses. Works on CPU and CUDA tensors."""
    B, d = q32.shape
    N = len(X32)
    dev = q32.device
    if B == 0 or N == 0 or k <= 0:
        return assemble64(torch.zeros(0, dtype=torch.long, device=dev), torch.zeros(0, dtype=torch.long, device=dev),
                          torch.zeros(0, dtype=torch.float64, device=dev), B, max(k, 0))
    kk = min(k, N)
    col_chunk = max(1, min(col_chunk, N))
    row_chunk = max(1, min(B, budget_bytes // (8 * col_chunk)))
    u = 2.0 ** -53
    gam = d * u / (1.0 - d * u)
    xmax = 0.0
    for a in range(0, N, col_chunk):
        xmax = max(xmax, float(norm64_up(X32[a:a + col_chunk]).max()))
    q64 = q32.double()
    e = 2.0 * gam * norm64_up(q32) * xmax * (1.0 + 2.0 ** -20)        # inflated: e itself is rounded
    kth = torch.empty(B, dtype=torch.float64, device=dev)
    for r0 in range(0, B, row_chunk):                                # pass 1: k-th GEMM score per row
        qb = q64[r0:r0 + row_chunk]
        run = None
        for a in range(0, N, col_chunk):
            S = qb @ X32[a:a + col_chunk].double().T
            v = torch.topk(S, min(kk, S.shape[1]), dim=1).values
            run = v if run is None else torch.topk(torch.cat([run, v], 1), min(kk, run.shape[1] + v.shape[1]),
                                                   dim=1).values
            del S
        kth[r0:r0 + row_chunk] = run[:, kk - 1]
    cut = fp64_cut(kth, thr, e)
    rs, cs = [], []
    for r0 in range(0, B, row_chunk):                                # pass 2: candidates
        qb = q64[r0:r0 + row_chunk]
        cb = cut[r0:r0 + row_chunk, None]
        for a in range(0, N, col_chunk):
            S = qb @ X32[a:a + col_chunk].double().T
            r_, c_ = torch.nonzero(S >= cb, as_tuple=True)
            rs.append(r_ + r0); cs.append(c_ + a)
            del S
    r = torch.cat(rs); c = torch.cat(cs)
    s64 = dot64(q32, X32, r, c)
    if thr is not None:
        keep = s64 >= float(thr)
        r, c, s64 = r[keep], c[keep], s64[keep]
    return assemble64(r, c, s64, B, k)
