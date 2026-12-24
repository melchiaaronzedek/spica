"""Run-time probe of Assumption 1 (accumulation) on the running GPU -- an add-on OUTSIDE the frozen TwinFlat package.

What it tests, for the cuBLAS half-precision GEMM TwinFlat's top-K filter runs (`qlp @ Xc.T`, fp16 x fp16 -> fp16,
fp32 compute, allow_fp16_reduced_precision_reduction = False, exactly the call in twinflat _Shard._score) at each
GEMM shape of the benchmark configurations (padded d x query-batch rows x column-chunk width):
  ladder    F_eff, the number of fraction bits the accumulator keeps when it aligns a small product against a large
            one: a product +-2^e and c copies of +-2^(e-f) in one k16 step, then -+2^e in the next step. The exact sum
            is c 2^(e-f) (c = 1 for f <= 23, 2^(f-23) above, so the kept sum fits fp32 next to 2^e); an accumulator
            that keeps f fraction bits returns it, one that keeps fewer returns 0. Assumption 1 needs F >= 24.
  rounding  2^e + 1.5 ulp32 (3 x 2^(e-24)) and 2^e + 1.75 ulp32 (7 x 2^(e-25)) in one step: truncation (RZ) gives
            1 ulp, round-to-nearest 2 ulp; both signs (sign-magnitude truncation vs floor).
  reduction a large term, a small term half-way down k and the cancelling term at the last k (and a variant with one
            small term per k16 step): partial sums carried in fp16 (reduced-precision split-K/segment-K reductions)
            lose the small terms; fp32 reductions keep them exactly.
  lone      a single nonzero product with a 21-bit significand, cancelled exactly later: must come through exactly.
  bound     random fp16 (or fp8) vectors with mixed signs and magnitudes; exact sums in rational arithmetic
            (fractions.Fraction); every output must satisfy Lemma 1 with F = 24,
            |out - sum p| <= (exp((d'-1) kappa) - 1) sum|p| + half an output ulp, kappa = (1+2^-23) 2^-24 + 2^-23.
  subnormal (v21 copy; fp16 operands only) crafted cases whose products have a
            subnormal fp16 factor (0 < |v| < 2^-14): ladder rungs f = 24, 25 with the small products formed from a
            subnormal factor (kind "ladder", so they enter F_eff), and lone products (kind "lone", exact):
            (3 2^-24)(1.5) next to 2^-25, (3 2^-24)(1.5 2^14), (1023 2^-24)(1023 2^4) cancelled to 2^-20, and 17
            products of two subnormals summing to 2^-24; each with the subnormal in the query and in the index
            operand, both signs. Every exact sum is representable in fp16, so fp16-output and fp32-readout paths
            judge them as the other cases. build_tests appends them after the 68 original tests (68 + 22 = 90).
  subfield  (copy, GAPS G3a; fp16 operands only; INFORMATIONAL, not part of PASS) does the adder
            align a product with a subnormal factor on its exponent FIELD or on its leading bit? One k16 step holds
            a large product y1 = (m 2^-24)(2^15) (m = 1 or 32: field exponent -14 + 15 = 1, leading bit 2^-9 or
            2^-4, i.e. 10 or 5 bits below the field exponent) and c small products 2^(1-g) with NORMAL factors
            (g = 24..28 bits below the field exponent, c = max(1, 2^(g-25)) so that the kept sum c 2^(1-g) >= 2^-24
            is an fp16 value); the next step cancels y1 with a normal product. Leading-bit alignment keeps every
            rung (the small products lie 15..19 or 20..24 bits below y1's leading bit, fewer than F = 24); an adder
            that aligns on the exponent field with F fraction bits loses the rungs g > F. Verdict fields:
            subfield.kept_below_field_exponent[m] = largest g kept, subfield.alignment = "leading_bit" (all exact)
            or "exponent_field" (a rung g > 24 lost with every rung up to F_eff ... kept) or "other".
  g3raw     the three two-product counterexamples of selector_check (bound_check.py: error 1.78x / 56.3x /
            third case of the node bound under field alignment), one k16 step each, no cancellation. The exact sums
            need fp32, so they are judged only with an fp32 readout (fused kernels, the emulator's GEMM); with an
            fp16 output they are recorded as not judged. INFORMATIONAL as well.
Verdict PASS = F_eff >= 24 and reduction exact and lone exact and every bound case inside the bound (the rounding
mode is recorded; RZ and RN both satisfy the node bound).

Each test is one (query row, index column) pair placed at spread-out rows/columns of a GEMM of the full shape (the
rest of the operands random), so the kernel cuBLAS picks for that shape computes it.

To show the probe is a real test it is also run on (a) CPU emulators of accumulator models: Hopper (F = 25, RZ),
Ampere (F = 24), Volta (F = 23), an FP8-style accumulator (F = 13), an F = 25 accumulator whose split-K partials are
reduced in fp16, and an F = 25 accumulator with round-to-nearest; and (b) real reduced-precision paths of the same
GPU: FP8 (e4m3) tensor-core GEMM torch._scaled_mm with use_fast_accum=True (and =False, TwinFlat's fp8 setting), and
fp16 with allow_fp16_reduced_precision_reduction = True.

  python a1probe.py [--quick] [--out a1probe]       (GPU)
  python a1probe.py --models-only                                    (CPU: emulator models only)
"""
import argparse
import datetime
import glob
import hashlib
import json
import math
import os
import socket
import sys
import tempfile
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KAPPA24 = (1 + 2.0 ** -23) * 2.0 ** -24 + 2.0 ** -23


def probe_hash():
    h = hashlib.sha256()
    for f in sorted(glob.glob(os.path.join(HERE, "*.py"))):
        h.update(os.path.basename(f).encode()); h.update(open(f, "rb").read())
    return h.hexdigest()[:16]


# ── crafted tests ───────────────────────────────────────────────────────────────────────────────────────────────
def split_pow2(a):
    """2^a = 2^ceil(a/2) * 2^floor(a/2)"""
    return 2.0 ** math.ceil(a / 2), 2.0 ** math.floor(a / 2)


def crafted(DP, e):
    """list of (name, kind, param, sign, q (DP,), x (DP,)) with exactly representable power-of-two factors"""
    T = []

    def new():
        return np.zeros(DP), np.zeros(DP)

    def put(q, x, k, sgn, a):
        qa, xa = split_pow2(a)
        q[k] = sgn * qa; x[k] = xa

    for s in (1, -1):
        for f in range(10, 27):
            c = 1 if f <= 23 else 2 ** (f - 23)
            q, x = new(); put(q, x, 0, s, e)
            for j in range(1, c + 1):
                put(q, x, j, s, e - f)
            put(q, x, 16, -s, e)
            T.append((f"ladder_f{f}_{'p' if s > 0 else 'n'}", "ladder", f, s, q, x))
        for nm, cnt, f in (("r1.5", 3, 24), ("r1.75", 7, 25)):
            q, x = new(); put(q, x, 0, s, e)
            for j in range(1, cnt + 1):
                put(q, x, j, s, e - f)
            put(q, x, 16, -s, e)
            T.append((f"round_{nm}_{'p' if s > 0 else 'n'}", "round", nm, s, q, x))
        q, x = new(); put(q, x, 0, s, e); put(q, x, (DP // 32) * 16, s, e - 20); put(q, x, DP - 1, -s, e)
        T.append((f"reduction_mid_{'p' if s > 0 else 'n'}", "reduction", "mid", s, q, x))
        q, x = new(); put(q, x, 0, s, e)
        for g in range(1, DP // 16 - 1):
            put(q, x, g * 16 + (g % 16), s, e - 22)
        put(q, x, DP - 1, -s, e)
        T.append((f"reduction_spread_{'p' if s > 0 else 'n'}", "reduction", "spread", s, q, x))
    return T


def lone_tests(DP, dtype):
    """single nonzero product with a wide significand, cancelled exactly by a later product"""
    T = []
    if dtype == "fp16":
        v = 1 + 2.0 ** -10                       # (1+2^-10)^2 = 1 + 2^-9 + 2^-20
        q, x = np.zeros(DP), np.zeros(DP)
        q[3] = v; x[3] = v; q[DP - 5] = -(1 + 2.0 ** -9); x[DP - 5] = 1.0
        T.append(("lone_p", "lone", None, 1, q, x))
        q2, x2 = -q, x.copy()
        T.append(("lone_n", "lone", None, -1, q2, x2))
    else:                                         # e4m3: (1+2^-3)^2 = 1 + 2^-2 + 2^-6
        v = 1 + 2.0 ** -3
        q, x = np.zeros(DP), np.zeros(DP)
        q[3] = v; x[3] = v; q[DP - 5] = -(1 + 2.0 ** -2); x[DP - 5] = 1.0
        T.append(("lone_p", "lone", None, 1, q, x))
    return T


SUBNORMAL = os.environ.get("A1PROBE_SUBNORMAL", "1") != "0"     # crafted subnormal-operand cases (fp16)
SUB_PREFIX = "sub_"


def subnormal_tests(DP):
    """crafted cases with subnormal fp16 operands.
    Each exact sum is representable in fp16 (and so in fp32): every case is judged by verdict() exactly like the
    normal-operand cases -- ladder rungs enter F_eff (kind "ladder"), the others must come through exactly ("lone").
    A tensor core or operand conversion that flushes subnormal operands, or forms their products inexactly, fails
    them; the 68 normal-operand cases cannot see that (none has an operand below 2^-13)."""
    U = 2.0 ** -24                      # fp16 subnormal unit: fp16 subnormals are m U, 1 <= m <= 1023
    assert DP >= 32, DP
    T = []
    for s in (1, -1):
        sg = "p" if s > 0 else "n"
        # ladder rungs f = 24, 25 (e = 12): 2^e in step 0 with c = 2^(f-23) products 2^(e-f) = 2^(e-f-8) * 2^8 whose
        # first factor (2^-20 / 2^-21) is subnormal, in the query or in the index operand; -2^e in step 1.
        # Exact sum c 2^(e-f) = 2^-11.
        e = 12
        for f in (24, 25):
            c = 2 ** (f - 23)
            for side in ("q", "x"):
                q, x = np.zeros(DP), np.zeros(DP)
                qa, xa = split_pow2(e)
                q[0] = s * qa; x[0] = xa
                for j in range(1, c + 1):
                    sub, big = 2.0 ** (e - f - 8), 2.0 ** 8
                    if side == "q":
                        q[j], x[j] = s * sub, big
                    else:
                        q[j], x[j] = s * big, sub
                q[16] = -s * qa; x[16] = xa
                T.append((f"sub_ladder_f{f}_{side}_{sg}", "ladder", f, s, q, x))
        # lone (3 U)(1.5) = 4.5 U, whose lowest bit (2^-25) lies below the fp16 grid, plus 2^-25 = (2^-12)(2^-13) in the
        # last step: exact sum 5 U (an fp16 subnormal). Subnormal factor in the query, then in the index operand.
        for side in ("q", "x"):
            q, x = np.zeros(DP), np.zeros(DP)
            if side == "q":
                q[3], x[3] = s * 3 * U, 1.5
                q[DP - 5], x[DP - 5] = s * 2.0 ** -12, 2.0 ** -13
            else:
                q[3], x[3] = s * 1.5, 3 * U
                q[DP - 5], x[DP - 5] = s * 2.0 ** -13, 2.0 ** -12
            T.append((f"sub_lone_{side}_{sg}", "lone", None, s, q, x))
        # (3 U)(1.5 2^14) = 9 2^-11: the same subnormal factor, normal-range product and output
        for side in ("q", "x"):
            q, x = np.zeros(DP), np.zeros(DP)
            if side == "q":
                q[7], x[7] = s * 3 * U, 1.5 * 2.0 ** 14
            else:
                q[7], x[7] = s * 1.5 * 2.0 ** 14, 3 * U
            T.append((f"sub_lone_{side}big_{sg}", "lone", None, s, q, x))
        # all ten fraction bits of the largest subnormal: (1023 U)(1023 2^4) = 1 - 2^-9 + 2^-20, then -(511 2^-9)(1)
        # in the last step: exact sum 2^-20 (as lone_p)
        for side in ("q", "x"):
            q, x = np.zeros(DP), np.zeros(DP)
            if side == "q":
                q[3], x[3] = s * 1023 * U, 1023 * 2.0 ** 4
            else:
                q[3], x[3] = s * 1023 * 2.0 ** 4, 1023 * U
            q[DP - 5], x[DP - 5] = -s * 511 * 2.0 ** -9, 1.0
            T.append((f"sub_lone_wide_{side}_{sg}", "lone", None, s, q, x))
        # both factors subnormal: 16 products (1023 U)^2 in step 0 and (368 U)(89 U) in step 1;
        # exact sum (16 1023^2 + 368 89) 2^-48 = 2^24 2^-48 = U
        q, x = np.zeros(DP), np.zeros(DP)
        q[:16], x[:16] = s * 1023 * U, 1023 * U
        q[16], x[16] = s * 368 * U, 89 * U
        T.append((f"sub_lone_subsub17_{sg}", "lone", None, s, q, x))
    return T


SUBFIELD = os.environ.get("A1PROBE_SUBFIELD", "0") == "1"      # field-alignment tests in
# EVERY probe's test set (diagnostic runs). Default off: build_tests() is the 90-test set of v21 (same digest), and
# only the emulator-GEMM probe (emu_probe.tests_for) always appends them, at no extra launch.
SF_PREFIX = "sf_"
G3_PREFIX = "g3raw_"
SF_RUNGS = (24, 25, 26, 27, 28)
SF_M = (1, 32)


def subfield_tests(DP):
    """GAPS G3a (see the module docstring): kinds "subfield" and "g3raw"; verdict() reports them outside PASS."""
    U = 2.0 ** -24
    assert DP >= 32, DP
    T = []
    for m in SF_M:
        lead = int(math.log2(m)) - 9                     # y1 = (m U)(2^15) = 2^lead, exponent field 1
        for s in (1, -1):
            sg = "p" if s > 0 else "n"
            for side in ("q", "x"):
                for g in SF_RUNGS:
                    c = max(1, 2 ** (g - 25))
                    q, x = np.zeros(DP), np.zeros(DP)
                    if side == "q":
                        q[0], x[0] = s * m * U, 2.0 ** 15
                    else:
                        q[0], x[0] = s * 2.0 ** 15, m * U
                    a, b = split_pow2(1 - g)             # 2^(1-g), both factors >= 2^-14 (normal) for g <= 28
                    assert min(a, b) >= 2.0 ** -14
                    for j in range(1, c + 1):
                        q[j], x[j] = s * a, b
                    ca, cb = split_pow2(lead)            # cancel y1 with a normal product in the next step
                    q[16], x[16] = -s * ca, cb
                    T.append((f"sf_m{m}_g{g}_{side}_{sg}", "subfield", (m, g), s, q, x))
    # the two-product counterexamples of (one node, no cancellation)
    e = 1 + 2.0 ** -10
    raw = (("ex1", U, 1.0, e * 2.0 ** -14, e * 2.0 ** -11),                   # "counterexample" (1.78x)
           ("ex2", U, 2.0 ** 15, e * 2.0 ** -5, e * 2.0 ** -5),                # "large"
           ("ex3", U, 2.0 ** 15, e * 2.0 ** -5, (1 + 2.0 ** -5) * 2.0 ** -5))  # "third" (56.3x)
    for name, a1, b1, a2, b2 in raw:
        for s in (1, -1):
            for side in ("q", "x"):
                q, x = np.zeros(DP), np.zeros(DP)
                if side == "q":
                    q[0], x[0], q[1], x[1] = s * a1, b1, s * a2, b2
                else:
                    q[0], x[0], q[1], x[1] = s * b1, a1, s * b2, a2
                T.append((f"g3raw_{name}_{side}_{'p' if s > 0 else 'n'}", "g3raw", name, s, q, x))
    return T


def tests_digest(T):
    """sha256 of a test set (names, kinds, parameters, operands): binds a stored verdict to the exact tests"""
    h = hashlib.sha256()
    for t in T:
        h.update(repr(t[:4]).encode())
        h.update(np.ascontiguousarray(t[4], np.float64).tobytes()); h.update(np.ascontiguousarray(t[5], np.float64).tobytes())
    return h.hexdigest()[:32]


def brief_cell(c):
    """one probe cell, compactly (kernel, configuration, block width, layout, verdict, subnormal cases)"""
    b = {k: c.get(k) for k in ("kernel", "config", "DP", "BN", "NS", "xf32", "fmt", "PASS", "F_eff", "rounding_mode",
                                "fail_reasons", "hopper_F25_model_bit_mismatches") if k in c}
    if "subnormal" in c:
        b["sub_exact"] = c["subnormal"]["exact"]; b["sub_cases"] = c["subnormal"]["cases"]
        b["sub_not_exact"] = c["subnormal"]["not_exact"]
    for k in ("subfield", "g3raw"):          # (G3a)
        if k in c:
            b[k] = c[k]
    if "skipped" in c:
        b["skipped"] = c["skipped"]
    return b


def random_tests(DP, n, dtype, seed=0):
    rng = np.random.default_rng(seed + DP)
    T = []
    for i in range(n):
        if dtype == "fp16":
            ex = rng.integers(-10, -1, size=(2, DP)).astype(float)
            m = 1 + rng.integers(0, 1024, size=(2, DP)) / 1024.0
            v = np.where(rng.random((2, DP)) < 0.5, -1, 1) * m * 2.0 ** ex
            v = v.astype(np.float16).astype(np.float64)
        else:
            ex = rng.integers(-6, 1, size=(2, DP)).astype(float)
            m = 1 + rng.integers(0, 8, size=(2, DP)) / 8.0
            v = np.where(rng.random((2, DP)) < 0.5, -1, 1) * m * 2.0 ** ex
        if i % 4 == 1:                     # heavy cancellation: second half cancels most of the first half
            h = DP // 2
            v[0, h:2 * h] = -v[0, :h]; v[1, h:2 * h] = v[1, :h]
            v[0, 2 * h - 1] *= 2.0 ** -3 if dtype == "fp16" else 0.5
        if i % 4 == 2:                     # a few large products among many small ones
            big = rng.choice(DP, 3, replace=False)
            v[0, big] *= 2.0 ** (8 if dtype == "fp16" else 3)
        T.append((f"rand_{i}", "bound", i, 1, v[0], v[1]))
    return T


def exact_sum(q, x):
    s = Fraction(0); a = Fraction(0); nz = 0
    for qi, xi in zip(q.tolist(), x.tolist()):
        if qi != 0 and xi != 0:
            p = Fraction(qi) * Fraction(xi)
            s += p; a += abs(p); nz += 1
    return s, a, nz


def ulp_out(v, out):
    v = abs(v)
    if out == "fp16":
        return 2.0 ** (math.floor(math.log2(v)) - 10) if v >= 2.0 ** -14 else 2.0 ** -24
    return 2.0 ** (math.floor(math.log2(v)) - 23) if v >= 2.0 ** -126 else 2.0 ** -149


# ── CPU emulators of accumulator models ─────────────────────────────────────────────────────────────────────────
def _flog2(a):
    a = np.abs(a)
    return np.floor(np.log2(np.where(a > 0, a, 1.0)))


def _to32(s, mode):
    f = s.astype(np.float32)
    if mode == "RZ":
        over = np.abs(f.astype(np.float64)) > np.abs(s)
        f = np.where(over, np.nextafter(f, np.float32(0)), f)
    return f


def emulate(Qm, Xm, F=25, node=16, final="RZ", segments=1, seg_dtype=None, out="fp16", ftz=False, subalign="lead"):
    """Qm, Xm: (T, DP) float64 operands (representable in the input format). k-chain of `node`-wide steps: the
    accumulator and the node's exact products are aligned to the largest exponent and truncated to F fraction bits
    (sign-magnitude), summed exactly and converted to fp32 (RZ or RN). segments > 1: the k range is split into that
    many contiguous ranges of whole steps, each chained from 0, the partials rounded to seg_dtype (e.g. fp16) and
    summed in that format (reduced-precision split-K). Output rounded (RN) to `out`. ftz (v21): fp16 subnormal
    operands (0 < |v| < 2^-14) are flushed to zero before the products are formed. subalign (,
    G3a): "lead" = a product is aligned by the leading bits of its factors (subnormal significands normalised, as
    before); "field" = by their exponent FIELDS (a subnormal fp16 factor counts as exponent -14: the hypothetical
    adder of GAPS G3, which truncates bits of the other terms that leading-bit alignment keeps)."""
    if ftz:
        Qm = np.where(np.abs(Qm) < 2.0 ** -14, 0.0, Qm); Xm = np.where(np.abs(Xm) < 2.0 ** -14, 0.0, Xm)
    T, DP = Qm.shape
    steps = list(range(0, DP, node))
    bounds = np.array_split(np.arange(len(steps)), segments)
    parts = []
    for seg in bounds:
        acc = np.zeros(T, np.float32)
        for si in seg:
            k0 = steps[si]
            p = Qm[:, k0:k0 + node] * Xm[:, k0:k0 + node]
            eq_, ex_ = _flog2(Qm[:, k0:k0 + node]), _flog2(Xm[:, k0:k0 + node])
            if subalign == "field":
                eq_, ex_ = np.maximum(eq_, -14.0), np.maximum(ex_, -14.0)
            pe = np.where(p != 0, eq_ + ex_, -np.inf)
            ce = np.where(acc != 0, _flog2(acc.astype(np.float64)), -np.inf)
            emax = np.maximum(pe.max(1), ce)
            emax = np.where(np.isfinite(emax), emax, 0)
            ulp = np.exp2(emax - F)[:, None]
            terms = np.concatenate([acc.astype(np.float64)[:, None], p], 1)
            t = np.trunc(terms / ulp) * ulp
            acc = _to32(t.sum(1), final)
        parts.append(acc)
    if segments == 1:
        res = parts[0]
    else:
        dt = np.float16 if seg_dtype == "fp16" else np.float32
        res = parts[0].astype(dt)
        for p_ in parts[1:]:
            res = (res.astype(np.float64) + p_.astype(dt).astype(np.float64)).astype(dt)
        res = res.astype(np.float32)
    return res.astype(np.float16).astype(np.float64) if out == "fp16" else res.astype(np.float64)


MODELS = {"hopper_F25_RZ": dict(F=25), "ampere_F24_RZ": dict(F=24), "volta_F23_RZ": dict(F=23),
          "fp8style_F13_RZ": dict(F=13), "F25_fp16_splitK_reduction": dict(F=25, segments=2, seg_dtype="fp16"),
          "F25_RN": dict(F=25, final="RN"), "hopper_F25_RZ_ftz_operands": dict(F=25, ftz=True),
          "hopper_F25_RZ_field_aligned_subnormals": dict(F=25, subalign="field")}


# ── verdict ─────────────────────────────────────────────────────────────────────────────────────────────────────
def verdict(tests, outs, out_fmt, exact):
    """tests: list of test tuples; outs: observed outputs (float64); exact: list of (sum, sum|p|, nz)"""
    rec = {"tests": len(tests)}
    lad = {}
    for t, o, (s, a, nz) in zip(tests, outs, exact):
        if t[1] == "ladder":
            lad.setdefault(t[2], []).append(bool(o == float(s)))
    feff = None
    for f in sorted(lad):
        if all(lad[f]):
            feff = f
        else:
            break
    rec["F_eff"] = feff
    rec["ladder_kept"] = {str(f): all(v) for f, v in sorted(lad.items())}
    rnd = {}
    for t, o, (s, a, nz) in zip(tests, outs, exact):
        if t[1] == "round":
            # in units of ulp32 at 2^e (the e-23 power): read from the exact sum c 2^(e-f)
            u = float(s) / (1.5 if t[2] == "r1.5" else 1.75)
            ratio = o / u if u != 0 else float("nan")
            rnd[t[0]] = "RZ" if ratio == 1 else "RN" if ratio == 2 else ("lost" if o == 0 else f"other({ratio})")
    rec["rounding"] = rnd
    modes = set(rnd.values())
    rec["rounding_mode"] = modes.pop() if len(modes) == 1 else "mixed:" + ",".join(sorted(set(rnd.values())))
    red = {t[0]: bool(o == float(s)) for t, o, (s, a, nz) in zip(tests, outs, exact) if t[1] == "reduction"}
    rec["reduction_exact"] = red
    lone = {t[0]: bool(o == float(s)) for t, o, (s, a, nz) in zip(tests, outs, exact) if t[1] == "lone"}
    rec["lone_exact"] = lone
    worst, nviol, nb = 0.0, 0, 0
    for t, o, (s, a, nz) in zip(tests, outs, exact):
        if t[1] != "bound":
            continue
        nb += 1
        acc_b = math.expm1(max(nz - 1, 0) * KAPPA24) * float(a)
        allow = acc_b + 0.5 * ulp_out(abs(float(s)) + acc_b + 1e-300, out_fmt)
        err = abs(o - float(s)) if np.isfinite(o) else float("inf")
        worst = max(worst, err / allow)
        nviol += err > allow
    rec["bound"] = {"cases": nb, "violations": int(nviol), "max_err_over_allowed": worst}
    subn = [(t[0], bool(o == float(s))) for t, o, (s, a, nz) in zip(tests, outs, exact) if t[0].startswith(SUB_PREFIX)]
    if subn:                              # informational; the cases are "ladder" / "lone" and enter PASS as such
        rec["subnormal"] = {"cases": len(subn), "exact": sum(e_ for _, e_ in subn),
                            "not_exact": [n_ for n_, e_ in subn if not e_]}
    sf = [(t, bool(o == float(s)), o) for t, o, (s, a, nz) in zip(tests, outs, exact) if t[1] == "subfield"]
    if sf:                                # informational, not part of PASS
        kept = {}
        for m in sorted({t[2][0] for t, _, _ in sf}):
            gk = None
            for g in sorted({t[2][1] for t, _, _ in sf if t[2][0] == m}):
                if all(e_ for t, e_, _ in sf if t[2] == (m, g)):
                    gk = g
                else:
                    break
            kept[str(m)] = gk
        allx = all(e_ for _, e_, _ in sf)
        gmax = max(t[2][1] for t, _, _ in sf)
        if allx:
            align = "leading_bit"
        elif all(v is not None and 24 <= v < gmax for v in kept.values()) and len(set(kept.values())) == 1:
            align = "exponent_field"
        else:
            align = "other"
        rec["subfield"] = {"cases": len(sf), "exact": sum(e_ for _, e_, _ in sf), "alignment": align,
                           "kept_below_field_exponent": kept, "rungs": [min(t[2][1] for t, _, _ in sf), gmax],
                           "not_exact": [{"name": t[0], "got": float(o)} for t, e_, o in sf if not e_][:12]}
        # the observed outputs of ALL tests against two F = 25 truncating adder models (bit comparison in the readout
        # format): products aligned on their leading bit ("lead") or on their exponent field ("field")
        Qm_ = np.stack([t[4] for t in tests]); Xm_ = np.stack([t[5] for t in tests])
        dt_ = np.float16 if out_fmt == "fp16" else np.float32
        ut_ = np.uint16 if out_fmt == "fp16" else np.uint32
        ob_ = np.asarray(outs, np.float64).astype(dt_).view(ut_)
        judged_ = np.array([out_fmt == "fp32" or t[1] != "g3raw" for t in tests])
        rec["subfield"]["F25_RZ_model_bit_mismatches"] = {
            a_: int(((emulate(Qm_, Xm_, F=25, out=out_fmt, subalign=a_).astype(dt_).view(ut_) != ob_) & judged_).sum())
            for a_ in ("lead", "field")}
    g3 = [(t, o, s, a, nz) for t, o, (s, a, nz) in zip(tests, outs, exact) if t[1] == "g3raw"]
    if g3:
        if out_fmt == "fp32":
            rows_ = []
            for t, o, s, a, nz in g3:
                err = abs(Fraction(float(o)) - s) if np.isfinite(o) else None
                rows_.append({"name": t[0], "exact": bool(o == float(s)),
                              "err_over_node_bound": (float(err / (Fraction(KAPPA24) * a)) if err is not None else None)})
            rec["g3raw"] = {"judged": True, "cases": len(g3), "exact": sum(r_["exact"] for r_ in rows_),
                            "inside_node_bound": sum(r_["err_over_node_bound"] is not None
                                                     and r_["err_over_node_bound"] <= 1.0 for r_ in rows_),
                            "max_err_over_node_bound": max((r_["err_over_node_bound"] or 0.0) for r_ in rows_),
                            "not_exact": [r_ for r_ in rows_ if not r_["exact"]]}
        else:
            rec["g3raw"] = {"judged": False, "cases": len(g3), "note": "exact sums need fp32: fp16 output not judged"}
    rec["PASS"] = bool(feff is not None and feff >= 24 and all(red.values()) and all(lone.values()) and nviol == 0)
    rec["fail_reasons"] = [r for r, bad in (("F_eff<24", not (feff is not None and feff >= 24)),
                                            ("reduction", not all(red.values())), ("lone", not all(lone.values())),
                                            ("bound", nviol > 0)) if bad]
    return rec


# ── GPU side ────────────────────────────────────────────────────────────────────────────────────────────────────
def gemm_kernels(fn):
    import torch
    from torch.profiler import profile, ProfilerActivity
    fn(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        fn(); torch.cuda.synchronize()
    names = sorted({e.name for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA})
    return [n for n in names if any(t in n.lower() for t in ("gemm", "xmma", "gmma", "cutlass", "nvjet", "splitk",
                                                              "split_k", "reduce"))]


def run_gpu_shape(tests, DP, B, W, path, seed=0):
    """place each test at a distinct (row, col) of a B x W GEMM with inner dimension DP; returns outputs, kernels"""
    import torch
    dev = torch.device("cuda")
    g = torch.Generator(device=dev); g.manual_seed(seed)
    T = len(tests)
    outs = np.empty(T)
    kern = None
    dt = torch.float16                      # staging format (fp8 e4m3 values are exact in fp16; fp8 tensors cannot
    gemm_dt = torch.float16 if path in ("fp16", "fp16_reduced") else torch.float8_e4m3fn   # be indexed on CUDA)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (path == "fp16_reduced")
    torch.backends.cuda.matmul.allow_tf32 = False
    Xf = (torch.randn((W, DP), device=dev, generator=g) / DP ** 0.5)
    X = Xf.to(dt); del Xf
    cols_all = np.unique(np.linspace(0, W - 1, min(W, max(T, 2))).round().astype(int))
    for c0 in range(0, T, B):
        chunk = list(range(c0, min(T, c0 + B)))
        Qf = (torch.randn((B, DP), device=dev, generator=g) / DP ** 0.5)
        Q = Qf.to(dt); del Qf
        rows = np.unique(np.linspace(0, B - 1, len(chunk)).round().astype(int))
        if len(rows) < len(chunk):
            rows = np.arange(len(chunk))
        cols = cols_all[np.linspace(0, len(cols_all) - 1, len(chunk)).round().astype(int)]
        if len(np.unique(cols)) < len(chunk):
            cols = np.arange(len(chunk)) % W
        saved = X[torch.as_tensor(cols, device=dev)].clone()
        for j, ti in enumerate(chunk):
            Q[rows[j]] = torch.as_tensor(tests[ti][4], device=dev, dtype=torch.float32).to(dt)
            X[cols[j]] = torch.as_tensor(tests[ti][5], device=dev, dtype=torch.float32).to(dt)
        if path in ("fp16", "fp16_reduced"):
            fn = lambda: Q @ X.T                                           # noqa: E731  (TwinFlat _Shard._score)
        else:
            Q8, X8 = Q.to(gemm_dt), X.to(gemm_dt)
            one = torch.ones((), device=dev, dtype=torch.float32)
            fast = path == "fp8_fast"
            fn = lambda: torch._scaled_mm(Q8, X8.t(), scale_a=one, scale_b=one, out_dtype=torch.float32,  # noqa: E731
                                          use_fast_accum=fast)
        if kern is None:
            kern = gemm_kernels(fn)
        S = fn()
        ri = torch.as_tensor(rows[:len(chunk)], device=dev); ci = torch.as_tensor(cols[:len(chunk)], device=dev)
        vals = S[ri, ci].float().double().cpu().numpy()
        outs[chunk] = vals
        del S, Q
        if path not in ("fp16", "fp16_reduced"):
            del Q8, X8
        X[torch.as_tensor(cols, device=dev)] = saved
    del X; torch.cuda.empty_cache()
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    return outs, kern


def build_tests(DP, fmt, nrand):
    e = 12 if fmt == "fp16" else 8
    T = crafted(DP, e) + lone_tests(DP, fmt) + random_tests(DP, nrand, fmt)
    if fmt == "fp16" and SUBNORMAL:           # subnormal-operand cases after the original tests
        T = T + subnormal_tests(DP)
    if fmt == "fp16" and SUBFIELD:            # field-alignment cases after those
        T = T + subfield_tests(DP)
    ex = [exact_sum(t[4], t[5]) for t in T]
    return T, ex


def environment():
    p = {"date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "host": socket.gethostname(),
         "slurm_job": os.environ.get("SLURM_JOB_ID"), "argv": sys.argv, "script": os.path.abspath(__file__),
         "a1probe_hash": probe_hash(), "numpy": np.__version__}
    try:
        import torch
        p.update(torch=torch.__version__, cuda=torch.version.cuda)
        if torch.cuda.is_available():
            p.update(gpu_name=torch.cuda.get_device_name(0),
                     gpu_capability=".".join(map(str, torch.cuda.get_device_capability(0))),
                     cublas=str(torch._C._cuda_getCompiledVersion()))
        import subprocess
        p["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                         capture_output=True, text=True).stdout.strip()
    except Exception as ex:  # noqa: BLE001
        p["torch_error"] = repr(ex)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--models-only", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--nrand", type=int, default=24)
    ap.add_argument("--violated-only", action="store_true", help="skip the fp16 shape sweep (writes a1probe_violated.json)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    env = environment()
    DPS = (96, 128, 224, 512, 960, 1024, 4096)
    if a.quick:
        DPS = (96, 512)
    # 1. emulator models (CPU) on the fp16 tests
    models = {}
    for DP in DPS:
        T, ex = build_tests(DP, "fp16", a.nrand)
        Qm = np.stack([t[4] for t in T]); Xm = np.stack([t[5] for t in T])
        for name, kw in MODELS.items():
            v = verdict(T, emulate(Qm, Xm, **kw), "fp16", ex)
            models.setdefault(name, {})[str(DP)] = v
        print(f"models DP={DP}: " + ", ".join(f"{n}:{'PASS' if models[n][str(DP)]['PASS'] else 'FAIL'}"
                                             f"(F={models[n][str(DP)]['F_eff']},{models[n][str(DP)]['rounding_mode']})"
                                             for n in MODELS), flush=True)
    json.dump({"environment": env, "models": models}, open(os.path.join(a.out, "models.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    if a.models_only:
        return
    import torch
    # 2. the fp16 cuBLAS GEMM TwinFlat runs, at every benchmark shape
    ROWS = (16384, 10000, 1024, 64, 17, 1)
    COLS = (4096, 16384, 262144, 1 << 20, 3 << 20)
    if a.quick:
        ROWS, COLS = (16384, 17), (16384, 1 << 20)
    free = torch.cuda.mem_get_info()[0]
    shapes = []
    for DP in (() if a.violated_only else DPS):
        T, ex = build_tests(DP, "fp16", a.nrand)
        Qm = np.stack([t[4] for t in T]); Xm = np.stack([t[5] for t in T])
        hop = emulate(Qm, Xm, F=25)
        for B in ROWS:
            for W in COLS:
                if (B * W * 2 + W * DP * 2 + B * DP * 2) * 1.3 > free:
                    continue
                outs, kern = run_gpu_shape(T, DP, B, W, "fp16")
                v = verdict(T, outs, "fp16", ex)
                v.update(DP=DP, rows=B, cols=W, kernels=kern,
                         hopper_model_bit_mismatches=int((outs.astype(np.float16).view(np.uint16)
                                                          != hop.astype(np.float16).view(np.uint16)).sum()))
                shapes.append(v)
                print(f"fp16 DP={DP} B={B} W={W}: {'PASS' if v['PASS'] else 'FAIL'} F_eff={v['F_eff']} "
                      f"round={v['rounding_mode']} bound_max={v['bound']['max_err_over_allowed']:.3g} "
                      f"model_mism={v['hopper_model_bit_mismatches']} kern={[k[:70] for k in kern]}", flush=True)
                torch.cuda.empty_cache()
    # 3. deliberately violated real paths on the same GPU
    violated = []
    for path, fmt in (("fp8_fast", "fp8"), ("fp8_nofast", "fp8"), ("fp16_reduced", "fp16")):
        for DP in ((96, 512, 1024) if not a.quick else (512,)):
            T, ex = build_tests(DP, fmt, a.nrand)
            for (B, W) in ((16384, 16384), (16384, 1 << 20), (32, 262144)):
                try:
                    outs, kern = run_gpu_shape(T, DP, B, W, path)
                    v = verdict(T, outs, "fp16" if fmt == "fp16" else "fp32", ex)
                except Exception as exn:  # noqa: BLE001
                    v = {"error": f"{type(exn).__name__}: {exn}"}; kern = []
                v.update(path=path, DP=DP, rows=B, cols=W, kernels=kern)
                violated.append(v)
                print(f"{path} DP={DP} B={B} W={W}: {v.get('PASS')} F_eff={v.get('F_eff')} "
                      f"round={v.get('rounding_mode')} reasons={v.get('fail_reasons')} {v.get('error', '')}", flush=True)
    summ = {"fp16_shapes": len(shapes), "fp16_pass": sum(s["PASS"] for s in shapes),
            "fp16_F_eff": sorted({s["F_eff"] for s in shapes}), "fp16_rounding": sorted({s["rounding_mode"] for s in shapes}),
            "fp16_max_bound_ratio": max([s["bound"]["max_err_over_allowed"] for s in shapes] or [float("nan")]),
            "fp16_hopper_model_mismatch_shapes": sum(s["hopper_model_bit_mismatches"] > 0 for s in shapes),
            "violated": {p: {"runs": sum(1 for v in violated if v["path"] == p),
                             "pass": sum(1 for v in violated if v["path"] == p and v.get("PASS")),
                             "F_eff": sorted({str(v.get("F_eff")) for v in violated if v["path"] == p}),
                             "fail_reasons": sorted({r for v in violated if v["path"] == p for r in v.get("fail_reasons", [])})}
                         for p in ("fp8_fast", "fp8_nofast", "fp16_reduced")},
            "models": {n: {"pass_all_DP": all(models[n][k]["PASS"] for k in models[n]),
                           "F_eff": sorted({str(models[n][k]["F_eff"]) for k in models[n]}),
                           "fail_reasons": sorted({r for k in models[n] for r in models[n][k]["fail_reasons"]})}
                       for n in models}}
    print(json.dumps(summ, indent=1))
    json.dump({"environment": env, "summary": summ, "fp16_shapes": shapes, "violated_paths": violated, "models": models},
              open(os.path.join(a.out, "a1probe_violated.json" if a.violated_only else "a1probe_gpu.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


if __name__ == "__main__":
    main()
