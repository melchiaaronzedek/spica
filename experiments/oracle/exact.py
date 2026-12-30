"""oracle1b/exact.py (17 Dec 2026): exact arithmetic for the 1B canonical oracle. Shares no code with the engine trees
(twinflat, engine*, v9rc). Pure Python integers and numpy; no GPU.

Every finite fp32 value v is m * 2^e with an integer m (|m| < 2^24) and e >= -149 (decode_f32). A product of two fp32
values is then an integer times 2^(e1+e2) with e1+e2 >= -298, so the exact inner product is S * 2^-298 for one Python
integer S (exact_ip_scaled). The exact integer squared L2 distance of integer-valued data is a plain int64.

RN32 (IEEE binary32 round to nearest, ties to even, once, of the exact real) is computed by two independent methods:
  method B (rn32_scaled): binade + quantum on the integer, remainder compared with half the quantum, tie to even.
  method A (rn32_scaled_nbr): CPython's correctly rounded int/int division gives a double; numpy rounds it to fp32
           (possibly a double rounding); the guess and its two fp32 neighbours are compared by exact Fractions.
rn32_exact() runs both and raises if they disagree. Zero is returned as +0. Overflow follows IEEE (to +-inf).
"""
from fractions import Fraction
import math

import numpy as np

SHIFT_IP = 298            # exact IP = S * 2^-SHIFT_IP


def decode_f32(v):
    """fp32 -> (m, e) with v == m * 2^e exactly, e >= -149. Raises on non-finite."""
    b = int(np.float32(v).view(np.uint32))
    sign = -1 if b >> 31 else 1
    ex = (b >> 23) & 0xFF
    fr = b & 0x7FFFFF
    if ex == 0xFF:
        raise ValueError("non-finite input")
    if ex == 0:
        return sign * fr, -149
    return sign * (fr | 0x800000), ex - 150


def decode_rows(A):
    """2-D fp32 array -> (M int64, E int64) arrays, elementwise A == M * 2^E (vectorised decode_f32)."""
    A = np.ascontiguousarray(A, np.float32)
    b = A.view(np.uint32).astype(np.int64)
    ex = (b >> 23) & 0xFF
    if (ex == 0xFF).any():
        raise ValueError("non-finite input")
    fr = b & 0x7FFFFF
    m = np.where(ex == 0, fr, fr | 0x800000)
    m = np.where(b >> 31 == 1, -m, m)
    e = np.where(ex == 0, -149, ex - 150)
    return m, e


def exact_ip_scaled(qm, qe, xm, xe):
    """exact sum_k q_k x_k as an integer S with value S * 2^-SHIFT_IP; inputs are decoded rows (python ints ok)."""
    S = 0
    for a, ea, b, eb in zip(qm, qe, xm, xe):
        a = int(a); b = int(b)
        if a == 0 or b == 0:
            continue
        S += (a * b) << (int(ea) + int(eb) + SHIFT_IP)
    return S


def exact_ip(q, x):
    """exact inner product of two fp32 vectors, as an integer S (value S * 2^-298)."""
    qm, qe = decode_rows(np.asarray(q, np.float32)[None, :])
    xm, xe = decode_rows(np.asarray(x, np.float32)[None, :])
    return exact_ip_scaled(qm[0], qe[0], xm[0], xe[0])


def rn32_scaled(S, shift):
    """method B: RN32(S * 2^-shift) for a Python integer S, shift >= 0. Returns np.float32 (+0 for zero)."""
    if S == 0:
        return np.float32(0.0)
    neg = S < 0
    A = -S if neg else S
    E = A.bit_length() - 1 - shift              # 2^E <= |value| < 2^(E+1)
    qe = max(E - 23, -149)                      # quantum exponent of the binade (subnormal floor)
    sh = qe + shift                             # quantum = 2^sh in units of 2^-shift
    if sh <= 0:                                 # value already a multiple of the quantum: exact
        q, rem2, half = A << (-sh), 0, 1
    else:
        q, rem = divmod(A, 1 << sh)
        rem2, half = 2 * rem, 1 << sh
    if rem2 > half or (rem2 == half and (q & 1)):
        q += 1
    if q * 2.0 ** qe >= 2.0 ** 128:             # q <= 2^24, so this is exact in double
        v = np.float32(np.inf)
    else:
        v = np.float32(math.ldexp(q, qe))       # q < 2^25 and qe >= -149: exact as a double and as an fp32
        assert float(v) == math.ldexp(q, qe)
    return -v if neg else v


def rn32_scaled_nbr(S, shift):
    """method A: nearest-neighbour search with exact Fractions around numpy's guess."""
    if S == 0:
        return np.float32(0.0)
    F = Fraction(S, 1 << shift)
    try:
        g = S / (1 << shift)                    # CPython: correctly rounded double
    except OverflowError:
        g = math.inf if S > 0 else -math.inf
    with np.errstate(over="ignore"):
        c0 = np.float32(g)
    cands = []
    for c in (np.nextafter(c0, np.float32(-np.inf)), c0, np.nextafter(c0, np.float32(np.inf))):
        if np.isfinite(c):
            cands.append(np.float32(c))
    best = None
    for c in cands:
        dd = abs(Fraction(float(c)) - F)
        if best is None or dd < best[1] or (dd == best[1] and int(c.view(np.uint32)) % 2 == 0):
            best = (c, dd)
    # overflow threshold: values >= (2 - 2^-24) * 2^127 round to inf
    thr = Fraction(2 ** 128 - 2 ** 103)
    if abs(F) >= thr:
        return np.float32(np.inf) if F > 0 else np.float32(-np.inf)
    return np.float32(best[0]) + np.float32(0.0)


def rn32_exact(S, shift):
    """RN32 of S * 2^-shift by both methods; raises if they differ. +0 for zero."""
    b = rn32_scaled(S, shift)
    a = rn32_scaled_nbr(S, shift)
    if a.view(np.uint32) != b.view(np.uint32) and not (a == 0 and b == 0):
        raise AssertionError(f"RN32 methods disagree for S={S} shift={shift}: {a!r} vs {b!r}")
    return b + np.float32(0.0)


def selftest(n_random=3000, seed=1):
    """crafted + random checks of both RN32 methods and of exact_ip. Returns a dict of counts."""
    rng = np.random.default_rng(seed)
    cnt = {"crafted": 0, "random_ip": 0}
    # crafted: representable values, midpoints, midpoints +- 1 unit of 2^-shift, subnormals, binade edges, overflow
    vals = [np.float32(x) for x in (1.0, 1.5, 0.7616182, 2.0 ** -126, 2.0 ** -149, 3 * 2.0 ** -149, 2.0 ** -127,
                                    1.0 - 2.0 ** -24, 2.0 ** 127, 3.4028235e38, 123456.789, 2.0 ** 24 - 1)]
    vals += [np.float32(v) for v in rng.standard_normal(200).astype(np.float32)]
    shift = 400
    for v in vals:
        for sgn in (1, -1):
            v2 = np.float32(sgn * v)
            m, e = decode_f32(v2)
            S = m << (e + shift)
            assert rn32_exact(S, shift).view(np.uint32) == (v2 + np.float32(0)).view(np.uint32); cnt["crafted"] += 1
            up = np.nextafter(v2, np.float32(np.inf))
            if not np.isfinite(up):
                continue
            mu, eu = decode_f32(up)
            Su = mu << (eu + shift)
            mid = (S + Su)
            # mid / 2 exactly: value (S+Su)/2 -> scaled at shift+1
            r = rn32_exact(mid, shift + 1)
            even = v2 if int(v2.view(np.uint32)) % 2 == 0 else up
            assert r == even, (v2, up, r); cnt["crafted"] += 1
            assert rn32_exact(2 * S + (Su - S) - 1, shift + 1) == v2; cnt["crafted"] += 1   # just below midpoint
            assert rn32_exact(2 * S + (Su - S) + 1, shift + 1) == up; cnt["crafted"] += 1   # just above midpoint
    # overflow
    big = (2 ** 128 - 2 ** 103) << 10
    assert rn32_exact(big, 10) == np.inf and rn32_exact(big - 1, 10) == np.float32(3.4028235e38); cnt["crafted"] += 2
    assert rn32_exact(0, 5).view(np.uint32) == 0; cnt["crafted"] += 1
    # random inner products, d = 96, exponents spread
    for _ in range(n_random):
        d = 96
        q = (rng.standard_normal(d) * 10.0 ** rng.uniform(-20, 5, d)).astype(np.float32)
        x = (rng.standard_normal(d) * 10.0 ** rng.uniform(-20, 5, d)).astype(np.float32)
        S = exact_ip(q, x)
        F = sum((Fraction(float(a)) * Fraction(float(b)) for a, b in zip(q, x)), Fraction(0))
        assert Fraction(S, 1 << SHIFT_IP) == F
        rn32_exact(S, SHIFT_IP); cnt["random_ip"] += 1
    return cnt


if __name__ == "__main__":
    print(selftest())
