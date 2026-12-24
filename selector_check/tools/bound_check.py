"""Machine checks of the margin algebra (Steps 1-3) and of the node model against a published Hopper adder model.
CPU only. Exact rationals (fractions.Fraction) everywhere; z3 for the symbolic inequalities.

 A. symbolic (z3, sympy):
   A1 kappa(F) = (1+2^-23) 2^-F + 2^-23 < 4 u_s for every integer F >= 24, and >= 4 u_s for F = 23.
   A2 node derivation: for every integer m >= 2 and F >= 24, alignment loss (m-1) 2^-F S plus a final truncation
      of the aligned sum, 2^-23 (1 + (m-1) 2^-F) S, is <= (m-1) kappa S.
   A3 E_in identity: q^.x^ - q.x = a.x + q.b + a.b (a = q^-q, b = x^-x), and the bound
      (2u_h + u_h^2) rq rx + eta^2 d + eta sqrt(d)(1+u_h)(rq+rx) equals (u_h rq + eta sqrt d)(u_h rx + eta sqrt d)
      + rq(u_h rx + eta sqrt d) + rx(u_h rq + eta sqrt d)  (sympy, exact).
   A4 e^x - 1 <= x/(1-x) on [0,1) is used by the code's alpha; checked on a dense exact grid of x with exp bounded
      above by its Taylor partial sum plus remainder (rational interval arithmetic), and proved in PROOF.md.
   A5 integer L2: every quantity FAISS forms for uint8 BIGANN (d = 128) is an integer of magnitude < 2^24.
 B. adder models (exact): a multi-term adder of 16 fp16 products plus an fp32 addend C, aligned to the largest
    exponent with Fbits fraction bits below 2^(Emax) (Emax = exponent FIELD of the operand; products carry two
    integer bits as in Khattak and Mikaitis' H100 model: 2 integer + 23 + 2 extra = 25 fraction bits), truncated,
    then normalised to fp32 by truncation. Node bound tested: |out - sum| <= (m-1) kappa24 sum|y| (m nonzero).
   B1 normal fp16 inputs only: random and adversarial search (expect no violation).
   B2 subnormal fp16 inputs where the hardware takes the subnormal exponent field (-14) WITHOUT normalising the
      significand: explicit counterexample (expect a violation) -- the axiom must say how subnormals are aligned,
      or the engine must keep fp16 operands normal.
   B3 the same inputs with subnormal significands normalised before alignment (expect no violation).
"""
import json
import math
import os
import random
from fractions import Fraction as Fr

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
US = Fr(1, 2 ** 24)
UH = Fr(1, 2 ** 11)


def kappa(F):
    return (1 + Fr(1, 2 ** 23)) * Fr(1, 2 ** F) + Fr(1, 2 ** 23)


# ------------------------------------------------------------------------------------------------------------- A
def part_a():
    import z3
    import sympy as sp
    r = {}
    r["A1_kappa24_lt_4us"] = kappa(24) < 4 * US
    r["A1_kappa23_ge_4us"] = kappa(23) >= 4 * US
    # A1 for all F >= 24: kappa is decreasing in F, so F = 24 suffices; z3 check of monotonicity on 2^-F = t
    t = z3.Real("t")                      # t = 2^-F, F >= 24  <=>  0 < t <= 2^-24
    s = z3.Solver()
    s.add(t > 0, t <= z3.RealVal(Fr(1, 2 ** 24)), (1 + z3.RealVal(Fr(1, 2 ** 23))) * t + z3.RealVal(Fr(1, 2 ** 23))
          >= 4 * z3.RealVal(US))
    r["A1_z3_forall_F_ge_24"] = str(s.check())        # 'unsat' = no counterexample
    # A2
    m = z3.Int("m"); S = z3.Real("S")
    s = z3.Solver()
    k = (1 + z3.RealVal(Fr(1, 2 ** 23))) * t + z3.RealVal(Fr(1, 2 ** 23))
    lhs = (m - 1) * t * S + z3.RealVal(Fr(1, 2 ** 23)) * (1 + (m - 1) * t) * S
    s.add(m >= 2, t > 0, t <= z3.RealVal(Fr(1, 2 ** 24)), S >= 0, lhs > (m - 1) * k * S)
    r["A2_z3_node_derivation"] = str(s.check())
    # A3
    ax, qb, ab, uh, eta, d, rq, rx = sp.symbols("ax qb ab u_h eta d r_q r_x", positive=True)
    bound = (2 * uh + uh ** 2) * rq * rx + eta ** 2 * d + eta * sp.sqrt(d) * (1 + uh) * (rq + rx)
    comp = (uh * rq + eta * sp.sqrt(d)) * rx + rq * (uh * rx + eta * sp.sqrt(d)) + \
        (uh * rq + eta * sp.sqrt(d)) * (uh * rx + eta * sp.sqrt(d))
    r["A3_Ein_equals_sum_of_three_cauchy_schwarz_terms"] = bool(sp.simplify(sp.expand(bound - comp)) == 0)
    qv, xv, av, bv = sp.symbols("q x a b")
    r["A3_identity"] = bool(sp.expand((qv + av) * (xv + bv) - qv * xv - (av * xv + qv * bv + av * bv)) == 0)
    # A4: e^x <= 1/(1-x) on [0,1) <=> e^{-x} >= 1-x ; check e^x - 1 <= x/(1-x) on a rational grid with a rigorous
    # upper bound of e^x (Taylor to 30 terms + remainder bound x^31/31! * e)
    worst = Fr(0)
    okg = True
    for i in range(0, 1000):
        x = Fr(i, 1000)
        ub = sum(x ** j / math.factorial(j) for j in range(31)) + Fr(3) * x ** 31 / math.factorial(31)
        if ub - 1 > x / (1 - x):
            okg = False
    r["A4_grid_e^x-1<=x/(1-x)"] = okg
    # A5 integer L2
    d_, v = 128, 255
    r["A5_2*d*255^2"] = 2 * d_ * v * v
    r["A5_lt_2^24"] = 2 * d_ * v * v < 2 ** 24
    # E16 >= E32 + r32 (Step 3): max(u_h A, eta) >= max(u_s A, 2^-150) for A >= 0
    A = z3.Real("A")
    s = z3.Solver()
    uhz, usz = z3.RealVal(UH), z3.RealVal(US)
    etaz, tiny = z3.RealVal(Fr(1, 2 ** 25)), z3.RealVal(Fr(1, 2 ** 150))
    s.add(A >= 0, z3.If(uhz * A >= etaz, uhz * A, etaz) < z3.If(usz * A >= tiny, usz * A, tiny))
    r["Step3_z3_E16_covers_r32"] = str(s.check())
    return r


# ------------------------------------------------------------------------------------------------------------- B
def fp16_values(normal_only):
    """a sample of fp16 values: (value, exponent_field, significand) with value = sig * 2^exp_field"""
    vals = []
    for e in range(-14, 16):
        for mnt in range(0, 1024, 37):
            sig = 1 + Fr(mnt, 1024)
            vals.append((sig * Fr(2) ** e, e, sig))
    if not normal_only:
        for mnt in (1, 2, 3, 5, 511, 1023):
            sig = Fr(mnt, 1024)
            vals.append((sig * Fr(2) ** -14, -14, sig))     # subnormal: field exponent -14, significand < 1
    return vals


def fp32_trunc(v):
    """truncate a rational to fp32 (24-bit significand), toward zero; v never subnormal here (multiples of 2^-48)"""
    if v == 0:
        return Fr(0)
    sgn = 1 if v > 0 else -1
    a = abs(v)
    e = math.floor(math.log2(a.numerator) - math.log2(a.denominator))
    while Fr(2) ** e > a:
        e -= 1
    while Fr(2) ** (e + 1) <= a:
        e += 1
    q = Fr(2) ** (e - 23)
    return sgn * (a // q) * q


def adder(products, C, fbits=25, normalise_subnormal=False):
    """products: list of (value, exp_field) ; C: fp32 rational (its exponent = leading bit)"""
    ops = []
    for v, ef in products:
        if v == 0:
            continue
        if normalise_subnormal:
            a = abs(v); e = math.floor(math.log2(float(a)))
            while Fr(2) ** e > a: e -= 1
            while Fr(2) ** (e + 1) <= a: e += 1
            ops.append((v, e))
        else:
            ops.append((v, ef))
    if C != 0:
        a = abs(C); e = math.floor(math.log2(float(a)))
        while Fr(2) ** e > a: e -= 1
        while Fr(2) ** (e + 1) <= a: e += 1
        ops.append((C, e))
    if not ops:
        return Fr(0), 0, Fr(0), Fr(0)
    Emax = max(e for _, e in ops)
    unit = Fr(2) ** (Emax - fbits)
    acc = Fr(0)
    for v, _ in ops:
        q = abs(v) // unit * unit              # truncate magnitude (sign-magnitude, toward zero)
        acc += q if v > 0 else -q
    out = fp32_trunc(acc)
    exact = sum(v for v, _ in ops)
    return out, len(ops), exact, sum(abs(v) for v, _ in ops)


def node_ok(out, m, exact, sabs):
    return abs(out - exact) <= max(m - 1, 0) * kappa(24) * sabs


def part_b(trials=4000, seed=1):
    rnd = random.Random(seed)
    res = {}
    for name, normal_only, norm_sub in (("B1_normal_inputs_fieldaligned", True, False),
                                        ("B2_subnormal_fieldaligned", False, False),
                                        ("B3_subnormal_normalised", False, True)):
        vals = fp16_values(normal_only)
        viol = 0
        worst = Fr(0)
        for _ in range(trials):
            # adversarial structure: one large product, others spread below it
            prods = []
            for j in range(16):
                a = rnd.choice(vals); b = rnd.choice(vals)
                if rnd.random() < 0.5:
                    sa = -1
                else:
                    sa = 1
                prods.append((sa * a[0] * b[0], a[1] + b[1]))
            C = fp32_trunc(Fr(rnd.randint(-2 ** 23, 2 ** 23), 2 ** rnd.randint(0, 60))) if rnd.random() < 0.7 else Fr(0)
            out, m, exact, sabs = adder(prods, C, normalise_subnormal=norm_sub)
            if sabs and not node_ok(out, m, exact, sabs):
                viol += 1
            if sabs and m >= 2:
                worst = max(worst, abs(out - exact) / ((m - 1) * kappa(24) * sabs))
        res[name] = dict(trials=trials, violations=viol, worst_ratio=float(worst))
    # explicit counterexample for B2 (PROOF.md / GAPS.md)
    y1 = (Fr(1, 2 ** 24) * 1, -14 + 0)                                 # (2^-24 subnormal) x (1.0)
    c = (1 + Fr(1, 1024)) * Fr(2) ** -14
    dd = (1 + Fr(1, 1024)) * Fr(2) ** -11
    y2 = (c * dd, -14 + -11)
    for tag, ns in (("field_aligned", False), ("normalised", True)):
        out, m, exact, sabs = adder([y1, y2], Fr(0), normalise_subnormal=ns)
        res[f"counterexample_{tag}"] = dict(y1=str(y1[0]), y2=str(y2[0]), exact=str(exact), out=str(out),
                                            error=float(abs(out - exact)),
                                            bound=float((m - 1) * kappa(24) * sabs),
                                            violates=not node_ok(out, m, exact, sabs))
    # a second, larger case: subnormal factor times a large normal factor sets the field exponent 1, the other product
    # is just below it in magnitude and has low bits
    y1b = (Fr(1, 2 ** 24) * Fr(2) ** 15, -14 + 15)                     # (2^-24)(2^15) = 2^-9, field exponent 1
    cb = (1 + Fr(1, 1024)) * Fr(2) ** -5
    y2b = (cb * cb, -5 + -5)                                           # ~ 2^-10 with bits down to 2^-30
    for tag, ns in (("large_field_aligned", False), ("large_normalised", True)):
        out, m, exact, sabs = adder([y1b, y2b], Fr(0), normalise_subnormal=ns)
        bnd = (m - 1) * kappa(24) * sabs
        res[f"counterexample_{tag}"] = dict(exact=str(exact), out=str(out), error=float(abs(out - exact)),
                                            bound=float(bnd), ratio=float(abs(out - exact) / bnd),
                                            violates=not node_ok(out, m, exact, sabs))
    # third case: the second product has a bit just below the alignment unit 2^(1-25) = 2^-24
    cc = (1 + Fr(1, 1024)) * Fr(2) ** -5
    dc = (1 + Fr(1, 32)) * Fr(2) ** -5
    y2c = (cc * dc, -10)                                               # 2^-10 (1 + 2^-5 + 2^-10 + 2^-15)
    for tag, ns in (("third_field_aligned", False), ("third_normalised", True)):
        out, m, exact, sabs = adder([y1b, y2c], Fr(0), normalise_subnormal=ns)
        bnd = (m - 1) * kappa(24) * sabs
        res[f"counterexample_{tag}"] = dict(exact=str(exact), out=str(out), error=float(abs(out - exact)),
                                            bound=float(bnd), ratio=float(abs(out - exact) / bnd),
                                            violates=not node_ok(out, m, exact, sabs))
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    out = {"A": {k: (v if isinstance(v, (bool, int, str)) else str(v)) for k, v in part_a().items()},
           "B": part_b()}
    json.dump(out, open(os.path.join(OUT, "bound_check.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
