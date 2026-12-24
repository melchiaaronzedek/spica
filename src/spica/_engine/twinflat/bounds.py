"""Error bounds for low-precision inner products (pure Python + torch; runs on CPU or GPU).

Notation: q, x are the fp32 vectors; q^ = deq(fl(q)), x^ = deq(fl(x)) the stored low-precision vectors after any
scaling, mapped back to real numbers; dq = q^ - q, dx = x^ - x. The kernel forms the products q^_i x^_i (exact for
fp16, bf16, fp8 and int8 operands in a >= fp32 accumulator), sums them in the accumulator, and rounds the result
to the output format. Then

  |s^ - q.x| <= |q^.x^ - q.x| + |accumulation error| + |output rounding|
  |q^.x^ - q.x| <= ||dq|| ||x|| + ||q|| ||dx|| + ||dq|| ||dx||                  (Cauchy-Schwarz)
  |accumulation error| <= g_acc * ||q^|| ||x^||                                (recursive summation, any order,
                                                                               sum |q^_i x^_i| <= ||q^|| ||x^||)
  |output rounding| <= max(u_out (1 + g_acc) ||q^|| ||x^||, half the output's subnormal spacing)
The certificate compares with FAISS's fp32 score, not the real q.x, so gamma_d(2^-24) ||q|| ||x|| (Higham 3.5) is
added, plus d * 2^-149 for FAISS's gradual underflow (ref_term). The output rounding term is
max(u_out (1 + g_acc) ||q^|| ||x^||, SUB_HALF[out]) (out_term; eta = 2^-25 for fp16, Lemma 2). The IP path forms
the cut tau - 2m / t - m in fp64 and rounds it DOWN to fp32 and then DOWN to the score format (fp16 / bf16), so
no rounding term is needed for it (cut="directed"); callers that form it in fp32 with round to nearest use cut="fp32", which adds 2^-23 (||q^|| ||x^|| + ||q|| ||x||). All norms are computed in fp64 and rounded up.
BOUND = "theory" in twinflat instead uses the worst-case budget of code/theory/bounds.py (fp16 only) with
Q = max ||q||, X = max ||x|| per batch, floored by the fixed margins 3e-3 / 1e-2 times max(1, Q X).

"a-posteriori" uses the measured ||dq|| of every query row and max ||dx|| over the index (rigorous for the given
arithmetic model). "a-priori" uses the worst case ||dq|| <= u ||q|| + sqrt(d) * h, h = half the subnormal spacing.

Accumulator models.
  fp16 / bf16 tensor cores accumulate in fp32 but may align and truncate inside a multi-term add (Fasi et al.,
  "Numerical behavior of NVIDIA tensor cores", PeerJ CS 2021); g_acc = gamma_d(2^-22) (twice the truncation unit)
  covers that behaviour. int8 accumulates exactly in int32 (|sum| < 2^31); the int -> fp32 conversion and two
  scaling products add 3 * 2^-24.
  fp8 (e4m3): the width of Hopper's fp8 MMA accumulator is not documented by the vendor; reports put it near 14
  bits, promoted to fp32 every 32-element K step when fast accumulation is off. We model that as
  g_acc = 32 * 2^-13 + gamma_d(2^-22). Because the model is not vendor-specified, fp8 is never reported as
  "certified", only as "model" (see status()).
"""
import math

UNIT = {"fp16": 2.0 ** -11, "bf16": 2.0 ** -8, "fp8": 2.0 ** -4, "fp32": 2.0 ** -24}
# half the spacing of subnormals (absolute, in the scaled domain) -- the error floor for tiny components
SUB_HALF = {"fp16": 2.0 ** -25, "bf16": 2.0 ** -134, "fp8": 2.0 ** -10, "fp32": 2.0 ** -150}
FP8_MAX = 448.0
INT8_MAX = 127.0
OUT_FORMAT = {"fp16": "fp16", "bf16": "bf16", "fp8": "fp16", "int8": "fp32"}   # output of the torch scoring path
SLACK = 1.0 + 1e-4          # extra safety factor; the norms themselves are fp64, rounded up (core.norm64_up)


TC_BLOCK = 16               # products per tensor-core block FMA (fp16 / bf16 wgmma k16 on Hopper)


def acc_height(DP, b=TC_BLOCK):
    """weighted height H of the accumulation tree (Assumption 1) of a k-loop over the zero-padded dimension DP:
    ceil(DP / b) chained block FMAs of b products plus the accumulator, each node weighing 2 (b + 1)"""
    return 2 * (b + 1) * (-(-DP // b))


def acc_height_ok(d, DP, b=TC_BLOCK):
    """H <= 4 d (Assumption 1), counting the padded zero products. With DP = 32 ceil(d / 32) it fails exactly for
    d <= 16 and d = 33; those dimensions are searched by FAISS itself (IndexFlatIP / IndexFlatL2 _ready)"""
    return acc_height(DP, b) <= 4 * d


def gamma(n, u):
    nu = n * u
    assert nu < 1, (n, u)
    return nu / (1.0 - nu)


def acc_term(prec, d):
    if prec == "int8":
        return 3 * 2.0 ** -24
    g = gamma(d, 2.0 ** -22)
    if prec == "fp8":
        return 32 * 2.0 ** -13 + g
    return g


def out_unit(prec, out=None):
    out = out or OUT_FORMAT[prec]
    return UNIT[out] if out != "fp32" else 2.0 ** -24


def _floor_at(a, c):
    """max(a, c) elementwise for a float, numpy array or torch tensor a and a Python float c"""
    if hasattr(a, "clamp"):
        return a.clamp(min=c)
    if hasattr(a, "dtype") and hasattr(a, "shape"):
        import numpy as _np
        return _np.maximum(a, c)
    return max(a, c)


UF32 = 2.0 ** -149          # fp32 subnormal spacing: an FMA/add whose result is subnormal errs by <= UF32 / 2


def ref_term(d, qn, xn):
    """|FAISS's fp32 score - q.x| for an fp32 dot product of length d in any order (Higham 3.5 plus underflow):
    gamma_d(2^-24) ||q|| ||x|| assumes no underflow; FAISS's FFMA has no .FTZ, so each of the d roundings can add
    an absolute error <= 2^-150 when its result is subnormal; d * 2^-149 covers that with a factor of 2"""
    return gamma(d, 2.0 ** -24) * qn * xn + d * UF32


def out_term(prec, out, g, qh, xh):
    """|rounding of the accumulator to the output format| (Lemma 2): round to nearest errs by <= u_out |acc| in the
    normal range and by <= half the subnormal spacing (eta = 2^-25 for fp16) below it, so the term is
    max(u_out (1 + g) ||q^|| ||x^||, SUB_HALF[out]). The paper's E_topk adds eta instead of taking the max; that is
    larger, so it bounds this term too. Without the eta floor the bound is false when every score lies in the fp16
    subnormal range (counterexample: tests/test_cpu.py TestEtaCounterexample)"""
    out = out or OUT_FORMAT[prec]
    return _floor_at(out_unit(prec, out) * (1 + g) * qh * xh, SUB_HALF[out])


def combine(dq, qn, dx, xn, d, prec, out=None, cut="fp32", g=None):
    """the bound for every query row (works on floats, numpy arrays or torch tensors).
    dq, qn: per-row ||q^ - q|| and ||q||; dx, xn: max over index rows of ||x^ - x|| and ||x||.
    The norms are expected in fp64, rounded up (twinflat.core.norm64_up). cut="fp32": the caller forms the cut
    tau - 2m / t - m in fp32 (round to nearest), covered by e_cut; cut="directed": the caller forms it in fp64 and
    rounds it down (twinflat's IP path, Theorems 1 and 2 as written), so e_cut = 0.
    g: the accumulation factor alpha (default acc_term(prec, d); code/theory/tree_bound.py compares variants)."""
    e = dq * xn + qn * dx + dq * dx
    qh, xh = qn + dq, xn + dx
    g = acc_term(prec, d) if g is None else g
    e_ref = ref_term(d, qn, xn)                      # the reference (FAISS fp32 SGEMM) is itself rounded
    e_cut = 2.0 ** -23 * (qh * xh + qn * xn) if cut == "fp32" else 0.0   # forming the cut in fp32 (nearest)
    return (e + g * qh * xh + out_term(prec, out, g, qh, xh) + e_ref + e_cut) * SLACK


FP16_IN_FLOOR = SUB_HALF["fp16"]   # per-element absolute input error of the fp16 copy; the
                                   # package sets it to core.FP16_IN_FLOOR[core.FP16_NORMAL] (2^-15 + 2^-25 for "snap")


def apriori_dnorm(prec, d, norm, absmax=None):
    """worst-case ||fl(v) - v|| for one vector of norm `norm` (absmax = max |v_i|, needed for scaled formats)"""
    if prec in ("fp16", "bf16"):
        floor = max(SUB_HALF[prec], FP16_IN_FLOOR) if prec == "fp16" else SUB_HALF[prec]   # G3
        return UNIT[prec] * norm + math.sqrt(d) * floor
    if prec == "fp8":                         # per-tensor scale s = absmax / 448; relative u, floor s * 2^-10
        s = (absmax if absmax is not None else norm) / FP8_MAX
        return UNIT["fp8"] * norm + math.sqrt(d) * SUB_HALF["fp8"] * s
    if prec == "int8":                        # per-row scale s = absmax / 127; |error_i| <= s / 2
        s = (absmax if absmax is not None else norm) / INT8_MAX
        return 0.5 * s * math.sqrt(d)
    raise ValueError(prec)


def apriori(prec, d, qn=1.0, xn=1.0, out=None):
    """worst-case bound for unit-roundoff arithmetic, vectors of norms qn, xn (absmax <= norm)"""
    return combine(apriori_dnorm(prec, d, qn), qn, apriori_dnorm(prec, d, xn), xn, d, prec, out)


def status(prec, margin_mult, mode="aposteriori"):
    """'certified' when the margin covers a rigorous bound, 'model' when it covers a bound that rests on an
    undocumented accumulator model (fp8), else 'uncertified'."""
    if margin_mult < 1.0:
        return "uncertified"
    return "model" if prec == "fp8" else "certified"


def l2_terms(dq, qn, dx, xn, d):
    """Squared-L2 bounds for the fp16 tensor-core prefilter (works on floats, numpy arrays or torch tensors).
    dq, qn: per-row ||q^ - q|| and ||q||; dx, xn: max over index rows of ||x^ - x|| and ||x||.
    FAISS: g = fl(Xn + fl(-2 s)) (Xn = FAISS's fp32 ||x||^2, s = its fp32 dot), D = max(0, fl(g + Qn)).
    TwinFlat: g^ = fl(Xn + (-2) v), v = the fp16 tensor-core dot with fp32 accumulation and output, |v - s| <= E_ip
    (combine(..., 'fp16', 'fp32'): covers |v - q.x| and |s - q.x|). With u = 2^-24, gam = gamma_{d+4}(u) and the
    norms inflated by (1 + gam) for their own fp32 rounding (|Xn| <= X^2 (1 + gam), |s| <= Q X (1 + gam)):
      E_g = 2 E_ip (1 + u) + 2 u (X^2 + 2 Q X)(1 + gam)              >= |g^ - g|
            (|(Xn - 2v)(1 + e2) - (Xn - 2s)(1 + e1)| <= 2|v - s| + u |Xn - 2v| + u |Xn - 2s|)
      E_D = E_g + u (Q + X)^2 (1 + gam)(1 + u)                       >= |D - max(0, g^ + Qn)|
            (|fl(g + Qn) - (g^ + Qn)| <= |g - g^| + u |g + Qn|, and max(0, .) is 1-Lipschitz)
    Returns (E_g, E_D), each times SLACK."""
    u = 2.0 ** -24
    gam = gamma(d + 4, u)
    infl = 1.0 + gam
    Q, X = qn * infl, xn * infl
    e_ip = combine(dq * infl, Q, dx * infl, X, d, "fp16", "fp32")       # includes d * 2^-149 (ref_term)
    # underflow (no FTZ): FAISS's squared norms take <= d + 4 roundings, each adding <= 2^-150 when subnormal, so
    # |Xn| <= X^2 (1 + gam) + (d + 4) 2^-149; the two g roundings and the D rounding add <= 2^-150 each
    uf = (d + 4) * UF32
    e_g = (2.0 * e_ip * (1.0 + u) + 2.0 * u * ((X * X + uf) + 2.0 * Q * X) * infl + 2.0 * UF32) * SLACK
    e_d = (e_g + u * ((Q + X) ** 2 + 2.0 * uf) * infl * (1.0 + u) + UF32) * SLACK
    return e_g, e_d
