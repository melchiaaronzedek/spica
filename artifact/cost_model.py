"""Kept-pair and time model of the certified ladder kernel (engine_r14 twinflat/ext10.py), used by ladder2/*.

Kept pairs. For one query row with scores s_j (exact fp64), the kernel keeps column j when s_j + E_j + tau >= cut, with
cut = (K-th largest block maximum of s - E) - 2 tau - 2 u_ref ||q|| xmax and E_j = (eq + g ||qh||) ||xh_j|| + ||q|| ex_j.
keep_rows() evaluates that rule on a list of scores, with the bound constants of ext10.PREC. The screen's own rounding
error is left out (it is inside E). No measured kept count enters.

Time. P = M N pairs, KP = d rounded up to 64, tiles of 128 x 128 pairs, N_T = ceil(M/128) ceil(N/128):
  T = c + P (h + kappa KP / r_l) + gamma O + r0 + S (rho + rho_d d),   r_l = tensor-core rate of the rung over fp16's (Table ladder)
  O = tiles that hold at least one kept pair (the kernel's `if tot > 0` branch), S = kept pairs.
The calibration cells all have the same P, so c and r0 come from the recorded phase times, not from the call time.
tile_occupancy() gives O from per-row kept counts (a tile covers 128 rows and 1/ceil(N/128) of the columns)."""
import math
import numpy as np

SAFE = 1 + 2.0 ** -20
U24 = 2.0 ** -24
TAU_ABS = 2.0 ** -100
PREC = {"tf32": (2.0 ** -10, 2.0 ** -126, 30, 2.0 ** -23), "bf16": (2.0 ** -7, 2.0 ** -126, 30, 2.0 ** -23),
        "fp16": (2.0 ** -10, 2.0 ** -14, 15, 2.0 ** -23), "fp8": (2.0 ** -3, 2.0 ** -6, 8, 2.0 ** -13),
        "int8": None, "fp32": (0.0, 0.0, None, 2.0 ** -23)}      # = ext10.PREC of engine_r14
PREC_V21 = dict(PREC, bf16=(2.0 ** -8, 2.0 ** -126, 60, 2.0 ** -23))   # the constant model_ladder14.py used for bf16
RATE = {"fp16": 1.0, "bf16": 1.0, "tf32": 494 / 989, "int8": 1979 / 989, "fp8": 1979 / 989}
MAX_PAIRS = 60_000_000


def kpad(d):
    return ((d + 63) // 64) * 64


def gamma_(n, u):
    return n * u / (1 - n * u)


def row_err(an, am, d, prec, table=PREC):
    """||a - ah|| bound, ||ah|| bound from the row norm an and max |entry| am (Screen._quant_rows)"""
    if prec == "int8":
        s = np.maximum(am / 127.0, 2.0 ** -60)
        e = s * (0.5 + 2.0 ** -17) * math.sqrt(d) * SAFE
        return e, an + e
    u, eta, emax, _ = table[prec]
    if prec == "fp32":
        return np.zeros_like(an), an
    _, k = np.frexp(np.where(am > 0, am, 1.0))
    e = (u * an + eta * 2.0 ** (-(emax - k).astype(np.float64)) * math.sqrt(d)) * SAFE
    return e, an + e


def acc_unit(prec, KP, table=PREC):
    return 2.0 ** -21 if prec == "int8" else gamma_(KP, table[prec][3]) + 2.0 ** -22


def keep_row(s, ids, qn, qm, xn, xm, xhmax, xmax, d, K, prec, table=PREC, blockmax=True):
    """kept count of one row. s: scores of the listed columns (any order), ids/xn/xm: their ids, norms, max |entry|.
    -> (count, True if the smallest listed score is still kept, i.e. the list was too short)"""
    KP = kpad(d)
    eq, qhn = row_err(np.array([qn]), np.array([qm]), d, prec, table)
    ex, xhn = row_err(xn, xm, d, prec, table)
    E = (eq[0] + acc_unit(prec, KP, table) * SAFE * qhn[0]) * xhn + qn * ex
    tau = 2.0 ** -21 * (qhn[0] * xhmax + qn * xmax) + TAU_ABS
    L = s - E
    if blockmax:                                   # pass 1 keeps one value per block of 128 columns
        if ids is None:                            # every column, in id order
            L = np.maximum.reduceat(L, np.arange(0, len(L), 128))
        else:
            b = ids // 128
            o = np.lexsort((-L, b)); f = np.ones(len(o), bool); f[1:] = b[o][1:] != b[o][:-1]
            L = L[o][f]
    if len(L) < K:
        return len(s), True
    Lk = np.partition(L, len(L) - K)[len(L) - K] - tau
    cut = Lk - 2 * U24 * qn * xmax - tau
    k = s + E + tau >= cut
    return int(k.sum()), bool(k[np.argmin(s)])


def keep_row_all(s, qn, qm, ex, xhn, d, Ks, prec, xmax, table=PREC):
    """keep_row for every column of the collection, several K at once -> list of counts"""
    KP = kpad(d); eq, qhn = row_err(np.array([qn]), np.array([qm]), d, prec, table)
    E = (eq[0] + acc_unit(prec, KP, table) * SAFE * qhn[0]) * xhn + qn * ex
    tau = 2.0 ** -21 * (qhn[0] * float(xhn.max()) + qn * xmax) + TAU_ABS
    L = np.sort(np.maximum.reduceat(s - E, np.arange(0, len(s), 128)))[::-1]; U = s + E + tau
    return [int((U >= L[K - 1] - tau - 2 * U24 * qn * xmax - tau).sum()) if len(L) >= K else len(s) for K in Ks]


def tile_occupancy(counts, M, N, reps=200, seed=0):
    """expected occupied 128 x 128 tiles of a call with M rows whose per-row kept counts are drawn from `counts`,
    columns spread evenly: per block of rows with total c, N_B (1 - exp(-c / N_B)). A bootstrap over rows."""
    counts = np.asarray(counts, float); NB = math.ceil(N / 128); rng = np.random.default_rng(seed)
    full, rest = divmod(M, 128)
    def occ(m):
        c = counts[rng.integers(0, len(counts), (reps, m))].sum(1)
        return float((NB * -np.expm1(-c / NB)).mean())
    return full * occ(128) + (occ(rest) if rest else 0.0)


TH = ["c_ms", "r0_ms", "h_ps_per_pair", "kappa_ps_per_100dim", "gamma_ms_per_1e5_tiles", "rho_ms_per_1e6_pairs", "rhod_ms_per_1e9_pair_dims"]


def pass_features(M, N, d, prec, O):
    """the two GEMM passes: per pair, per pair and padded dimension at the rung's rate, per occupied tile"""
    P = M * N
    return np.array([P * 1e-9, P * 1e-9 * kpad(d) / RATE[prec] * 1e-2, O * 1e-5])


def rescore_features(d, S):
    return np.array([1.0, S * 1e-6, S * d * 1e-9])


def predict_ms(th, M, N, d, prec, S, O):
    """th = [c, r0, h, kappa, gamma, rho, rhod]: outside the phases + re-score + passes"""
    c, r0, h, k, g, r, rd = th
    return float(c + rescore_features(d, S) @ [r0, r, rd] + pass_features(M, N, d, prec, O) @ [h, k, g])
