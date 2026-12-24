"""Worst-case error budget for fp16 candidate generation vs. the fp32 reference score.

Evaluates the bound of the theory section (Lemma 1, Assumption 1, Lemma 2/3, Theorems 1-2) and checks the
margins used by the implementation (eps_topk = 3e-3 per side, eps_thr = 0.01).  Pure arithmetic: no GPU, no data.

Usage: python bounds.py [--out theory_bounds.json]
"""
import argparse
import datetime
import json
import math
import os
import sys

UH = 2.0 ** -11          # fp16 unit roundoff (round to nearest)
US = 2.0 ** -24          # fp32 unit roundoff
ETA = 2.0 ** -25         # half the fp16 subnormal spacing (absolute rounding error below 2^-14)
UF32 = 2.0 ** -149       # fp32 subnormal spacing: FAISS's FFMA has no .FTZ, each of its d roundings may add <= 2^-150
EPS_TOPK = 3e-3          # implementation: per-side top-K margin (candidate cut tau - 2*eps*scale)
EPS_THR = 1e-2           # implementation: threshold-mode margin (cut t - eps*scale)



def _code_hash_fields():
    """code-version fields (bench/prov.py hash_fields: twinflat_code_sha256, code_hash, frozen_release_hash)"""
    import importlib.util
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench", "prov.py")
    try:
        spec = importlib.util.spec_from_file_location("_prov_hash", p)
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        return m.hash_fields()
    except Exception as e:  # noqa: BLE001
        return {"twinflat_code_sha256": None, "code_hash_error": repr(e)}

def gamma(n, u):
    assert n * u < 1
    return n * u / (1 - n * u)


def budget(d, Q=1.0, X=1.0, H=None, out_round=UH):
    """Return the error components for ||q|| <= Q, ||x|| <= X.
    H: weighted height of the accumulation tree (Assumption 1); default 4d (block-size agnostic).
    out_round: relative rounding of the fp32 -> fp16 output conversion (u_h for RN, 2u_h for RZ)."""
    if H is None:
        H = 4 * d
    sq = math.sqrt(d)
    e_in = (2 * UH + UH ** 2) * Q * X + ETA * sq * (1 + UH) * (Q + X) + ETA ** 2 * d     # Lemma 1
    Qt, Xt = (1 + UH) * Q + ETA * sq, (1 + UH) * X + ETA * sq                             # ||fl16(q)||, ||fl16(x)||
    alpha = math.expm1(H * US)                                                          # Lemma 2
    e_acc = alpha * Qt * Xt
    e_out = out_round * (1 + alpha) * Qt * Xt + ETA                                     # fp16 output (top-K mode)
    e_ref = gamma(d, US) * Q * X + d * UF32                                             # Higham (3.5) + underflow
    return dict(d=d, Q=Q, X=X, H=H, alpha=alpha, input=e_in, accumulation=e_acc, output=e_out, reference=e_ref,
                E_thr=e_in + e_acc + e_ref, E_topk=e_in + e_acc + e_out + e_ref)


def min_eps_topk(b, scale):
    """smallest per-side eps with 2E + rho <= 2 eps scale, rho = (u_h + 2u_s)(|tau| + 2 eps scale) + eta the
    error of forming the cut fl16(fl32(tau - 2 eps scale)), |tau| <= (1+gamma_d)QX + E (Theorem 2)."""
    E = b["E_topk"]
    tau = (1 + gamma(b["d"], US)) * b["Q"] * b["X"] + E      # |tau| <= |s_j| + E
    r = UH + 2 * US
    return (2 * E + r * tau + ETA) / (2 * scale * (1 - r))


def min_eps_thr(b, scale, t=1.0, triton=True):
    """smallest eps with E + rounding(cut) <= eps*scale (Thm 1). Triton compares the fp32 accumulator with an fp32
    cut; the cuBLAS fallback compares fp16 scores with a cut rounded to fp16."""
    if triton:
        return (b["E_thr"] + US * abs(t)) / (scale * (1 - US))
    return (b["E_topk"] + UH * abs(t) + ETA) / (scale * (1 - UH))


def max_safe_d(eps, kind, **kw):
    d = 1
    while True:
        b = budget(d, **kw)
        m = min_eps_topk(b, 1.0) if kind == "topk" else min_eps_thr(b, 1.0)
        if m > eps:
            return d - 1
        d += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                 "../../results/theory_bounds.json"))
    a = ap.parse_args()
    rows = []
    print(f"{'d':>5} {'input':>9} {'accum':>9} {'output':>9} {'ref':>9} {'E_topk':>9} {'E_thr':>9} "
          f"{'eps_topk*':>10} {'ok':>3} {'eps_thr*':>9} {'ok':>3} {'eps_topk* (Hopper b=16, RZ out)':>32}")
    for d in (96, 128, 200, 512, 1024):
        b = budget(d)
        et, er = min_eps_topk(b, 1.0), min_eps_thr(b, 1.0)
        er16 = min_eps_thr(b, 1.0, triton=False)
        hb = budget(d, H=2 * 17 * math.ceil(d / 16), out_round=2 * UH)               # pessimistic output rounding
        eh = min_eps_topk(hb, 1.0)
        rows.append(dict(b, min_eps_topk=et, min_eps_thr_triton=er, min_eps_thr_fp16_fallback=er16,
                         safe_topk=et <= EPS_TOPK, safe_thr=er <= EPS_THR and er16 <= EPS_THR,
                         hopper_b16_rz_output=dict(H=hb["H"], E_topk=hb["E_topk"], min_eps_topk=eh)))
        print(f"{d:5d} {b['input']:9.3e} {b['accumulation']:9.3e} {b['output']:9.3e} {b['reference']:9.3e} "
              f"{b['E_topk']:9.3e} {b['E_thr']:9.3e} {et:10.3e} {'Y' if et <= EPS_TOPK else 'N':>3} "
              f"{er:9.3e} {'Y' if er <= EPS_THR else 'N':>3} {eh:32.3e}")
    dmax_topk = max_safe_d(EPS_TOPK, "topk")
    dmax_thr = max_safe_d(EPS_THR, "thr")
    print(f"largest d for which eps_topk={EPS_TOPK} is certified (H=4d, RN output): {dmax_topk}")
    print(f"largest d for which eps_thr={EPS_THR} is certified (Triton path, H=4d): {dmax_thr}")
    res = dict(provenance=dict(script=os.path.basename(__file__), args=sys.argv[1:],
                               date=datetime.datetime.now().isoformat(timespec="seconds"),
                               note="analytic bound, no GPU, no data", **_code_hash_fields()),
               constants=dict(u_h=UH, u_s=US, eta=ETA, eps_topk=EPS_TOPK, eps_thr=EPS_THR,
                              accumulation_model="H = 4d (Assumption 1), alpha = exp(H u_s) - 1"),
               rows=rows, max_d_eps_topk=dmax_topk, max_d_eps_thr=dmax_thr)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
