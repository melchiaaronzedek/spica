"""review1: independent checks of PROOF section 9 (il2). CPU only."""
import json, os, itertools, random
import numpy as np
out = {}
# (1) per-component range of 2 q8 x8 + 256 x8 - x^2 (the summand of 2S + colc), all 65,536 (q, x) in [0,255]^2
q = np.arange(256, dtype=np.int64)[:, None]; x = np.arange(256, dtype=np.int64)[None, :]
t = 2 * (q - 128) * (x - 128) + 256 * (x - 128) - x * x
assert (t == 2 * q * x - 256 * q - x * x).all()
out["summand_2S_plus_colc_range"] = [int(t.min()), int(t.max())]
key = 2 * q * x - x * x                       # summand of key = 2 q.x - |x|^2
out["summand_key_range"] = [int(key.min()), int(key.max())]
for d in (128, 129, 130, 136):
    out[f"d{d}"] = dict(max_abs_2S_plus_colc=int(d * max(-t.min(), t.max())), lt_2p24=bool(d * max(-t.min(), t.max()) < 2 ** 24),
                        proof_claimed_bound=int(d * (2 * 128 * 128 + 256 * 128 + 255 * 255)) if d == 128 else None,
                        gemm_partial_sum_2d255sq=2 * d * 255 * 255, eligibility_formula_passes=bool(2 * d * 255 * 255 < 2 ** 24),
                        max_abs_S=int(d * 128 * 128), rowc_max=256 * 255 * d)
# (2) sentinel map in fp32
F = np.float32(np.finfo(np.float32).max)
qn = np.float32(128 * 255 * 255)
out["sentinel"] = dict(FLT_MAX_minus_qn_eq_FLT_MAX=bool(F - qn == F), neg_of_that=float(-(F - qn)),
                       qn_minus_negFLT_MAX_eq_FLT_MAX=bool(qn - (-F) == F), roundtrip_assert=bool((F - qn) + qn == F),
                       FLT_MAX_is_integer=bool(F == np.round(F)))
# (3) block-maximum completeness with K+1 blocks: random small tiles with heavy ties and arbitrary tie-breaking among
#     equal block maxima; property: sorted top (K+1) values of the gathered candidates == sorted top (K+1) of the tile
rnd = random.Random(7); bad = n = 0
for _ in range(200000):
    BW = rnd.choice((1, 2, 4)); K = rnd.randint(1, 5); nb = rnd.randint(K + 1, K + 6)
    w = nb * BW - rnd.randint(0, BW - 1)       # ragged last block
    v = [rnd.randint(0, rnd.choice((1, 2, 6))) for _ in range(w)]
    M = [max(v[b * BW:(b + 1) * BW]) for b in range(nb)]
    order = sorted(range(nb), key=lambda b: (-M[b], rnd.random()))[:K + 1]     # any top-(K+1) choice
    cand = sorted((v[c] for b in order for c in range(b * BW, min(w, (b + 1) * BW))), reverse=True)[:K + 1]
    n += 1
    if cand != sorted(v, reverse=True)[:K + 1]:
        bad += 1
out["blockmax_Kplus1_random"] = dict(trials=n, failures=bad)
# (3b) the same with only K blocks (control: must fail sometimes for the (K+1)-th value)
bad = 0
for _ in range(20000):
    BW = 2; K = rnd.randint(1, 4); nb = K + 3; w = nb * BW
    v = [rnd.randint(0, 3) for _ in range(w)]
    M = [max(v[b * BW:(b + 1) * BW]) for b in range(nb)]
    order = sorted(range(nb), key=lambda b: (-M[b], rnd.random()))[:K]
    cand = sorted((v[c] for b in order for c in range(b * BW, (b + 1) * BW)), reverse=True)[:K + 1]
    bad += cand != sorted(v, reverse=True)[:K + 1]
out["control_K_blocks_only_failures_of_20000"] = bad
# (4) Dir symmetry on values: phi(D) = qn - D strictly decreasing on exact integers, sentinel -> sentinel
D = np.array([0, 1, 5, 5, 2 ** 23, 16646400], dtype=np.float32)
ph = qn - D
out["phi_strict"] = bool(all((ph[i] > ph[j]) == (D[i] < D[j]) and (ph[i] == ph[j]) == (D[i] == D[j]) for i in range(len(D)) for j in range(len(D))))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "r1_il2_checks.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
