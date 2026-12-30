"""oracle1b/test_crafted.py: IP data built to sit on fp32 rounding midpoints (exact value 1 + 2^-24 + delta, delta in
{-2^-50, 0, +2^-50}, plus scaled copies and exact duplicates), so the fp64 interval straddles a boundary and the exact
path decides. Compared with a brute-force Fraction reference over every pair (pure Python, no shared code paths except
the file reader).  python test_crafted.py WORKDIR [--dev cpu]
"""
import os
import subprocess
import sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
work = sys.argv[1]
dev = sys.argv[sys.argv.index("--dev") + 1] if "--dev" in sys.argv else "cpu"
os.makedirs(work, exist_ok=True)
rng = np.random.default_rng(7)
d, N, B, K = 96, 3001, 6, 50
X = (rng.standard_normal((N, d)) * 0.01).astype(np.float32)
X[:, :3] = 0
Q = np.zeros((B, d), np.float32)
Q[:, 0] = 1.0; Q[:, 1] = 1.0; Q[:, 2] = 1.0
for i in range(B):
    Q[i, 3:] = 0
# columns with exact values near 1 + 2^-24 (midpoint of 1 and 1 + 2^-23)
special = rng.choice(N, 400, replace=False)
for t, j in enumerate(special):
    X[j, 3:] = 0
    delta = [-2.0 ** -50, 0.0, 2.0 ** -50][t % 3]
    X[j, 0] = 1.0; X[j, 1] = np.float32(2.0 ** -24); X[j, 2] = np.float32(delta)
    if t % 7 == 0:   # a different midpoint: 1 + 3*2^-24 (between 1+2^-23 and 1+2^-22), ties to the even 1+2^-22
        X[j, 1] = np.float32(3 * 2.0 ** -24)
# make queries differ: some queries weight column 2 negatively (flips delta's sign)
Q[1::2, 2] = -1.0
# exact duplicates of special columns
for j in special[:40]:
    X[rng.integers(N)] = X[j]


def wbin(p, A):
    A = np.ascontiguousarray(A, np.float32)
    with open(p, "wb") as f:
        np.array(A.shape, np.int32).tofile(f); A.tofile(f)


xb, qb = os.path.join(work, "base.fbin"), os.path.join(work, "q.fbin")
wbin(xb, X); wbin(qb, Q)
common = ["--metric", "ip", "--base", xb, "--n", str(N), "--query", qb, "--nq", str(B), "--K", str(K)]
sh = os.path.join(work, "shard0")
subprocess.run([sys.executable, os.path.join(HERE, "oracle1b.py"), "scan", *common, "--out", sh, "--dev", dev,
                "--chunk", "1000", "--part", "2000"], check=True, stdout=subprocess.DEVNULL)
subprocess.run([sys.executable, os.path.join(HERE, "oracle1b.py"), "finalize", *common, "--shards", sh, "--name", "crafted",
                "--outdir", work, "--ks", "10", "50"], check=True, stdout=subprocess.DEVNULL)


def rn32_ref(F):   # brute force: nearest fp32 by exhaustive neighbour comparison around float(F), ties to even
    c0 = np.float32(float(F))
    best = None
    for c in (np.nextafter(c0, np.float32(-np.inf)), c0, np.nextafter(c0, np.float32(np.inf))):
        dd = abs(Fraction(float(c)) - F)
        if best is None or dd < best[1] or (dd == best[1] and int(np.float32(c).view(np.uint32)) % 2 == 0):
            best = (np.float32(c), dd)
    return best[0] + np.float32(0)


Qf = [[Fraction(float(v)) for v in q] for q in Q]
Xf = [[Fraction(float(v)) for v in x] for x in X]
ok = True
for k in (10, 50):
    z = np.load(os.path.join(work, f"crafted_canon_k{k}.npz"))
    for i in range(B):
        c = np.array([rn32_ref(sum(a * b for a, b in zip(Qf[i], Xf[j]))) for j in range(N)], np.float32)
        o = np.lexsort((np.arange(N), -c.astype(np.float64)))[:k]
        good = (z["I"][i] == o).all() and (z["D"][i].view(np.uint32) == c[o].view(np.uint32)).all()
        ok &= bool(good)
        print(f"k={k} row {i}: {'OK' if good else 'DIFF'}; top values {sorted(set(c[o].tolist()), reverse=True)[:3]}", flush=True)
import json
m = json.load(open(os.path.join(work, "crafted_canon.json")))
print("ambiguous", m["ambiguous_pairs"], "exact", m["exact_pairs"], "ties", m["ties"], "ALL OK" if ok else "FAIL")
