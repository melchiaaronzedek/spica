"""Checks the output of Spica on this GPU:  python -m spica.check

Without --x and --q it draws random data in which one row in ten is an exact duplicate, so that ties occur. Squared L2 then
uses byte-valued vectors. Canonical order is compared with canon_portable.py, a separate program in plain PyTorch. If
FAISS 1.8.0 is installed, compatibility order is compared with FAISS on the same GPU. The program prints one line per
configuration and exits with status 1 if a byte differs, or if a call left the fast path when --require-fast is given.

    python -m spica.check --x base.npy --q query.npy --metric ip --ks 1,10,100"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def sha(D, I):
    return hashlib.sha256(np.ascontiguousarray(D, np.float32).tobytes() + np.ascontiguousarray(I, np.int64).tobytes()).hexdigest()


def synthetic(metric, n, d, nq, seed=1):
    r = np.random.default_rng(seed)
    if metric == "l2":                                            # byte-valued vectors: the distances are integers
        x = r.integers(0, 256, (n, d)).astype(np.float32); q = r.integers(0, 256, (nq, d)).astype(np.float32)
    else:
        x = r.standard_normal((n, d), np.float32); x /= np.linalg.norm(x, axis=1, keepdims=True)
        q = r.standard_normal((nq, d), np.float32); q /= np.linalg.norm(q, axis=1, keepdims=True)
    m = n // 10
    x[n // 2: n // 2 + m] = x[:m]
    return x, q


def portable(x, q, metric, ks):
    with tempfile.TemporaryDirectory() as t:
        np.save(f"{t}/x.npy", x); np.save(f"{t}/q.npy", q)
        p = subprocess.run([sys.executable, os.path.join(HERE, "canon_portable.py"), "--x", f"{t}/x.npy", "--q", f"{t}/q.npy", "--metric",
                            "ip" if metric == "ip" else "l2int", "--ks", ",".join(map(str, ks)), "--chunk", "131072", "--out", f"{t}/r.json"],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if p.returncode:
            raise RuntimeError("the reference program failed:\n" + p.stdout[-2000:])
        c = json.load(open(f"{t}/r.json"))["cells"]
    return {k: c[str(k)]["sha256"] for k in ks}


def run(index, q, ks, warm, reps):
    out = {}
    for k in ks:
        ms, shas = [], set()
        for _ in range(warm + reps):
            t = time.perf_counter(); D, I = index.search(q, k); ms.append(1e3 * (time.perf_counter() - t)); shas.add(sha(D, I))
        st = [s for s in getattr(index, "last_stats", None) or [] if isinstance(s, dict)] if isinstance(getattr(index, "last_stats", None), list) else []
        out[k] = (shas.pop() if len(shas) == 1 else "calls differ", float(np.median(ms[warm:])), sum(s.get("brute_rows", 0) for s in st))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x"); ap.add_argument("--q"); ap.add_argument("--metric", default="ip", choices=("ip", "l2"))
    ap.add_argument("--n", type=int, default=2_000_000); ap.add_argument("--nq", type=int, default=512)
    ap.add_argument("--ks", default="1,10,100"); ap.add_argument("--gpus", default="0", help="for example 0 or 0,1")
    ap.add_argument("--warm", type=int, default=8); ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--expected", help="file with lines '<K> <sha256>' instead of the reference program")
    ap.add_argument("--require-fast", action="store_true"); ap.add_argument("--json")
    a = ap.parse_args(argv); ks = [int(k) for k in a.ks.split(",")]; gpus = [int(g) for g in a.gpus.split(",")]
    if bool(a.x) != bool(a.q):
        ap.error("--x and --q go together")
    if a.x:
        sets = [(a.metric, np.load(a.x).astype(np.float32), np.load(a.q).astype(np.float32))]
    else:
        sets = [("ip", *synthetic("ip", a.n, 96, a.nq)), ("l2", *synthetic("l2", a.n, 128, a.nq))]
    if a.expected:
        e = dict(line.split() for line in open(a.expected) if line.strip()); refs = [{k: e[str(k)] for k in ks}] * len(sets)
    else:
        refs = [portable(x, q, metric, ks) for metric, x, q in sets]     # first, while this process holds no GPU memory
    import spica
    compat = spica.has_compat(); bad = slow = 0; rec = {"compat": compat, "version": spica.__version__, "cells": []}
    for (metric, x, q), canonical in zip(sets, refs):
        jobs = [("canonical", canonical, None)]
        if compat:
            import faiss
            res = faiss.StandardGpuResources(); f = faiss.index_cpu_to_gpu(res, gpus[0], (faiss.IndexFlatIP if metric == "ip" else faiss.IndexFlatL2)(x.shape[1]))
            f.add(x); fr = run(f, q, ks, a.warm, a.reps); del f, res
            jobs = [("canonical", canonical, fr), ("compat", {k: v[0] for k, v in fr.items()}, fr)]
        for order, ref, fr in jobs:
            index = spica.Index(x.shape[1], metric, order, gpus if order == "canonical" else gpus[:1]); index.add(x)
            for k, (h, ms, brute) in run(index, q, ks, a.warm, a.reps).items():
                ok = h == ref[k]; bad += not ok; slow += bool(brute)
                rec["cells"].append({"metric": metric, "order": order, "k": k, "ms": ms, "faiss_ms": fr[k][1] if fr else None, "sha256": h,
                                     "equal": ok, "slow_rows": brute})
                print(f"{'EQUAL ' if ok else 'DIFFER'} {metric} {order:9s} K={k:<5d} {ms:8.2f} ms" + (f"   FAISS {fr[k][1]:8.2f} ms" if fr else "")
                      + (f"   {brute} rows by the slow path" if brute else "") + f"   {h[:16]}", flush=True)
            del index
    print("ALL EQUAL" if not bad else f"{bad} CONFIGURATIONS DIFFER", "" if not slow else f"({slow} configurations used the slow path)")
    if a.json:
        json.dump(rec, open(a.json, "w"), indent=1)
    return 1 if bad or (a.require_fast and slow) else 0


if __name__ == "__main__":
    sys.exit(main())
