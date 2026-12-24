"""Canonical exact k-NN, plain PyTorch (CUDA, ROCm/HIP or CPU). No Triton, tensor cores, TMA or vendor libraries
beyond torch's fp64 GEMM. Self-contained copy of 's portable path (Lemma P of CHANGES_r10.md).

Contract: inner product  D[i,r] = RN32(q_i . x_j) (exact real value rounded once; zero -> +0), order (D desc, id asc)
          squared L2 on integer data (every coordinate an integer in [0, 255], d <= 128): D = exact sum (q - x)^2
          (< 2^24, exact in fp32), order (D asc, id asc)
  python canon_portable.py --x X.npy --q Q.npy --metric ip --ks 10,100 --out result.json [--save prefix]
Prints and writes the SHA-256 of D.tobytes() + I.tobytes() (D float32 C-order, I int64) per K."""
import argparse
import hashlib
import json
import platform
import time
from fractions import Fraction

import numpy as np
import torch

U53 = 2.0 ** -53
U24 = 2.0 ** -24
UP64 = 1.0 + 2.0 ** -50
SAFE = 1.0 + 2.0 ** -20
SHIFT = 298
FMAX_KEY = float(np.finfo(np.float32).max) * (1.0 - 2.0 ** -20)   # score bound >= this: the key may overflow


def gamma(n, u):
    return n * u / (1.0 - n * u)


def exact_ip(q, x):
    tot = 0
    for a, b in zip(q.tolist(), x.tolist()):
        if a == 0.0 or b == 0.0:
            continue
        na, da = a.as_integer_ratio()
        nb, db = b.as_integer_ratio()
        tot += (na * nb) * ((1 << SHIFT) // (da * db))
    return Fraction(tot, 1 << SHIFT)


def rn32(F):
    if F == 0:
        return np.float32(0.0)
    if abs(F) >= Fraction(2 ** 128 - 2 ** 103):         # RN32 overflows (midpoint or beyond)
        return np.float32(np.inf) if F > 0 else np.float32(-np.inf)
    c0 = np.float32(float(F))
    best, bd = None, None
    for c in (np.nextafter(c0, np.float32(-np.inf)), c0, np.nextafter(c0, np.float32(np.inf))):
        if not np.isfinite(c):
            continue
        dd = abs(Fraction(float(c)) - F)
        if best is None or dd < bd or (dd == bd and (int(np.float32(c).view(np.uint32)) & 1) == 0):
            best, bd = c, dd
    return np.float32(best) + np.float32(0.0)


def topk_ip(Q, X, k, chunk, st):
    d = Q.shape[1]
    Q64 = Q.double()
    qn = Q64.norm(dim=1) * UP64
    xn = X.double().norm(dim=1) * UP64
    xmax = float(xn.max())
    g = gamma(d, U53) * SAFE
    tops = []
    for c0 in range(0, len(X), chunk):
        S = Q64 @ X[c0:c0 + chunk].double().T
        S -= g * qn[:, None] * xn[c0:c0 + chunk][None, :]
        tops.append(torch.topk(S, min(k, S.shape[1]), dim=1).values)
    Lk = torch.topk(torch.cat(tops, 1), k, dim=1).values[:, -1]
    cut = Lk - (2 * U24 * qn * xmax + 2.0 ** -1000) * SAFE
    rs, cs = [], []
    for c0 in range(0, len(X), chunk):
        S = Q64 @ X[c0:c0 + chunk].double().T
        S += g * qn[:, None] * xn[c0:c0 + chunk][None, :]
        nz = torch.nonzero(S >= cut[:, None])
        rs.append(nz[:, 0]); cs.append(nz[:, 1] + c0)
    r = torch.cat(rs); c = torch.cat(cs)
    st["candidates"] = int(len(r))
    # exact fp64 products of fp32 values, fp64 sum in any order, certificate (Lemma P)
    s64 = (Q[r].double() * X[c].double()).sum(1)
    e64 = (gamma(d, U53) * (1 + 2.0 ** -50)) * qn[r] * xn[c]
    lo = torch.nextafter(s64 - e64, torch.full_like(s64, float("-inf")))
    hi = torch.nextafter(s64 + e64, torch.full_like(s64, float("inf")))
    D = lo.float() + 0.0
    bad = torch.nonzero((lo.float() != hi.float()) | ~torch.isfinite(lo.float())).flatten().cpu().numpy()   # inf never certified
    st["escalated"] = int(len(bad))
    if len(bad):
        Qh, rr, cc = Q.cpu().numpy(), r.cpu().numpy(), c.cpu().numpy()
        Xh = X[c[torch.from_numpy(bad).to(c.device)]].cpu().numpy()
        vals = np.array([rn32(exact_ip(Qh[rr[b]], Xh[t])) for t, b in enumerate(bad)], np.float32)
        D[torch.from_numpy(bad).to(D.device)] = torch.from_numpy(vals).to(D.device)
        st["overflow_keys"] = int(np.isinf(vals).sum())
    return assemble(r, c, D, len(Q), k, desc=True)


def topk_l2int(Q, X, k, chunk, st):
    # every quantity is an integer < 2^53: fp64 GEMM is exact in any order
    Q64 = Q.double(); qq = (Q64 * Q64).sum(1)
    Ds, Is = [], []
    for c0 in range(0, len(X), chunk):
        X64 = X[c0:c0 + chunk].double()
        S = qq[:, None] + (X64 * X64).sum(1)[None, :] - 2 * (Q64 @ X64.T)
        ids = torch.arange(c0, c0 + len(X64), device=Q.device).expand(len(Q), -1)
        Ds.append(S); Is.append(ids)
        if len(Ds) > 1:  # keep the running best k by (D asc, id asc)
            Dc = torch.cat(Ds, 1); Ic = torch.cat(Is, 1)
            o = torch.argsort(Ic, dim=1, stable=True)
            Dc, Ic = torch.gather(Dc, 1, o), torch.gather(Ic, 1, o)
            o = torch.sort(Dc, dim=1, stable=True).indices[:, :k]
            Ds, Is = [torch.gather(Dc, 1, o)], [torch.gather(Ic, 1, o)]
    Dc, Ic = Ds[0], Is[0]
    o = torch.argsort(Ic, dim=1, stable=True)
    Dc, Ic = torch.gather(Dc, 1, o), torch.gather(Ic, 1, o)
    o = torch.sort(Dc, dim=1, stable=True).indices[:, :k]
    st["candidates"] = int(Dc.numel())
    return torch.gather(Dc, 1, o).float().cpu().numpy(), torch.gather(Ic, 1, o).cpu().numpy().astype(np.int64)


def assemble(r, c, D, B, k, desc):
    o = torch.argsort(c, stable=True)
    o = o[torch.sort(D[o], descending=desc, stable=True).indices]
    o = o[torch.argsort(r[o], stable=True)]
    r, c, D = r[o], c[o], D[o]
    cnt = torch.bincount(r, minlength=B)
    first = torch.cumsum(cnt, 0) - cnt
    rank = torch.arange(len(r), device=r.device) - first[r]
    kk = rank < k
    Do = torch.full((B, k), float("nan"), dtype=torch.float32, device=r.device)
    Io = torch.full((B, k), -1, dtype=torch.int64, device=r.device)
    Do[r[kk], rank[kk]] = D[kk]
    Io[r[kk], rank[kk]] = c[kk]
    return Do.cpu().numpy(), Io.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", required=True)
    ap.add_argument("--q", required=True)
    ap.add_argument("--metric", default="ip", choices=["ip", "l2int"])
    ap.add_argument("--ks", default="10,100")
    ap.add_argument("--chunk", type=int, default=1 << 19)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    ap.add_argument("--save", default=None)
    a = ap.parse_args()
    dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else (a.device if a.device != "auto" else "cpu"))
    X = np.load(a.x, mmap_mode="r"); Q = np.load(a.q)
    X = np.ascontiguousarray(X, np.float32); Q = np.ascontiguousarray(Q, np.float32)
    rec = {"x": a.x, "q": a.q, "x_shape": list(X.shape), "q_shape": list(Q.shape), "metric": a.metric,
           "x_sha256": hashlib.sha256(X.tobytes()).hexdigest(), "q_sha256": hashlib.sha256(Q.tobytes()).hexdigest(),
           "device": str(dev), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else platform.processor(),
           "torch": torch.__version__, "hip": getattr(torch.version, "hip", None), "cuda": torch.version.cuda,
           "host": platform.node(), "cells": {}}
    if a.metric == "l2int":
        assert (X == np.round(X)).all() and X.min() >= 0 and X.max() <= 255 and X.shape[1] <= 128
        assert (Q == np.round(Q)).all() and Q.min() >= 0 and Q.max() <= 255
    Xg = torch.from_numpy(X).to(dev); Qg = torch.from_numpy(Q).to(dev)
    # run-time check: rows whose keys can overflow fp32 are not covered (norm bound, fp64, rounded up)
    rq = np.sqrt(np.square(Q.astype(np.float64)).sum(1)) * (1 + 2.0 ** -40)
    rx = max(float(np.sqrt(np.square(np.asarray(X[a:a + (1 << 20)], np.float64)).sum(1)).max())
             for a in range(0, len(X), 1 << 20)) * (1 + 2.0 ** -40)
    bound = rq * rx if a.metric == "ip" else np.square(rq + rx)
    nc = np.nonzero(bound * (1 + 2.0 ** -40) >= FMAX_KEY)[0]
    rec["not_covered_rows"] = nc.tolist()
    if len(nc):
        print(f"{len(nc)} rows not covered (keys may overflow fp32): refused", flush=True)
        if a.out:
            json.dump(rec, open(a.out, "w"), indent=1)
        raise SystemExit(2)
    for k in [int(x) for x in a.ks.split(",")]:
        st = {}
        t0 = time.perf_counter()
        D, I = (topk_ip if a.metric == "ip" else topk_l2int)(Qg, Xg, k, a.chunk, st)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        h = hashlib.sha256(np.ascontiguousarray(D, np.float32).tobytes() + np.ascontiguousarray(I, np.int64).tobytes()).hexdigest()
        rec["cells"][str(k)] = {"sha256": h, "s": time.perf_counter() - t0, **st}
        print(f"k={k} sha256={h} ({time.perf_counter() - t0:.1f} s, {st})", flush=True)
        if a.save:
            np.save(f"{a.save}_k{k}_D.npy", D); np.save(f"{a.save}_k{k}_I.npy", I)
    if a.out:
        json.dump(rec, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
