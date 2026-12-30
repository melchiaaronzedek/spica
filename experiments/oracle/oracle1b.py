"""oracle1b/oracle1b.py (17 Dec 2026): independent exact canonical oracle for 1B-scale exact k-NN (Deep1B IP, BIGANN L2).
Shares no code with the engine trees (twinflat, engine*, v9rc); modelled on v9rc/oracle_v9.py, written anew.
Argument and proof: NOTES.md next to this file.

Contract: D = RN32(exact score) (+0 for zero); IP rows by D desc then id asc; L2 rows by D asc then id asc; the K-th
position is cut in the same total order (among equal D the smallest ids).

Two stages:
  scan     (GPU, one process per base shard)  a sound filter. For every chunk of base rows: fp64 GEMM (IP) or exact
           integer distances in fp64 (L2); a running per-row threshold t from K distinct columns of this shard; every
           column that can reach t is a candidate. Candidates (row, col, GPU value) and the raw base rows of the
           candidate columns are written to part files (resumable).
  finalize (CPU only) exact value of every candidate: IP by an fp64 interval in numpy (independent of the GPU), and
           exact integer arithmetic + two-method RN32 (exact.py) wherever the interval holds an fp32 rounding boundary;
           L2 by int64. Then a lexsort (row, key, id) and the first K per row. K=10 is the prefix of K=100.

  python oracle1b.py scan --metric ip --base B.fbin --n N --r0 A --r1 Z --query Q.fbin --qoff 0 --nq 10000 --K 100 --out DIR
  python oracle1b.py finalize --metric ip --base B.fbin --n N --query Q.fbin --qoff 0 --nq 10000 --K 100 \
         --shards DIR1 DIR2 ... --name deep1B --outdir OUT --ks 10 100 [--refdir R] [--f32check F.f32bin]
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exact  # noqa: E402

U = 2.0 ** -53


def gamma2(d):
    """2 * gamma_d(2^-53), rounded up generously: twice Higham's bound for a d-term fp64 dot product."""
    return 2.0 * (d * U / (1 - d * U)) * (1 + 2.0 ** -40)


# ── raw files (header: int32 n, int32 d) ──────────────────────────────────────────────────────────────────────────
def fdtype(path):
    if path.endswith(".u8bin"):
        return np.uint8
    if path.endswith(".fbin") or path.endswith(".f32bin"):
        return np.float32
    raise ValueError(path)


def header(path):
    n, d = (int(v) for v in np.fromfile(path, dtype=np.int32, count=2))
    it = np.dtype(fdtype(path)).itemsize
    assert os.path.getsize(path) == 8 + n * d * it, (path, n, d, os.path.getsize(path))
    return n, d


def read_rows(path, a, b):
    n, d = header(path)
    assert 0 <= a <= b <= n
    dt = fdtype(path)
    it = np.dtype(dt).itemsize
    X = np.fromfile(path, dtype=dt, count=(b - a) * d, offset=8 + a * d * it).reshape(b - a, d)
    return X


def read_queries(path, qoff, nq):
    n, d = header(path)
    assert qoff + nq <= n
    return np.ascontiguousarray(read_rows(path, qoff, qoff + nq).astype(np.float32))


def x_rowsample_sha256(path, n):
    """same rule as role_c6.load_data: rows 0, n//64, 2n//64, ... as fp32 bytes."""
    h = hashlib.sha256()
    for a in range(0, n, max(1, n // 64)):
        h.update(read_rows(path, a, a + 1)[0].astype(np.float32).tobytes())
    return h.hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def code_hashes():
    return {os.path.basename(p): hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
            for p in sorted(glob.glob(os.path.join(HERE, "*.py")))}


# ── stage 1: GPU scan of one shard ────────────────────────────────────────────────────────────────────────────────
def scan(a):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = a.dev
    os.makedirs(a.out, exist_ok=True)
    n_file, d = header(a.base)
    assert a.n <= n_file and 0 <= a.r0 < a.r1 <= a.n
    Q = read_queries(a.query, a.qoff, a.nq)
    B, K = len(Q), a.K
    assert Q.shape[1] == d and np.isfinite(Q).all()
    ip = a.metric == "ip"
    q64 = torch.from_numpy(Q).to(dev).double()
    if ip:
        qn = torch.from_numpy(np.linalg.norm(Q.astype(np.float64), axis=1) * (1 + 2.0 ** -20)).to(dev)
        gam = gamma2(d)
        tv = torch.full((B, K), -np.inf, dtype=torch.float32, device=dev)
    else:
        assert (Q == np.round(Q)).all(), "L2 path: integer-valued queries required"
        qq = (q64 * q64).sum(1)
        tv = torch.full((B, K), np.inf, dtype=torch.float64, device=dev)
    P = a.part
    parts = list(range(a.r0, a.r1, P))
    # resume: parts already written (each holds tv after it)
    done = [p for p in parts if os.path.exists(os.path.join(a.out, f"part_{p:010d}.npz"))]
    start = 0
    while start < len(parts) and parts[start] in done:
        start += 1
    if start:
        z = np.load(os.path.join(a.out, f"part_{parts[start - 1]:010d}.npz"))
        tv = torch.from_numpy(z["tv"]).to(dev)
        print(f"resume after {start} parts", flush=True)
    pool = ThreadPoolExecutor(2)
    C = a.chunk
    t_all = time.perf_counter()
    stat = {"chunks": 0, "cand": 0, "read_wait_s": 0.0, "xmax": 0.0, "dist_max": 0.0}
    for pi in range(start, len(parts)):
        p0 = parts[pi]; p1 = min(p0 + P, a.r1)
        chunks = list(range(p0, p1, C))
        futs = {}

        def get(i):
            if i < len(chunks) and i not in futs:
                futs[i] = pool.submit(read_rows, a.base, chunks[i], min(chunks[i] + C, p1))
        get(0); get(1)
        R, Cc, V, XC, XR = [], [], [], [], []
        Emax = 0.0
        for ci, c0 in enumerate(chunks):
            tw = time.perf_counter()
            xnp = futs.pop(ci).result()
            stat["read_wait_s"] += time.perf_counter() - tw
            get(ci + 2)
            x = torch.from_numpy(np.ascontiguousarray(xnp)).to(dev)
            x64 = x.double()
            c = x64.shape[0]
            kk = min(K, c)
            if ip:
                if not bool(torch.isfinite(x64).all()):
                    raise ValueError(f"non-finite base value in rows [{c0}, {c0 + c})")
                xmax = float(x64.norm(dim=1).max()) * (1 + 2.0 ** -20)
                stat["xmax"] = max(stat["xmax"], xmax)
                S = q64 @ x64.T                                          # (B, c) fp64
                E = gam * qn * xmax                                      # >= |s_ij - r_ij| for every column of the chunk
                Emax = max(Emax, float(E.max()))
                v = torch.topk(S, kk, dim=1, sorted=False).values
                lo32 = torch.nextafter(v - E[:, None], torch.full_like(v, -np.inf)).float()   # <= RN32(r)
                tv = torch.topk(torch.cat([tv, lo32], 1), K, dim=1).values
                t = tv[:, K - 1].double()
                thr = t - (t.abs() * 2.0 ** -22 + 2.0 ** -140) - 2.0 * E
                r, cc = torch.nonzero(S >= thr[:, None], as_tuple=True)
                val = S[r, cc]
            else:
                if not bool((x64 == torch.round(x64)).all()):
                    raise ValueError("L2 path: integer-valued base required")
                xx = (x64 * x64).sum(1)
                S = q64 @ x64.T                                          # exact integers (< 2^53)
                S.mul_(-2.0).add_(qq[:, None]).add_(xx[None, :])         # exact squared distances
                dm = float(S.max()); stat["dist_max"] = max(stat["dist_max"], dm)
                if dm >= 2 ** 24 or float(S.min()) < 0:
                    raise ValueError("L2 distance out of [0, 2^24): RN32 is not the identity here")
                v = torch.topk(S, kk, dim=1, largest=False, sorted=False).values
                tv = torch.topk(torch.cat([tv, v], 1), K, dim=1, largest=False).values
                T = tv[:, K - 1]
                r, cc = torch.nonzero(S <= T[:, None], as_tuple=True)
                val = S[r, cc].long()
            del S
            r = r.cpu().numpy().astype(np.int32); cc = cc.cpu().numpy(); val = val.cpu().numpy()
            uc = np.unique(cc)
            R.append(r); Cc.append(cc.astype(np.int64) + c0); V.append(val)
            XC.append(uc.astype(np.int64) + c0); XR.append(np.ascontiguousarray(xnp[uc]))
            stat["chunks"] += 1; stat["cand"] += len(r)
        out = os.path.join(a.out, f"part_{p0:010d}.npz")
        np.savez(out + ".tmp.npz", rows=np.concatenate(R), cols=np.concatenate(Cc), vals=np.concatenate(V),
                 xcols=np.concatenate(XC), xrows=np.concatenate(XR), tv=tv.cpu().numpy(),
                 span=np.array([p0, p1], np.int64), Emax=np.array(Emax))
        os.replace(out + ".tmp.npz", out)
        el = time.perf_counter() - t_all
        print(f"part [{p0}, {p1}) done: cand so far {stat['cand']}, elapsed {el:.0f} s, read wait {stat['read_wait_s']:.0f} s",
              flush=True)
    meta = {"metric": a.metric, "base": a.base, "n": a.n, "r0": a.r0, "r1": a.r1, "query": a.query, "qoff": a.qoff,
            "nq": a.nq, "K": K, "chunk": C, "part": P, "stat": stat, "scan_s": time.perf_counter() - t_all,
            "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"), "code": code_hashes(), "complete": True}
    json.dump(meta, open(os.path.join(a.out, "scan.json"), "w"), indent=1)
    print(json.dumps(meta), flush=True)


# ── stage 2: CPU exact values and selection ───────────────────────────────────────────────────────────────────────
def load_shards(dirs, K, ip):
    rows, cols, vals, xcols, xrows, tvs, Emax, spans, metas = [], [], [], [], [], [], 0.0, [], []
    for dname in dirs:
        m = json.load(open(os.path.join(dname, "scan.json")))
        assert m.get("complete") and m["K"] == K
        metas.append(m)
        last = None
        for p in sorted(glob.glob(os.path.join(dname, "part_*.npz"))):
            if p.endswith(".tmp.npz"):
                continue
            z = np.load(p)
            rows.append(z["rows"]); cols.append(z["cols"]); vals.append(z["vals"])
            xcols.append(z["xcols"]); xrows.append(z["xrows"]); spans.append(tuple(z["span"]))
            Emax = max(Emax, float(z["Emax"])); last = z["tv"]
        tvs.append(last)                                  # final running threshold values of this shard
    sp = sorted(spans)
    for (a0, a1), (b0, b1) in zip(sp, sp[1:]):
        assert a1 == b0, f"gap or overlap in scanned spans: {a1} vs {b0}"
    return (np.concatenate(rows), np.concatenate(cols), np.concatenate(vals), np.concatenate(xcols),
            np.concatenate(xrows), tvs, Emax, (sp[0][0], sp[-1][1]), metas)


def finalize(a):
    t0 = time.perf_counter()
    ip = a.metric == "ip"
    K = a.K
    n_file, d = header(a.base)
    Q = read_queries(a.query, a.qoff, a.nq)
    B = len(Q)
    rows, cols, vals, xcols, xrows, tvs, Emax, span, metas = load_shards(a.shards, K, ip)
    assert span == (0, a.n), f"scanned span {span} != [0, {a.n})"
    rec = {"name": a.name, "metric": a.metric, "base": a.base, "base_header": [n_file, d], "n": a.n, "query": a.query,
           "qoff": a.qoff, "nq": a.nq, "K": K, "ks": a.ks, "Q_sha256": hashlib.sha256(Q.tobytes()).hexdigest(),
           "X_rowsample_sha256": x_rowsample_sha256(a.base, a.n), "scan": metas, "code": code_hashes(),
           "candidates_collected": int(len(rows)),
           "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "python": sys.version.split()[0], "numpy": np.__version__}
    o = np.argsort(xcols, kind="stable"); xcols, xrows = xcols[o], xrows[o]
    assert (np.diff(xcols) > 0).all(), "duplicate stored base rows"
    xi = np.searchsorted(xcols, cols)
    assert (xcols[xi] == cols).all()
    # global threshold: K-th best of the union of the shards' threshold values (disjoint columns) -- prune
    if ip:
        tg = -np.sort(-np.concatenate(tvs, 1), 1)[:, K - 1].astype(np.float64)
        qn = np.linalg.norm(Q.astype(np.float64), axis=1) * (1 + 2.0 ** -20)
        xmax = max(m["stat"]["xmax"] for m in metas)
        Eg = gamma2(d) * qn * xmax
        thr = tg - (np.abs(tg) * 2.0 ** -22 + 2.0 ** -140) - 2.0 * Eg
        keep = vals >= thr[rows]
    else:
        Tg = np.sort(np.concatenate(tvs, 1), 1)[:, K - 1]
        keep = vals <= Tg[rows]
    rows, cols, vals, xi = rows[keep], cols[keep], vals[keep], xi[keep]
    rec["candidates_after_global_prune"] = int(len(rows))
    cnt = np.bincount(rows, minlength=B)
    assert cnt.min() >= K, f"a row has fewer than K candidates ({cnt.min()})"
    rec["candidates_per_row"] = {"min": int(cnt.min()), "median": float(np.median(cnt)), "max": int(cnt.max())}
    # exact values
    Cval = np.empty(len(rows), np.float32)
    BL = 1 << 20
    if ip:
        Qd = Q.astype(np.float64)
        g = gamma2(d)
        lo32 = np.empty(len(rows), np.float32); hi32 = np.empty(len(rows), np.float32)
        bad_consist = 0
        for b in range(0, len(rows), BL):
            sl = slice(b, b + BL)
            p = Qd[rows[sl]] * xrows[xi[sl]].astype(np.float64)        # exact products
            s = p.sum(1)
            e = g * np.abs(p).sum(1)
            lo = np.nextafter(s - e, -np.inf); hi = np.nextafter(s + e, np.inf)
            lo32[sl] = lo.astype(np.float32); hi32[sl] = hi.astype(np.float32)
            bad_consist += int((np.abs(s - vals[sl]) > e + Eg[rows[sl]]).sum())   # CPU vs GPU fp64 sums
        rec["cpu_gpu_inconsistent_pairs"] = bad_consist
        assert bad_consist == 0, "CPU and GPU fp64 dot products disagree beyond their error bounds"
        amb = np.nonzero(lo32 != hi32)[0]
        # an ambiguous pair whose upper end is below the row's K-th largest lower end cannot reach the K-th value
        o = np.lexsort((-lo32.astype(np.float64), rows))
        st = np.searchsorted(rows[o], np.arange(B))
        tK = lo32[o][st + K - 1]
        need = amb[hi32[amb] >= tK[rows[amb]]]
        rec["ambiguous_pairs"] = int(len(amb)); rec["exact_pairs"] = int(len(need))
        Cval[:] = lo32 + np.float32(0.0)
        drop = np.zeros(len(rows), bool); drop[amb] = True; drop[need] = False
        qm, qe = exact.decode_rows(Q)
        for i in need:
            xm, xe = exact.decode_rows(xrows[xi[i]][None, :].astype(np.float32))
            S = exact.exact_ip_scaled(qm[rows[i]], qe[rows[i]], xm[0], xe[0])
            v = exact.rn32_exact(S, exact.SHIFT_IP)
            assert lo32[i] <= v <= hi32[i]
            Cval[i] = v
        rows, cols, Cval, xi = rows[~drop], cols[~drop], Cval[~drop], xi[~drop]
        key = -Cval.astype(np.float64)
    else:
        Qi = Q.astype(np.int64)
        dist = np.empty(len(rows), np.int64)
        for b in range(0, len(rows), BL):
            sl = slice(b, b + BL)
            df = Qi[rows[sl]] - xrows[xi[sl]].astype(np.int64)
            dist[sl] = (df * df).sum(1)
        rec["cpu_gpu_inconsistent_pairs"] = int((dist != vals).sum())
        assert rec["cpu_gpu_inconsistent_pairs"] == 0
        assert dist.max() < 2 ** 24
        Cval = dist.astype(np.float32)                                  # identity below 2^24
        assert (Cval.astype(np.int64) == dist).all()
        key = Cval.astype(np.float64)
    o = np.lexsort((cols, key, rows))
    rows, cols, Cval = rows[o], cols[o], Cval[o]
    st = np.searchsorted(rows, np.arange(B))
    en = np.searchsorted(rows, np.arange(B), side="right")
    assert ((en - st) >= K).all()
    idx = st[:, None] + np.arange(K)[None, :]
    D = Cval[idx] + np.float32(0.0)
    I = cols[idx].astype(np.int64)
    # tie statistics (exact: every column with c equal to the K-th value is a candidate)
    cK = D[:, K - 1]
    eqK = np.zeros(B, np.int64)
    np.add.at(eqK, rows, (Cval == cK[rows]).astype(np.int64))
    inK = (D == cK[:, None]).sum(1)
    ties = {}
    for k in a.ks:
        ck = D[:, k - 1]
        n_eq = np.zeros(B, np.int64)
        np.add.at(n_eq, rows, (Cval == ck[rows]).astype(np.int64))
        n_in = (D[:, :k] == ck[:, None]).sum(1)
        ties[str(k)] = {"rows_tie_past_k": int((n_eq > n_in).sum()),
                        "rows_with_equal_D_inside_k": int(((D[:, 1:k] == D[:, :k - 1]).any(1)).sum()),
                        "max_columns_equal_to_kth": int(n_eq.max())}
    rec["ties"] = ties
    # fp32-equal but real-unequal (IP): exact S for members of equal-D groups inside the top K (+ boundary group)
    if ip:
        qm, qe = exact.decode_rows(Q)
        grp_rows, real_uneq, pairs_done = 0, 0, 0
        for i in range(B):
            Di = D[i]
            vals_eq = np.unique(Di[np.nonzero(np.r_[Di[1:] == Di[:-1], False] | np.r_[False, Di[1:] == Di[:-1]])[0]])
            if eqK[i] > inK[i]:
                vals_eq = np.union1d(vals_eq, [cK[i]])
            if not len(vals_eq):
                continue
            grp_rows += 1
            for v in vals_eq:
                ids = cols[st[i]:en[i]][Cval[st[i]:en[i]] == v]
                xs = xrows[np.searchsorted(xcols, ids)]
                Ss = set()
                for xv in xs:
                    xm, xe = exact.decode_rows(xv[None, :].astype(np.float32))
                    Ss.add(exact.exact_ip_scaled(qm[i], qe[i], xm[0], xe[0])); pairs_done += 1
                real_uneq += int(len(Ss) > 1)
        rec["tie_groups"] = {"rows_with_equal_D_groups": grp_rows, "groups_real_unequal": real_uneq,
                             "pairs_evaluated_exactly": pairs_done}
    # outputs
    os.makedirs(a.outdir, exist_ok=True)
    rec["outputs"] = {}
    for k in a.ks:
        assert k <= K
        Dk, Ik = np.ascontiguousarray(D[:, :k]), np.ascontiguousarray(I[:, :k])
        p = os.path.join(a.outdir, f"{a.name}_canon_k{k}.npz")
        np.savez(p, D=Dk, I=Ik)
        rec["outputs"][str(k)] = {"file": p, "file_sha256": sha_file(p),
                                  "D_sha256": hashlib.sha256(Dk.tobytes()).hexdigest(),
                                  "I_sha256": hashlib.sha256(Ik.tobytes()).hexdigest(), "shape": list(Dk.shape)}
        if a.refdir:
            os.makedirs(a.refdir, exist_ok=True)
            np.savez(os.path.join(a.refdir, f"canon_k{k}.npz"), D=Dk, I=Ik)
    # self-checks of the output order
    mono = (D[:, 1:] <= D[:, :-1]) if ip else (D[:, 1:] >= D[:, :-1])
    order_ok = mono & ((D[:, 1:] != D[:, :-1]) | (I[:, 1:] > I[:, :-1]))
    rec["order_ok_rows"] = int(order_ok.all(1).sum())
    assert rec["order_ok_rows"] == B
    if a.f32check:
        nn = header(a.f32check)[0]
        ok = all((read_rows(a.f32check, r, r + 1)[0] == read_rows(a.base, r, r + 1)[0].astype(np.float32)).all()
                 for r in range(0, nn, max(1, nn // 4096)))
        rec["f32check"] = {"file": a.f32check, "rows_checked": len(range(0, nn, max(1, nn // 4096))), "equal": bool(ok)}
    rec["finalize_s"] = time.perf_counter() - t0
    jp = os.path.join(a.outdir, f"{a.name}_canon.json")
    json.dump(rec, open(jp, "w"), indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k != "scan"}, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["scan", "finalize"])
    ap.add_argument("--metric", choices=["ip", "l2"], required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--r0", type=int, default=0)
    ap.add_argument("--r1", type=int, default=0)
    ap.add_argument("--query", required=True)
    ap.add_argument("--qoff", type=int, default=0)
    ap.add_argument("--nq", type=int, required=True)
    ap.add_argument("--K", type=int, default=100)
    ap.add_argument("--chunk", type=int, default=1 << 17)
    ap.add_argument("--part", type=int, default=1 << 24)
    ap.add_argument("--out", default="")
    ap.add_argument("--shards", nargs="*", default=[])
    ap.add_argument("--name", default="")
    ap.add_argument("--outdir", default="")
    ap.add_argument("--ks", type=int, nargs="+", default=[10, 100])
    ap.add_argument("--refdir", default="")
    ap.add_argument("--f32check", default="")
    ap.add_argument("--dev", default="cuda")
    a = ap.parse_args()
    if a.stage == "scan":
        if a.r1 == 0:
            a.r1 = a.n
        scan(a)
    else:
        finalize(a)


if __name__ == "__main__":
    main()
