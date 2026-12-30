"""One-GPU study programs for inner products on user-supplied vectors."""
import argparse
import hashlib
import importlib
import json
import os
import time

import numpy as np

import torch
import spica
from vectors import read_rows


def sha(*arrs):
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def med(ts):
    return float(np.median(ts)) if ts else None


def timed(fn, warm=3, reps=7):
    out = None
    for _ in range(warm):
        out = fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3)
    return out, ts


def oracle_check(ext, X, Q, D, I, k, rows, ref="fp32"):
    bad = []
    for i in rows:
        d0, i0 = ext.cpu_oracle_rows(X, Q[i], k=k, ref=ref)
        dd = np.asarray(D[i][:len(d0)]); ii = np.asarray(I[i][:len(i0)])
        if not (np.array_equal(dd.view(np.uint32 if ref == "fp32" else np.uint64), d0.view(np.uint32 if ref == "fp32" else np.uint64)) and np.array_equal(ii, i0)):
            bad.append(int(i))
    return {"rows_checked": len(rows), "rows_bad": bad, "ok": not bad}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ladder", "fp64", "range", "knng", "ident"])
    ap.add_argument("--base", required=True)
    ap.add_argument("--queries", required=True)
    ap.set_defaults(metric="ip")
    ap.add_argument("--n", type=int, default=10_000_000)
    ap.add_argument("--nq", type=int, default=512)
    ap.add_argument("--qoff", type=int, default=5632)
    ap.add_argument("--ks", default="10")
    ap.add_argument("--precs", default="fp8,int8,bf16,fp16,tf32,fp32")
    ap.add_argument("--orows", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=1 << 20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--pjson", default=None, help="ident: canon_portable.py result to compare the engine SHAs with")
    a = ap.parse_args()
    ks = [int(x) for x in a.ks.split(",")]
    if not 0 < min(ks) <= max(ks) <= min(a.n,1024) or a.nq < 1 or a.reps < 1:
        ap.error("Check K, query count and repetitions")
    if a.mode == "range" and a.n < 100:
        ap.error("Range calibration needs at least 100 base vectors")
    X = read_rows(a.base, 0, a.n)
    Q = read_rows(a.queries, a.qoff, a.qoff+a.nq)
    if X.shape[1] != Q.shape[1]:
        ap.error("Dimension mismatch")
    out = a.out
    os.makedirs(out, exist_ok=False)
    tf = spica.load("canonical")
    ext = importlib.import_module(tf.__name__ + ".ext10")
    dev = torch.device("cuda")
    rec = {"mode": a.mode, "n": a.n, "queries": a.nq,
           "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cells": {}}
    rng = np.random.default_rng(0)
    orows = sorted(rng.choice(len(Q), size=min(a.orows, len(Q)), replace=False).tolist())
    t_start = time.time()

    def canon_engine():
        host = tf.IndexFlatIP(X.shape[1]) if a.metric == "ip" else tf.IndexFlatL2(X.shape[1])
        tf.TIE_ORDER = "canonical"
        ix = tf.index_cpu_to_all_gpus(host, ngpu=1); ix.add(X)
        return ix

    if a.mode == "ladder":
        Xg = torch.from_numpy(X).to(dev); Qg = torch.from_numpy(Q).to(dev)
        ix = canon_engine()
        for k in ks:
            (De, Ie), te = timed(lambda: ix.search(Q, k), reps=a.reps)
            rec["cells"][f"engine_k{k}"] = {"ms": med(te), "times": te, "sha": sha(De, Ie)}
            rec["cells"][f"engine_k{k}"]["oracle"] = oracle_check(ext, X, Q, De, Ie, k, orows)
        del ix; torch.cuda.empty_cache()
        for p in a.precs.split(","):
            try:
                scr = ext.Screen(Xg, p)
                pr = ext.probe_screen(scr, Qg)
            except Exception as e:  # noqa: BLE001
                rec["cells"][p] = {"error": repr(e)[:600]}; print(p, "ERROR", repr(e)[:300], flush=True)
                continue
            for k in ks:
                st = {}
                try:
                    (D, I), ts = timed(lambda: ext.certified_topk(scr, Xg, Qg, k, ref="fp32", chunk=a.chunk), reps=a.reps)
                except Exception as e:  # noqa: BLE001
                    rec["cells"][f"{p}_k{k}"] = {"error": repr(e)[:400]}
                    continue
                st = {}
                ext.certified_topk(scr, Xg, Qg, k, ref="fp32", chunk=a.chunk, st=st)
                D, I = D.cpu().numpy(), I.cpu().numpy()
                c = {"ms": med(ts), "times": ts, "stats": st, "probe": pr, "sha": sha(D, I),
                     "eq_engine": sha(D, I) == rec["cells"][f"engine_k{k}"]["sha"],
                     "survivors_per_row": st["survivors"] / len(Q)}
                if not c["eq_engine"]:
                    c["oracle"] = oracle_check(ext, X, Q, D, I, k, orows)
                rec["cells"][f"{p}_k{k}"] = c
                print(p, k, round(c["ms"], 2), "ms surv/row", round(c["survivors_per_row"], 1), "eq", c["eq_engine"], flush=True)
            del scr; torch.cuda.empty_cache()
    elif a.mode == "fp64":
        X64 = X.astype(np.float64); Q64 = Q.astype(np.float64)
        # genuinely fp64 data: unit-normalised in fp64 (every mantissa bit used)
        X64 /= np.sqrt((X64 * X64).sum(1, keepdims=True)).clip(1e-300)
        Q64 /= np.sqrt((Q64 * Q64).sum(1, keepdims=True)).clip(1e-300)
        X64 = np.ascontiguousarray(X64); Q64 = np.ascontiguousarray(Q64)
        rec["data_note"] = "X, Q rows divided by their fp64 norms (fp64 data with full mantissas)"
        Xg = torch.from_numpy(X64).to(dev); Qg = torch.from_numpy(Q64).to(dev)
        assert ext.check_domain64(Xg) and ext.check_domain64(Qg)
        for k in ks:
            # baseline: DGEMM + top-k (fp64 tensor cores; NOT the canonical bytes: summation order of the GEMM)
            def dg():
                tops_v, tops_i = [], []
                for c0 in range(0, len(Xg), a.chunk):
                    S = Qg @ Xg[c0:c0 + a.chunk].T
                    v, i = torch.topk(S, min(k, S.shape[1]), dim=1)
                    tops_v.append(v); tops_i.append(i + c0)
                V = torch.cat(tops_v, 1); I = torch.cat(tops_i, 1)
                v, o = torch.topk(V, k, dim=1)
                return v, torch.gather(I, 1, o)
            (Vb, Ib), tb = timed(dg, reps=a.reps)
            rec["cells"][f"dgemm_topk_k{k}"] = {"ms": med(tb), "times": tb, "sha": sha(Vb.cpu().numpy(), Ib.cpu().numpy())}
            shas = {}
            for p in a.precs.split(","):
                scr = ext.Screen(Xg, p)
                pr = ext.probe_screen(scr, Qg.float()) if p != "fp64" else {"ok": True}
                try:
                    (D, I), ts = timed(lambda: ext.certified_topk(scr, Xg, Qg, k, ref="fp64", chunk=a.chunk), reps=a.reps)
                except Exception as e:  # noqa: BLE001
                    rec["cells"][f"{p}_k{k}"] = {"error": repr(e)[:400]}
                    del scr; torch.cuda.empty_cache(); continue
                st = {}
                ext.certified_topk(scr, Xg, Qg, k, ref="fp64", chunk=a.chunk, st=st)
                D, I = D.cpu().numpy(), I.cpu().numpy()
                c = {"ms": med(ts), "times": ts, "stats": st, "probe": pr, "sha": sha(D, I),
                     "survivors_per_row": st["survivors"] / len(Q), "vs_dgemm_topk": med(tb) / med(ts),
                     "ids_equal_dgemm": bool(np.array_equal(I, Ib.cpu().numpy()))}
                c["oracle"] = oracle_check(ext, X64, Q64, D, I, k, orows, ref="fp64")
                shas[p] = c["sha"]
                rec["cells"][f"{p}_k{k}"] = c
                print("fp64", p, k, round(c["ms"], 2), "ms; dgemm", round(med(tb), 2), "oracle", c["oracle"]["ok"], flush=True)
                del scr; torch.cuda.empty_cache()
            rec["cells"][f"all_screens_same_bytes_k{k}"] = len(set(shas.values())) == 1
    elif a.mode == "range":
        Xg = torch.from_numpy(X).to(dev); Qg = torch.from_numpy(Q).to(dev)
        ix = canon_engine()
        D100, I100 = ix.search(Q, 100)
        thr = float(np.median(D100[:, 99]))
        rec["thr"] = thr
        del ix; torch.cuda.empty_cache()
        for p in a.precs.split(","):
            scr = ext.Screen(Xg, p)
            (lims, Dr, Ir), ts = timed(lambda: ext.range_search(scr, Xg, Qg, thr, chunk=a.chunk), reps=a.reps)
            st = {}
            ext.range_search(scr, Xg, Qg, thr, chunk=a.chunk, st=st)
            bad = []
            for i in orows:
                d0, i0 = ext.cpu_oracle_rows(X, Q[i], thr=thr)
                seg = slice(lims[i], lims[i + 1])
                if not (np.array_equal(Dr[seg].view(np.uint32), d0.view(np.uint32)) and np.array_equal(Ir[seg], i0)):
                    bad.append(i)
            # consistency with the engine's top-100 (prefix property): rows with < 100 results equal the top-100 prefix
            pref = 0
            for i in range(len(Q)):
                n_i = lims[i + 1] - lims[i]
                if n_i <= 100 and np.array_equal(Ir[lims[i]:lims[i + 1]], I100[i][:n_i]):
                    pref += 1
            rec["cells"][p] = {"ms": med(ts), "times": ts, "stats": st, "results": int(lims[-1]),
                               "results_per_row": float(lims[-1] / len(Q)), "sha": sha(lims, Dr, Ir),
                               "oracle": {"rows_checked": len(orows), "rows_bad": bad, "ok": not bad},
                               "rows_prefix_consistent_with_top100": pref}
            print("range", p, round(med(ts), 2), "ms results/row", round(lims[-1] / len(Q), 1), "oracle ok", not bad, flush=True)
            del scr; torch.cuda.empty_cache()
        # baseline: fp32 GEMM threshold (not canonical; float order of the GEMM)
        def base():
            n = 0
            for c0 in range(0, len(Xg), a.chunk):
                S = Qg @ Xg[c0:c0 + a.chunk].T
                n += int((S >= thr).sum())
            return n
        nb, tb = timed(base, reps=a.reps)
        rec["cells"]["fp32_gemm_threshold"] = {"ms": med(tb), "times": tb, "results": nb}
    elif a.mode == "knng":
        ix = canon_engine()
        k = ks[0]
        B = 10000
        def run():
            Ds, Is = [], []
            for b0 in range(0, len(X), B):
                D, I = ix.search(X[b0:b0 + B], k + 1)
                Ds.append(D); Is.append(I)
            return np.concatenate(Ds), np.concatenate(Is)
        (D, I), ts = timed(run, warm=1, reps=3)
        rows = sorted(rng.choice(len(X), size=a.orows, replace=False).tolist())
        bad = []
        for i in rows:
            if a.metric == "ip":
                d0, i0 = ext.cpu_oracle_rows(X, X[i], k=k + 1)
            else:
                dd = ((X.astype(np.int64) - X[i].astype(np.int64)) ** 2).sum(1)
                o = np.lexsort((np.arange(len(X)), dd))[:k + 1]
                d0, i0 = dd[o].astype(np.float32), o
            if not (np.array_equal(D[i].view(np.uint32), d0.view(np.uint32)) and np.array_equal(I[i], i0)):
                bad.append(i)
        rec["cells"]["anchork_canonical"] = {"ms_total": med(ts), "times": ts, "sha": sha(D, I),
                                             "oracle": {"rows_checked": len(rows), "rows_bad": bad, "ok": not bad}}
        print("knng", round(med(ts), 1), "ms; oracle ok", not bad, flush=True)
        del ix; torch.cuda.empty_cache()
        import faiss
        res = faiss.StandardGpuResources()
        fi = (faiss.GpuIndexFlatIP if a.metric == "ip" else faiss.GpuIndexFlatL2)(res, X.shape[1]); fi.add(X)
        def runf():
            Ds, Is = [], []
            for b0 in range(0, len(X), B):
                D, I = fi.search(X[b0:b0 + B], k + 1)
                Ds.append(D); Is.append(I)
            return np.concatenate(Ds), np.concatenate(Is)
        (Df, If), tf_ = timed(runf, warm=1, reps=3)
        rec["cells"]["faiss_gpu"] = {"ms_total": med(tf_), "times": tf_, "sha": sha(Df, If),
                                     "id_rows_equal_canonical": float((If == I).all(1).mean())}
        rec["speedup_vs_faiss"] = med(tf_) / med(ts)
        print("faiss", round(med(tf_), 1), "speedup", round(rec["speedup_vs_faiss"], 2), flush=True)
    elif a.mode == "ident":
        # canonical outputs for cross-GPU identity: engine canonical (if it runs here) and the portable path
        Xg = torch.from_numpy(X).to(dev); Qg = torch.from_numpy(Q).to(dev)
        for k in (ks if a.metric == "ip" else []):
            st = {}
            D, I = ext.portable_topk(Qg, Xg, k, st)
            D, I = D.cpu().numpy(), I.cpu().numpy()
            rec["cells"][f"portable_k{k}"] = {"sha": sha(D, I), "stats": {kk: v for kk, v in st.items() if not kk.startswith("_")}}
            rec["cells"][f"portable_k{k}"]["oracle"] = oracle_check(ext, X, Q, D, I, k, orows)
            print("portable", k, rec["cells"][f"portable_k{k}"]["sha"][:16], flush=True)
        try:
            ix = canon_engine()
            for k in ks:
                D, I = ix.search(Q, k)
                h = sha(np.ascontiguousarray(D, np.float32), np.ascontiguousarray(I, np.int64))
                ref = rec["cells"].get(f"portable_k{k}", {}).get("sha")
                pj = json.load(open(a.pjson)) if a.pjson else None
                pref = pj["cells"][str(k)]["sha256"] if pj else None
                rec["cells"][f"engine_k{k}"] = {"sha": h, "eq_portable_inprocess": (h == ref) if ref else None,
                                                "eq_portable_script": (h == pref) if pref else None,
                                                "portable_script_json": a.pjson}
                print("engine", k, rec["cells"][f"engine_k{k}"]["sha"][:16], flush=True)
        except Exception as e:  # noqa: BLE001
            rec["engine_error"] = repr(e)[:400]
    rec["wall_s"] = time.time() - t_start
    json.dump(rec, open(f"{out}/{a.mode}.json", "w"), indent=1, default=str)
    print("wrote", f"{out}/{a.mode}.json")


if __name__ == "__main__":
    main()
