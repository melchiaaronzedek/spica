"""Run the three canonical append plans of Section 9.6 on supplied inner-product data."""
import argparse
import hashlib
import importlib
import json
import os
import sys
import time

import numpy as np
import spica
import torch
from vectors import read_rows

MIN_SEG = 262_144


class SmallScreen:
    """a segment of < MIN_SEG rows served by the certified fp16 screen; search() returns numpy (D, I) like an engine index"""
    def __init__(self, ext, X):
        self.ext = ext; self.n = len(X)
        self.Xg = torch.from_numpy(np.ascontiguousarray(X, np.float32)).cuda()
        self.scr = ext.Screen(self.Xg, "fp16")

    def search(self, Q, k):
        Qg = torch.from_numpy(np.ascontiguousarray(Q, np.float32)).cuda()
        D, I = self.ext.certified_topk(self.scr, self.Xg, Qg, k, ref="fp32")
        D = D.float(); I = I.long()
        if D.shape[1] < k:
            D = torch.cat([D, torch.full((D.shape[0], k - D.shape[1]), float("-inf"), device=D.device)], 1)
            I = torch.cat([I, torch.full((I.shape[0], k - I.shape[1]), -1, dtype=torch.int64, device=I.device)], 1)
        I = torch.where(torch.isnan(D), torch.full_like(I, -1), I)
        return D.cpu().numpy(), I.cpu().numpy()


def segments_cls(ext, small):
    base = ext.Segments
    if small != "screen":
        return base

    class Segments14(base):
        def _mk(self, X):
            if len(X) < MIN_SEG:
                return SmallScreen(ext, X)
            return super()._mk(X)
    return Segments14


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--queries", required=True)
    ap.set_defaults(metric="ip")
    ap.add_argument("--n", type=int, default=10_000_000)
    ap.add_argument("--nq", type=int, default=512)
    ap.add_argument("--qoff", type=int, default=5632)
    ap.add_argument("--ks", default="10,100")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--rebuilds", type=int, default=3, help="warm rebuilds after the cold one")
    ap.add_argument("--out", required=True)
    ap.add_argument("--small", default="screen", choices=("screen", "engine"))
    a = ap.parse_args()
    ks = [int(x) for x in a.ks.split(",")]
    if a.n <= 100000 or not 0 < min(ks) <= max(ks) <= 1000 or a.nq < 16:
        ap.error("Use N > 100000, at least 16 queries and K from 1 to 1000")
    X = read_rows(a.base, 0, a.n)
    Q = read_rows(a.queries, a.qoff, a.qoff + a.nq)
    out = a.out
    os.makedirs(out, exist_ok=False)
    tf = spica.load("canonical")
    ext = importlib.import_module(tf.__name__ + ".ext10")
    rec = {"mode": "append", "min_seg": MIN_SEG, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    t_start = time.time()
    sync = torch.cuda.synchronize

    def rebuild():
        """host vectors -> first answered search of a new single index (canonical order)"""
        sync(); t0 = time.perf_counter()
        host = tf.IndexFlatIP(X.shape[1]) if a.metric == "ip" else tf.IndexFlatL2(X.shape[1])
        tf.TIE_ORDER = "canonical"
        ix = tf.index_cpu_to_all_gpus(host, ngpu=1); ix.add(X)
        sync(); t1 = time.perf_counter()
        ix.search(Q[:16], 10)
        sync(); t2 = time.perf_counter()
        return ix, {"add_s": t1 - t0, "first_search_s": t2 - t1, "total_s": t2 - t0}

    # (a) full rebuild: cold (first build of the process), then warm repeats
    ix, cold = rebuild()
    rec["rebuild_cold"] = cold
    rec["index_info"] = {"mode": str(getattr(ix, "mode", None)), "fallback": str(getattr(ix, "fallback", None)),
                         "calibration_ok": [bool(c.get("ok")) for c in (getattr(ix, "calibration", None) or [])]}
    print("rebuild cold", {k: round(v, 3) for k, v in cold.items()}, rec["index_info"], flush=True)
    warm = []
    for i in range(a.rebuilds):
        del ix; torch.cuda.empty_cache()
        ix, w = rebuild(); warm.append(w)
        print("rebuild warm", i, {k: round(v, 3) for k, v in w.items()}, flush=True)
    rec["rebuild_warm"] = warm
    rec["rebuild_warm_median_s"] = med([w["total_s"] for w in warm])
    # (c, reference side) search on the rebuilt index
    ref, refsha, rec["rebuilt_search"] = {}, {}, {}
    for k in ks:
        (D, I), ts = timed(lambda ix=ix: ix.search(Q, k), reps=a.reps)
        ref[k] = (D, I); refsha[k] = sha(D, I)
        rec["rebuilt_search"][f"k{k}"] = {"ms": med(ts), "times": ts, "sha": refsha[k]}
        print("rebuilt index search", k, round(med(ts), 2), "ms", flush=True)
    del ix; torch.cuda.empty_cache()
    # (b) appends, (c) search after appends
    res, bad = {}, 0
    n = len(X)
    for plan in ("halves", "tenths", "base_plus_small"):
        if plan == "halves":
            cuts = [0, n // 2, n]
        elif plan == "tenths":
            cuts = [n * i // 10 for i in range(11)]
        else:
            cuts = [0, n - 100_000, n - 50_000, n - 10_000, n - 1_000, n]
        seg = segments_cls(ext, a.small)(tf, X.shape[1], a.metric, seg_rows=max(1, n // 4))
        steps = []
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            nseg0, reb0 = len(seg.segs), seg.stats["tail_rebuilds"]
            sync(); t0 = time.perf_counter()
            seg.add(X[c0:c1])
            sync(); t1 = time.perf_counter()
            seg.search(Q[:16], 10)                    # builds the new or rebuilt tail segment
            sync(); t2 = time.perf_counter()
            tail_rows = int(seg.ntotal - seg.segs[-1][0])
            steps.append({"rows_appended": c1 - c0, "add_s": t1 - t0, "first_search_s": t2 - t1, "total_s": t2 - t0,
                          "new_segment": len(seg.segs) > nseg0, "tail_rebuilt": seg.stats["tail_rebuilds"] > reb0,
                          "rows_in_built_segment": tail_rows, "rows_before": c0,
                          "built_as": type(seg.segs[-1][1]).__name__})
        c = {"steps": steps, "segments": len(seg.segs), "tail_rebuilds": seg.stats["tail_rebuilds"],
             "append_total_s": sum(s["total_s"] for s in steps)}
        for k in ks:
            (D, I), ts = timed(lambda seg=seg: seg.search(Q, k), reps=a.reps)
            eq = sha(D, I) == refsha[k]
            bad += not eq
            c[f"k{k}"] = {"ms": med(ts), "times": ts, "sha": sha(D, I), "eq_rebuild": eq,
                          "vs_rebuilt_search": med(ts) / rec["rebuilt_search"][f"k{k}"]["ms"]}
        res[plan] = c
        print("append", plan, "steps total_s", [round(s["total_s"], 3) for s in steps],
              {k: (c[f"k{k}"]["eq_rebuild"], round(c[f"k{k}"]["ms"], 2)) for k in ks}, flush=True)
        del seg; torch.cuda.empty_cache()
    rec["cells"] = res
    rec["rebuild_sha"] = refsha
    rec["byte_identity_all"] = bad == 0
    rec["wall_s"] = time.time() - t_start
    json.dump(rec, open(f"{out}/append.json", "w"), indent=1)
    print("wrote", f"{out}/append.json", "BYTES_EQUAL_REBUILD" if bad == 0 else f"{bad} MISMATCH", flush=True)
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
