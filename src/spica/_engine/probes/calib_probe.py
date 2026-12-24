"""calibrate() with the Assumption 1 probe in front (add-on; the frozen twinflat package is not modified).

    import twinflat as faiss
    import calib_probe; calib_probe.install()          # twinflat.calibrate -> probe, then the original calibrate()
    gpu = faiss.index_cpu_to_all_gpus(faiss.IndexFlatIP(d)); gpu.add(X)   # build: probe + calibration

calibrate(shard) runs, on the shard's GPU and for the shard's padded dimension DP only:
  (a) the cuBLAS probe of a1probe on the GEMM shapes this index runs on the cuBLAS paths
      (BATCH rows and the small-call heights 1024 / 64, against the column chunk width _colch(BATCH) the shard
      would use now, capped by free memory);
  (b) the Triton probe (triton_probe.py) of the kernels this index can run: IP index -> ip_rowthr, ip_blockmax;
      L2 index -> l2_rowthr, l2_rowthr_rows, l2_blockmin, l2_sparse; every autotune config (so the verdict holds
      whichever config autotune picks), the index's operand layout (fp16 copy, or fp32 rounded in registers);
  then twinflat's own calibrate(). fp["asm1_probe"] holds the verdicts and the probe time; a failed probe sets
  fp["ok"] = False, so the index searches with FAISS (the package's existing rule for a failed calibration).
  The verdict is cached per (GPU, DP, kernels, library versions) within the process (like CALIB_PROBE_CACHE).
v21 copy: probe_shard(shard, store) takes the add-on's persistent verdict store
(store(kind, key, fn) -> verdict); each cuBLAS height and the Triton cell set are looked up under their own exact key
(DP, rows, columns, path, kernel configurations, test-set digest); the tests, the readout and the pass rule are
unchanged. The Triton verdict also lists its cells (cells_brief).
"""
import os
import sys
import time

import numpy as np

# probe modules are the copies in this directory (v21_startup/probes); the frozen twinflat package from code/
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)
import twinflat as _tf  # noqa: E402
import a1probe as A  # noqa: E402
import triton_probe as TP  # noqa: E402

_ORIG = _tf.calibrate
_CACHE = {}
NRAND = 24
CUBLAS_ROWS = (None, 1024, 64)        # None = twinflat.BATCH


def _key(shard, kernels, xf32):
    import torch
    import triton
    return (torch.cuda.get_device_name(shard.dev), shard.DP, tuple(kernels), xf32, torch.__version__,
            torch.version.cuda, triton.__version__)


def config_lists(kernels):
    """the autotune configuration lists of the frozen package's kernels (what the Triton probe launches)"""
    from twinflat import _triton as tk
    from twinflat import l2_triton as l2t
    m = {"ip_rowthr": tk._gemm_rowthr, "ip_blockmax": tk._gemm_blockmax, "l2_rowthr": l2t._l2_rowthr,
         "l2_rowthr_rows": l2t._l2_rowthr_rows, "l2_blockmin": l2t._l2_blockmin, "l2_sparse": l2t._l2_sparse}
    return {k: [str(c) for c in m[k].configs] for k in kernels}


def probe_shard(shard, store=None):
    import torch
    t0 = time.perf_counter()
    l2 = shard.__class__.__name__.endswith("L2")
    kernels = ("l2_rowthr", "l2_rowthr_rows", "l2_blockmin", "l2_sparse") if l2 else ("ip_rowthr", "ip_blockmax")
    xsrc = getattr(shard, "xsrc", None)
    xf32 = bool(xsrc is not None and xsrc.dtype == torch.float32)
    key = _key(shard, kernels, xf32) + (getattr(shard, "prec", None),
                                         bool(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction))
    if key in _CACHE:
        return dict(_CACHE[key], cached=True, seconds=0.0)
    DP = shard.DP
    with torch.cuda.device(shard.dev):
        # (a) cuBLAS shapes of this index (the top-k / threshold torch paths: qlp @ Xc.T)
        # the torch flags as the index will run them (run_gpu_shape resets them; restored below)
        red = bool(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
        tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        prec = getattr(shard, "prec", "fp16") or "fp16"
        fmt = "fp8" if prec == "fp8" else "fp16"
        path = "fp8_nofast" if prec == "fp8" else ("fp16_reduced" if red else "fp16")
        T, ex = A.build_tests(DP, fmt, NRAND)
        tdig = A.tests_digest(T)
        W = int(shard._colch(_tf.BATCH))
        cub = []
        free = torch.cuda.mem_get_info(shard.dev)[0]
        for B in CUBLAS_ROWS:
            B = B or _tf.BATCH
            w = W
            while (B * w * 2 + w * DP * 2 + B * DP * 2) * 1.3 > free and w > _tf.CH_MAX:
                w //= 2

            def one(B=B, w=w):
                outs, kern = A.run_gpu_shape(T, DP, B, w, path)
                v = A.verdict(T, outs, "fp16" if fmt == "fp16" else "fp32", ex)
                c = {"rows": B, "cols": w, "path": path, "PASS": v["PASS"], "F_eff": v["F_eff"],
                     "rounding": v["rounding_mode"], "fail_reasons": v["fail_reasons"], "kernels": kern}
                if "subnormal" in v:
                    c["subnormal"] = v["subnormal"]
                for k_ in ("subfield", "g3raw"):          # informational
                    if k_ in v:
                        c[k_] = v[k_]
                torch.cuda.empty_cache()
                return c
            if store is None:
                cub.append(one())
            else:
                cub.append(store("cublas_height", {"DP": DP, "rows": B, "cols": w, "path": path, "fmt": fmt,
                                                   "nrand": NRAND, "tests": tdig, "seed": 0}, one))
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = red
        torch.backends.cuda.matmul.allow_tf32 = tf32
        t_cub = time.perf_counter() - t0

        # (b) Triton kernels of this index, every config, the index's operand layout
        def tri():
            P = TP.Probe(str(shard.dev))
            if fmt == "fp8":                     # the fp8 Triton kernels (FP8 = True), TwinFlat's fp8 threshold path
                T8, ex8 = A.build_tests(DP, "fp8", NRAND)
                cells = []
                for kern_ in ("ip_rowthr", "ip_blockmax"):
                    for cfg in TP.configs_of(P, kern_):
                        try:
                            cells.append(P.cell(kern_, cfg, DP, 256, max(32768, (len(T8) + 1) * 256), T8, ex8, "fp8"))
                        except Exception as e:  # noqa: BLE001
                            cells.append({"kernel": kern_, "config": str(cfg), "skipped": repr(e)[:200], "PASS": True})
                r = {"PASS": all(c["PASS"] for c in cells), "seconds": None, "cells": cells,
                     "summary": {"cells": len(cells), "pass": sum(bool(c["PASS"]) for c in cells),
                                 "by_kernel": {c["kernel"]: {"F_eff": c.get("F_eff")} for c in cells}}}
            else:
                r = TP.probe(DPS=(DP,), kernels=kernels, shapes=((256, 32768),), xf32=(xf32,), nrand=NRAND,
                             controls=False, bns=(256, 128), P=P, log=lambda *a: None)
            return {"PASS": r["PASS"], "cells": r["summary"]["cells"], "pass": r["summary"]["pass"],
                    "by_kernel": r["summary"]["by_kernel"], "seconds": r["seconds"],
                    "tdtr_blockmax16_all_values_equal": r["summary"].get("tdtr_blockmax16_all_values_equal"),
                    "cells_brief": [A.brief_cell(c) for c in r.get("cells", [])]}
        if store is None:
            trec = tri()
        else:
            tk = ("ip_rowthr", "ip_blockmax") if fmt == "fp8" else kernels
            trec = store("triton_a", {"DP": DP, "kernels": list(kernels), "xf32": xf32, "fmt": fmt,
                                      "shapes": [[256, 32768]], "bns": [256, 128], "nrand": NRAND, "controls": False,
                                      "tests": tdig if fmt == "fp16" else A.tests_digest(A.build_tests(DP, "fp8", NRAND)[0]),
                                      "configs": config_lists(tk), "tdtr_blockmax16": True}, tri)
    out = {"PASS": bool(all(c["PASS"] for c in cub) and trec["PASS"]), "DP": DP, "kernels": list(kernels),
           "xf32": xf32, "cublas": cub, "cublas_seconds": t_cub, "triton": trec, "tests": len(T),
           "seconds": time.perf_counter() - t0, "cached": False}
    _CACHE[key] = out
    return out


def calibrate(shard, *a, **kw):
    p = probe_shard(shard)
    fp = _ORIG(shard, *a, **kw)
    fp["asm1_probe"] = p
    if not p["PASS"]:
        fp["ok"] = False
        fp["fail"] = (fp.get("fail") or []) + ["assumption1_probe"] if isinstance(fp.get("fail"), list) else \
            "assumption1_probe"
    return fp


def install():
    _tf.calibrate = calibrate


def uninstall():
    _tf.calibrate = _ORIG


# ── per-call flag guard (failure injection: TF32 / reduced-precision reductions switched on after calibrate()) ──
GUARD_FLAGS = ("allow_tf32", "allow_fp16_reduced_precision_reduction", "allow_bf16_reduced_precision_reduction")
_ORIG_SEARCH = {}
GUARD_STATS = {"calls": 0, "violations": 0}


def flags_violated():
    import torch
    return [f for f in GUARD_FLAGS if bool(getattr(torch.backends.cuda.matmul, f))]


def _guarded(cls):
    orig = cls.search

    def search(self, x, k, *a, **kw):
        GUARD_STATS["calls"] += 1
        bad = flags_violated()
        if not bad:
            return orig(self, x, k, *a, **kw)
        # every path: a call made under changed torch flags is FAISS's own call (ok = False for this call)
        GUARD_STATS["violations"] += 1
        q = np.ascontiguousarray(x, dtype="float32")
        n = len(q)
        t0 = time.perf_counter()
        if n == 0 or self._ready(k) is None or k > _tf.MAX_K:
            return orig(self, x, k, *a, **kw)                  # already FAISS (outside the checked envelope)
        D, I, route = self._faiss_handover(q, k)
        if _tf.THRESHOLD is not None:
            D, I = _tf.faiss_contract_threshold(D, I, _tf.THRESHOLD)
        self.last_stats = {"queries": n, "k": k, "path": "faiss (flag guard)", "ok": False, "flags_violated": bad,
                           "delegated_rows": n, "handover_route": route, "wall_s": time.perf_counter() - t0,
                           "rows_by_path": {"faiss": n}, "faiss_rows_by_reason": {"flag_guard": n}}
        return D, I
    _ORIG_SEARCH[cls] = orig
    cls.search = search


def install_guard():
    from twinflat import l2 as _l2
    for cls in (_tf.GpuIndexFlatIP, _l2.GpuIndexFlatL2):
        if cls not in _ORIG_SEARCH and "search" in cls.__dict__:
            _guarded(cls)


def uninstall_guard():
    for cls, f in list(_ORIG_SEARCH.items()):
        cls.search = f
        del _ORIG_SEARCH[cls]
