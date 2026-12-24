"""Probe of the fused scan kernels of a shard (probe_fused_shard), run when the index is built."""
import os
import sys
import time

# probe modules are the copies in this directory (v21_startup/probes); the frozen twinflat package from code/
HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import fused_calib as FC  # noqa: E402  (block_widths only)
import fused_probe_b as FPB  # noqa: E402
import v5_calib  # noqa: E402  (shape_probe)

_CACHE = {}
_ORIG = {}


def probe_fused_shard(mod, shard, store=None):
    """store(kind, key, fn) -> verdict (the add-on's persistent store; None = probe as before). The key holds the
    shard's padded dimension, layout, block widths, sub-block rule, every pass-A / pass-B / TMA configuration and the
    test-set digest; the verdict also lists its cells (cells_brief)."""
    import torch
    import triton
    fk = mod._fk
    t0 = time.perf_counter()
    xsrc = getattr(shard, "xsrc", None)
    xf32 = bool(xsrc is not None and xsrc.dtype == torch.float32)
    bns = tuple(b for b in FC.block_widths(mod, shard.N) if b >= 16)
    key = (torch.cuda.get_device_name(shard.dev), shard.DP, xf32, bns, fk.NSUB, fk.SUB_MIN, len(fk.FA_TMA_CONFIGS),
           torch.__version__, triton.__version__)
    if key in _CACHE:
        return dict(_CACHE[key], cached=True, seconds=0.0)

    def run():
        with torch.cuda.device(shard.dev):
            P = FPB.BProbe(str(shard.dev), fk=fk)
            r = FPB.probe_fused_b(DPS=(shard.DP,), BNS=bns, xf32=(xf32,), shapes=((256, 32768),), nsfn=fk.nsub_for,
                                  P=P, log=lambda *a: None)
        return {"PASS": r["PASS"], "DP": shard.DP, "xf32": xf32, "block_widths": list(bns),
                "sub_widths": sorted({b // fk.nsub_for(b) for b in bns}), "cells": r["summary"]["cells"],
                "pass": r["summary"]["pass"], "by_kernel": r["summary"]["by_kernel"],
                "skipped": r["summary"]["skipped_configs_out_of_resources"],
                "cells_brief": [FPB.A.brief_cell(c) for c in r["cells"]]}
    if store is None:
        out = run()
    else:
        T, _ = FPB.A.build_tests(shard.DP, "fp16", 24)
        out = store("fused_b", {"DP": shard.DP, "xf32": xf32, "block_widths": list(bns), "NSUB": fk.NSUB,
                                "SUB_MIN": fk.SUB_MIN, "nsub_for": {str(b): fk.nsub_for(b) for b in bns},
                                "FA_CONFIGS": [str(c) for c in fk.FA_CONFIGS], "FB_CONFIGS": [str(c) for c in fk.FB_CONFIGS],
                                "FA_TMA_CONFIGS": [str(c) for c in fk.FA_TMA_CONFIGS],
                                "FA_TMA_BY_BN": sorted([str(k), str(v)] for k, v in fk.FA_TMA_BY_BN.items())
                                if hasattr(fk.FA_TMA_BY_BN, "items") else sorted(str(b) for b in fk.FA_TMA_BY_BN),
                                "FA_IMPL": getattr(fk, "FA_IMPL", None), "SPARSE_GR": getattr(fk, "SPARSE_GR", None),
                                "CUT_DUAL": getattr(fk, "CUT_DUAL", None), "shapes": [[256, 32768]], "nrand": 24,
                                "tests": FPB.A.tests_digest(T)}, run)
    out = dict(out, seconds=time.perf_counter() - t0, cached=False)
    _CACHE[key] = out
    return out


def install(mod, cublas_and_release_triton=True):
    if mod in _ORIG:
        return
    orig = mod.calibrate
    _ORIG[mod] = orig
    cp = None
    if cublas_and_release_triton:
        import calib_probe as cp                       # imports the frozen package (same _triton.py sources)

    def calibrate(shard, *a, **kw):
        t0 = time.perf_counter()
        p1 = cp.probe_shard(shard) if cp is not None else None
        p2 = probe_fused_shard(mod, shard) if (mod.TOPK_KERNEL == "fused" and shard.prec in ("fp16", "bf16")) else None
        fp = orig(shard, *a, **kw)
        fp["asm1_probe"] = p1
        fp["fused_probe"] = p2
        fp["probe_seconds"] = time.perf_counter() - t0 - fp.get("seconds", 0.0)
        if (p1 is not None and not p1["PASS"]) or (p2 is not None and not p2["PASS"]):
            fp["ok"] = False
            fp["fail"] = "assumption1_probe"
        return fp
    mod.calibrate = calibrate
    mod.SHAPE_PROBE = v5_calib.shape_probe
    me = (os.path.abspath(__file__), "install")
    if me not in list(mod.WORKER_INIT):
        mod.WORKER_INIT = list(mod.WORKER_INIT) + [me]
