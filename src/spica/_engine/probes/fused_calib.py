"""calibrate() with the probes of the fused scan kernels in front."""
import os
import sys
import time

# probe modules are the copies in this directory (v21_startup/probes); the frozen twinflat package from code/
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fused_probe as FP  # noqa: E402

_CACHE = {}
_ORIG = {}


def block_widths(mod, N):
    ks = sorted({1 << i for i in range(0, 11)} | {mod.MAX_K})
    return sorted({mod.effective_block(N, k, mod.FUSED_BN) for k in ks if k <= N}, reverse=True)


def probe_fused_shard(mod, shard):
    import torch
    import triton
    t0 = time.perf_counter()
    xsrc = getattr(shard, "xsrc", None)
    xf32 = bool(xsrc is not None and xsrc.dtype == torch.float32)
    bns = tuple(b for b in block_widths(mod, shard.N) if b >= 16)
    key = (torch.cuda.get_device_name(shard.dev), shard.DP, xf32, bns, torch.__version__, triton.__version__)
    if key in _CACHE:
        return dict(_CACHE[key], cached=True, seconds=0.0)
    with torch.cuda.device(shard.dev):
        P = FP.FProbe(str(shard.dev), fk=mod._fk)
        r = FP.probe_fused(DPS=(shard.DP,), BNS=bns, xf32=(xf32,), shapes=((256, 32768),), P=P, log=lambda *a: None)
    out = {"PASS": r["PASS"], "DP": shard.DP, "xf32": xf32, "block_widths": list(bns),
           "cells": r["summary"]["cells"], "pass": r["summary"]["pass"], "by_kernel": r["summary"]["by_kernel"],
           "skipped": r["summary"]["skipped_configs_out_of_resources"], "seconds": time.perf_counter() - t0,
           "cached": False}
    _CACHE[key] = out
    return out


def install(mod, cublas_and_release_triton=True):
    """wrap mod.calibrate (mod = the release-candidate package)"""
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


def uninstall(mod):
    if mod in _ORIG:
        mod.calibrate = _ORIG.pop(mod)
