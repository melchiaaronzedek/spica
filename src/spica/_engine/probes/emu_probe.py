"""Probe of the score GEMM of the selection emulator (tieemu). Compatibility order only."""
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a1probe as A  # noqa: E402

NRAND = 24
ROWS = (1, 200, 1024)         # 1: a single flagged row; 200: partial last block for BM = 64 and 128; 1024: whole blocks
SEED = 4321
KERNELS = {"ip": "_gemm16_f32", "l2": "_gemm16_l2"}
INSTR = [None]                # PTX instruction counts of the last launched variant
LAUNCHES = []                 # audit trail of the cells this process ran (kind, DP, BK, config, M, NC, PASS)


def bk_rule(DP):
    """tieemu.scores16 / tieemu_l2.keys16: BK = 64 if DP % 64 == 0 else 32"""
    return 64 if DP % 64 == 0 else 32


def kernel_of(emu_mod, kind):
    return getattr(emu_mod, KERNELS[kind])


def config_strs(emu_mod, kind):
    return [str(c) for c in kernel_of(emu_mod, kind).configs]


def widths(NC):
    """the tile width and a ragged width (not a multiple of 32, 128 or 256) no larger than it"""
    w = [int(NC)]
    r = min(int(NC), 33333)
    if r % 32 == 0:
        r -= 5
    if 0 < r < NC:
        w.append(r)
    return w


def tests_for(DP):
    """the a1probe fp16 test set, always with the field-alignment cases: this kernel stores fp32 scores,
    so they cost no extra launch here and every emulator verdict records how the GPU aligns subnormal products"""
    T, ex = A.build_tests(DP, "fp16", NRAND)
    if not any(t[1] == "subfield" for t in T):
        extra = A.subfield_tests(DP)
        T = T + extra
        ex = ex + [A.exact_sum(t[4], t[5]) for t in extra]
    return T, ex


def key(emu_mod, kind, DP, NC):
    T, _ = tests_for(DP)
    return {"kernel": KERNELS[kind], "kind": kind, "DP": int(DP), "BK": bk_rule(DP), "configs": config_strs(emu_mod, kind),
            "rows": list(ROWS), "cols": widths(NC), "nrand": NRAND, "seed": SEED, "tests": A.tests_digest(T)}


def _launch(emu_mod, kind, cfg, q16, X16, M, NC, out, cm, xn):
    import triton
    kern = kernel_of(emu_mod, kind).fn
    kw = dict(cfg.all_kwargs()) if hasattr(cfg, "all_kwargs") else dict(num_warps=cfg.num_warps,
                                                                        num_stages=cfg.num_stages, **cfg.kwargs)
    DP = q16.shape[1]
    grid = (triton.cdiv(M, kw["BM"]) * triton.cdiv(NC, kw["BN"]),)
    if kind == "ip":
        ck = kern[grid](q16, X16, out, cm, M, NC, out.stride(0), cm.stride(0), D=DP, BK=bk_rule(DP), **kw)
    else:
        ck = kern[grid](q16, X16, xn, out, cm, M, NC, out.stride(0), cm.stride(0), D=DP, BK=bk_rule(DP), **kw)
    try:                                  # which tensor-core instruction this compiled variant issues (its PTX)
        ptx = ck.asm.get("ptx", "") if ck is not None else ""
        INSTR[0] = {"wgmma.mma_async": ptx.count("wgmma.mma_async"), "mma.sync": ptx.count("mma.sync")}
    except Exception as e:  # noqa: BLE001
        INSTR[0] = {"error": repr(e)[:100]}


def cell(emu_mod, kind, cfg, DP, M, NC, T, ex, dev):
    """one (configuration, M, NC) launch set: the tests in chunks of at most M rows; returns the verdict record"""
    import torch
    g = torch.Generator(device=dev); g.manual_seed(SEED + DP + M)
    nT = len(T)
    outs = np.empty(nT)
    X = (torch.randn((NC, DP), device=dev, generator=g) / DP ** 0.5).to(torch.float16).contiguous()
    out = torch.empty((M, NC), dtype=torch.float32, device=dev)
    cm = torch.empty((M, -(-NC // 32)), dtype=torch.float32, device=dev)
    xn = torch.zeros(NC, dtype=torch.float32, device=dev) if kind == "l2" else None
    cols_all = np.unique(np.linspace(0, NC - 1, min(NC, max(nT, 2))).round().astype(int))
    launches = 0
    cmax_ok = True
    t0 = time.perf_counter()
    if M == 1:
        # one query row per launch: every test's index column is in place at once (distinct columns), the row is
        # rewritten per test; values are gathered on the GPU and read once
        cols = cols_all[np.linspace(0, len(cols_all) - 1, nT).round().astype(int)]
        if len(np.unique(cols)) < nT:
            cols = np.arange(nT) % NC
        assert len(np.unique(cols)) == nT, (nT, NC)
        ci = torch.as_tensor(cols, device=dev)
        X[ci] = torch.as_tensor(np.stack([t[5] for t in T]), device=dev, dtype=torch.float32).to(torch.float16)
        Qall = torch.as_tensor(np.stack([t[4] for t in T]), device=dev, dtype=torch.float32).to(torch.float16)
        vals = torch.empty(nT, dtype=torch.float32, device=dev)
        full = NC // 32 * 32
        okc = torch.ones((), dtype=torch.bool, device=dev)
        for ti in range(nT):
            _launch(emu_mod, kind, cfg, Qall[ti:ti + 1].contiguous(), X, 1, NC, out, cm, xn)
            vals[ti] = out[0, ci[ti]]
            if full and ti % 16 == 0:
                ref = out[:, :full].view(1, full // 32, 32)
                okc &= torch.equal(ref.amax(2) if kind == "ip" else ref.amin(2), cm[:, :full // 32])
        launches = nT
        v = vals.double()
        outs[:] = (v if kind == "ip" else v * -0.5).cpu().numpy()
        cmax_ok = bool(okc)
    for c0 in (range(0, nT, M) if M > 1 else ()):
        chunk = list(range(c0, min(nT, c0 + M)))
        Q = (torch.randn((M, DP), device=dev, generator=g) / DP ** 0.5).to(torch.float16).contiguous()
        rows = np.unique(np.linspace(0, M - 1, len(chunk)).round().astype(int))
        if len(rows) < len(chunk):
            rows = np.arange(len(chunk))
        cols = cols_all[np.linspace(0, len(cols_all) - 1, len(chunk)).round().astype(int)]
        if len(np.unique(cols)) < len(chunk):
            cols = np.arange(len(chunk)) % NC
        ci = torch.as_tensor(cols, device=dev)
        saved = X[ci].clone()
        for j, ti in enumerate(chunk):
            Q[rows[j]] = torch.as_tensor(T[ti][4], device=dev, dtype=torch.float32).to(torch.float16)
            X[cols[j]] = torch.as_tensor(T[ti][5], device=dev, dtype=torch.float32).to(torch.float16)
        _launch(emu_mod, kind, cfg, Q, X, M, NC, out, cm, xn)
        launches += 1
        ri = torch.as_tensor(rows[:len(chunk)], device=dev)
        v = out[ri, ci].double()
        outs[chunk] = (v if kind == "ip" else v * -0.5).cpu().numpy()
        # the chunk extrema the emulator's skip test reads must be those of the stored scores (comparisons only)
        full = NC // 32 * 32
        if full:
            ref = out[:, :full].view(M, full // 32, 32)
            ref = ref.amax(2) if kind == "ip" else ref.amin(2)
            cmax_ok = cmax_ok and bool(torch.equal(ref, cm[:, :full // 32]))
        X[ci] = saved
        del Q
    torch.cuda.synchronize(dev)
    v = A.verdict(T, outs, "fp32", ex)
    Qm = np.stack([t[4] for t in T]); Xm = np.stack([t[5] for t in T])
    hop = A.emulate(Qm, Xm, F=25, out="fp32")
    rec = {"kernel": KERNELS[kind], "config": str(cfg), "DP": int(DP), "BK": bk_rule(DP), "rows": int(M),
           "cols": int(NC), "PASS": bool(v["PASS"] and cmax_ok), "F_eff": v["F_eff"], "rounding_mode": v["rounding_mode"],
           "fail_reasons": v["fail_reasons"] + ([] if cmax_ok else ["chunk_extrema"]), "bound": v["bound"],
           "chunk_extrema_ok": cmax_ok, "launches": launches, "ptx_instructions": INSTR[0],
           "hopper_F25_model_bit_mismatches": int((outs.astype(np.float32).view(np.uint32)
                                                   != hop.astype(np.float32).view(np.uint32)).sum()),
           "seconds": time.perf_counter() - t0}
    for k in ("subnormal", "subfield", "g3raw"):
        if k in v:
            rec[k] = v[k]
    del X, out, cm
    LAUNCHES.append({k: rec[k] for k in ("kernel", "config", "DP", "BK", "rows", "cols", "PASS")})
    return rec


def probe(emu_mod, kind, DP, NC, dev, log=lambda *a: None):
    """every autotune configuration x ROWS x widths(NC); PASS = all cells pass"""
    import torch
    t0 = time.perf_counter()
    dev = torch.device(dev)
    T, ex = tests_for(DP)
    cells = []
    with torch.cuda.device(dev):
        tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        for cfg in kernel_of(emu_mod, kind).configs:
            for M in ROWS:
                for w in widths(NC):
                    c = cell(emu_mod, kind, cfg, DP, M, w, T, ex, dev)
                    cells.append(c)
                    log(f"{c['kernel']} DP={DP} BK={c['BK']} {M}x{w} {str(cfg)[:60]:<60} "
                        f"{'PASS' if c['PASS'] else 'FAIL'} F_eff={c['F_eff']} round={c['rounding_mode']} "
                        f"subfield={c.get('subfield', {}).get('alignment')} g3raw={c.get('g3raw', {}).get('exact')}/"
                        f"{c.get('g3raw', {}).get('cases')} {c['seconds']:.2f}s")
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.cuda.empty_cache()
    return {"PASS": bool(cells) and all(c["PASS"] for c in cells), "kernel": KERNELS[kind], "kind": kind, "DP": int(DP),
            "BK": bk_rule(DP), "tile_cols": int(NC), "cells": len(cells), "pass": sum(bool(c["PASS"]) for c in cells),
            "F_eff": sorted({str(c["F_eff"]) for c in cells}), "rounding": sorted({c["rounding_mode"] for c in cells}),
            "subfield_alignment": sorted({c.get("subfield", {}).get("alignment", "n/a") for c in cells}),
            "configs": config_strs(emu_mod, kind), "tests": len(T), "cells_brief": cells,
            "seconds": time.perf_counter() - t0}


def autotune_audit(emu_mod, kind, probe_rec):
    """after searches: every configuration the engine's autotuner chose for this kernel (its cache: key -> Config)
    must be one of the probed PASS configurations of that dimension"""
    kern = kernel_of(emu_mod, kind)
    ok_cfg = {c["config"] for c in (probe_rec or {}).get("cells_brief", []) if c["PASS"]}
    chosen = [{"key": [str(x) for x in k], "config": str(c), "probed_pass": str(c) in ok_cfg}
              for k, c in getattr(kern, "cache", {}).items()]
    return {"kernel": KERNELS[kind], "chosen": chosen, "all_probed": all(c["probed_pass"] for c in chosen)}
