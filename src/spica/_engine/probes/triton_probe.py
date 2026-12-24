"""Assumption 1 probe for TwinFlat's Triton kernels (add-on beside the frozen package; twinflat is imported read-only).

Kernels probed (code/twinflat/_triton.py, l2_triton.py, tdtr_triton.py):
  ip_rowthr       _gemm_rowthr     fused fp16 GEMM + per-row threshold filter (IP threshold path; top-k triton re-scan)
  ip_blockmax     _gemm_blockmax   fused fp16 GEMM + block maxima (IP top-k triton path)
  l2_rowthr       _l2_rowthr       g^ = fl(xn + (-2) v) + per-row threshold, one global counter
  l2_rowthr_rows  _l2_rowthr_rows  same, per-row counters (the L2 default)
  l2_blockmin     _l2_blockmin     g^ block minima
  l2_sparse       _l2_sparse       second pass over the active (row, block) pairs
  tdtr_blockmax16 _blockmax16      fp16 block maxima of a stored score chunk (no arithmetic: checked bit-exact)
  controls: ip_rowthr / ip_blockmax with fp8-e4m3 operands (max_num_imprecise_acc=32, TwinFlat's fp8 mode).
Each tensor-core kernel is launched through its JITFunction with every autotune config of the package (so the
verdict does not depend on which config autotune picks for a given N), fp16 index copy and fp32 index rounded in
registers (XF32), at each padded dimension DP.

Reading the fp32 accumulator out of a fused kernel: the kernels never write the score. Each crafted test of
a1probe (ladder, rounding, reduction, lone, bound) gets its own query row and index column; every
other operand is zero.
  threshold kernels: per-row thresholds, bisection over the ordered fp32 bit patterns (32 launches) on "is (row,
    col) emitted". IP: v >= thr; the sign is found with scale = +1 / -1 (exact) so that zero background columns
    never pass a positive threshold. L2: test columns have xn = 0 (g^ = -2 v exactly), background columns xn = 3e38.
  block kernels: the test column is the only nonzero column of its block; IP max(v,0) and max(-v,0) with scale +-1;
    L2 min = g^ of the test column (background xn = 3e38).
The value is then judged by a1probe.verdict (F_eff = fraction bits kept, rounding mode, fp32 reductions, lone
products exact, Lemma 1/2 bound on random cases).

Callable: probe(DPS, kernels=..., shapes=..., quick=True) -> dict; see calib_probe.py for the calibrate() wrapper.
  python triton_probe.py [--quick] [--out certstress]
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

# probe modules are the copies in this directory (v21_startup/probes); the frozen twinflat package from code/
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)
import a1probe as A  # noqa: E402

NVDISASM = os.environ.get("NVDISASM", "nvdisasm")
NT = 1 << 22


def _f2key(f):
    """fp32 -> ordered int64 key (monotone in the float order; -0 and +0 adjacent)"""
    u = np.asarray(f, np.float32).view(np.uint32).astype(np.int64)
    return np.where(u & 0x80000000, -(u & 0x7FFFFFFF) - 1, u)


def _key2f(k):
    k = np.asarray(k, np.int64)
    u = np.where(k < 0, (-(k + 1)) | 0x80000000, k).astype(np.uint32)
    return u.view(np.float32)


class Probe:
    def __init__(self, dev="cuda"):
        import torch
        import twinflat  # noqa: F401  (registers the package for l2_triton)
        from twinflat import _triton as tk
        from twinflat import l2_triton as l2t
        from twinflat import tdtr_triton as tt
        self.torch, self.tk, self.l2t, self.tt = torch, tk, l2t, tt
        self.dev = torch.device(dev)
        self.cnt = torch.zeros(1024, dtype=torch.int64, device=self.dev)
        self.R = torch.empty(NT, dtype=torch.int32, device=self.dev)
        self.C = torch.empty(NT, dtype=torch.int32, device=self.dev)
        self.asm = {}

    # ── launches with an explicit config ──
    def _cfg(self, cfg):
        return dict(num_warps=cfg.num_warps, num_stages=cfg.num_stages, **cfg.kwargs)

    def _keep_asm(self, name, ck):
        if name in self.asm or ck is None:
            return
        try:
            ptx = ck.asm.get("ptx", "")
            rec = {"ptx_wgmma": ptx.count("wgmma.mma_async"), "ptx_mma_sync": ptx.count("mma.sync"),
                   "ptx_fma_f32": ptx.count("fma.rn.f32"), "ptx_add_f32": ptx.count("add.f32")
                   + ptx.count("add.rn.f32")}
            cub = ck.asm.get("cubin")
            if cub and os.path.exists(NVDISASM):
                with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as fh:
                    fh.write(cub); p = fh.name
                sass = subprocess.run([NVDISASM, "-c", p], capture_output=True, text=True).stdout
                os.unlink(p)
                ops = {}
                for ln in sass.splitlines():
                    s = ln.strip()
                    if not s.startswith("/*") or "*/" not in s:
                        continue
                    body = s.split("*/", 1)[1].strip().lstrip("{").strip()
                    if body.startswith("@"):
                        body = body.split(None, 1)[1] if " " in body else body
                    op = body.split(" ")[0].rstrip(";")
                    base = op.split(".")[0]
                    if base in ("HGMMA", "HMMA", "QGMMA", "IMMA", "FADD", "FFMA", "FMUL", "FMNMX", "HADD2", "HFMA2",
                                "F2FP", "WARPGROUP", "FSETP"):
                        ops[op] = ops.get(op, 0) + 1
                rec["sass_ops"] = ops
            self.asm[name] = rec
        except Exception as e:  # noqa: BLE001
            self.asm[name] = {"error": repr(e)}

    def ip_rowthr(self, cfg, q, X, thr, scale):
        torch, tk = self.torch, self.tk
        M, D = q.shape; N = X.shape[0]
        self.cnt.zero_()
        c = self._cfg(cfg)
        grid = (math.ceil(M / c["BM"]) * math.ceil(N / c["BN"]),)
        ck = tk._gemm_rowthr.fn[grid](q, X, thr, self.R, self.C, self.cnt, M, N, NT, float(scale), X.stride(0),
                                      X.shape[1], D=D, BK=tk._bk(D), FP8=q.dtype == torch.float8_e4m3fn,
                                      XF32=X.dtype == torch.float32, TILE_ATOMIC=True, KMASK=X.shape[1] < D,
                                      COMPACT=0, RMAX=16, NSH=1, **c)
        self._keep_asm(f"ip_rowthr|{D}|{q.dtype}|{X.dtype}|{cfg}", ck)
        n = int(self.cnt[0])
        assert 0 <= n <= NT, n
        return self.R[:n].long() * N + self.C[:n].long()

    def ip_blockmax(self, cfg, q, X, scale, BN):
        torch, tk = self.torch, self.tk
        M, D = q.shape; N = X.shape[0]
        NB = math.ceil(N / BN)
        out = torch.empty((M, NB), dtype=torch.float32, device=self.dev)
        c = self._cfg(cfg)
        grid = (math.ceil(M / c["BM"]) * NB,)
        ck = tk._gemm_blockmax.fn[grid](q, X, out, M, N, NB, float(scale), X.stride(0), X.shape[1], D=D,
                                        BK=tk._bk(D), FP8=q.dtype == torch.float8_e4m3fn,
                                        XF32=X.dtype == torch.float32, KMASK=X.shape[1] < D, BN=BN, **c)
        self._keep_asm(f"ip_blockmax|{D}|{q.dtype}|{X.dtype}|{BN}|{cfg}", ck)
        return out

    def l2_rowthr(self, cfg, q, X, xn, thr):
        tk, l2t = self.tk, self.l2t
        M, D = q.shape; N = X.shape[0]
        self.cnt.zero_()
        c = self._cfg(cfg)
        grid = (math.ceil(M / c["BM"]) * math.ceil(N / c["BN"]),)
        ck = l2t._l2_rowthr.fn[grid](q, X, xn, thr, self.R, self.C, self.cnt, M, N, NT, X.stride(0), X.shape[1],
                                     D=D, BK=l2t._bk(D), XF32=X.dtype == self.torch.float32, TILE_ATOMIC=True, **c)
        self._keep_asm(f"l2_rowthr|{D}|{X.dtype}|{cfg}", ck)
        n = int(self.cnt[0])
        assert 0 <= n <= NT, n
        return self.R[:n].long() * N + self.C[:n].long()

    def l2_rowthr_rows(self, cfg, q, X, xn, thr, capr=256):
        torch, l2t = self.torch, self.l2t
        M, D = q.shape; N = X.shape[0]
        cnt = torch.zeros(M, dtype=torch.int32, device=self.dev)
        Cr = torch.empty(M * capr, dtype=torch.int32, device=self.dev)
        c = self._cfg(cfg)
        grid = (math.ceil(M / c["BM"]) * math.ceil(N / c["BN"]),)
        ck = l2t._l2_rowthr_rows.fn[grid](q, X, xn, thr, Cr, cnt, M, N, capr, X.stride(0), X.shape[1], D=D,
                                          BK=l2t._bk(D), XF32=X.dtype == torch.float32, **c)
        self._keep_asm(f"l2_rowthr_rows|{D}|{X.dtype}|{cfg}", ck)
        assert int(cnt.max()) <= capr
        C2 = Cr.view(M, capr)
        r, j = torch.nonzero(torch.arange(capr, device=self.dev)[None, :] < cnt[:, None], as_tuple=True)
        return r.long() * N + C2[r, j].long()

    def l2_blockmin(self, cfg, q, X, xn, BN):
        torch, l2t = self.torch, self.l2t
        M, D = q.shape; N = X.shape[0]
        NB = math.ceil(N / BN)
        out = torch.empty((M, NB), dtype=torch.float32, device=self.dev)
        c = self._cfg(cfg)
        grid = (math.ceil(M / c["BM"]) * NB,)
        ck = l2t._l2_blockmin.fn[grid](q, X, xn, out, M, N, NB, X.stride(0), X.shape[1], D=D, BK=l2t._bk(D),
                                       XF32=X.dtype == torch.float32, BN=BN, **c)
        self._keep_asm(f"l2_blockmin|{D}|{X.dtype}|{BN}|{cfg}", ck)
        return out

    def l2_sparse(self, cfg, q, X, xn, thr, rows, blocks, BN, capr=256):
        """work items as sparse_pairs builds them, for the given active (row, block) pairs"""
        torch, l2t = self.torch, self.l2t
        M, D = q.shape; N = X.shape[0]
        ar = torch.as_tensor(rows, device=self.dev); aj = torch.as_tensor(blocks, device=self.dev)
        o = torch.argsort(aj * M + ar)
        ar, aj = ar[o].to(torch.int32).contiguous(), aj[o]
        GR = l2t.SPARSE_GR
        nb = math.ceil(N / BN)
        cnt_j = torch.bincount(aj, minlength=nb)
        start_j = torch.cumsum(cnt_j, 0) - cnt_j
        pos = torch.arange(len(aj), device=self.dev) - start_j[aj]
        WS = torch.nonzero((pos % GR) == 0).flatten()
        WJ = aj[WS].to(torch.int32).contiguous()
        WC = torch.minimum(cnt_j[aj[WS]] - pos[WS], torch.full_like(WS, GR)).to(torch.int32).contiguous()
        WS = WS.to(torch.int32).contiguous()
        Cr = torch.empty(M * capr, dtype=torch.int32, device=self.dev)
        cnt = torch.zeros(M, dtype=torch.int32, device=self.dev)
        ck = l2t._l2_sparse.fn[(len(WS),)](q, X, xn, thr, ar, WJ, WS, WC, Cr, cnt, N, capr, X.stride(0),
                                           X.shape[1], D=D, BK=l2t._bk(D), XF32=X.dtype == torch.float32, BN=BN,
                                           GR=GR, num_warps=cfg.num_warps, num_stages=cfg.num_stages)
        self._keep_asm(f"l2_sparse|{D}|{X.dtype}|{BN}|{cfg}", ck)
        assert int(cnt.max()) <= capr
        C2 = Cr.view(M, capr)
        r, j = torch.nonzero(torch.arange(capr, device=self.dev)[None, :] < cnt[:, None], as_tuple=True)
        return r.long() * N + C2[r, j].long()

    # ── operands ──
    def operands(self, tests, DP, M, N, fmt, xf32):
        """Q (M x DP), X (N x DP) with test t at (rows[t], cols[t]); all else zero"""
        torch = self.torch
        T = len(tests)
        rows = np.unique(np.linspace(0, M - 1, T).round().astype(np.int64))
        assert len(rows) == T, (M, T)
        cols = np.arange(T, dtype=np.int64) * 256 + (np.arange(T) * 37) % 256
        assert cols.max() < N
        Qh = np.zeros((M, DP), np.float32); Xh = np.zeros((N, DP), np.float32)
        for t, ts in enumerate(tests):
            Qh[rows[t]] = ts[4]; Xh[cols[t]] = ts[5]
        q = torch.from_numpy(Qh).to(self.dev)
        X = torch.from_numpy(Xh).to(self.dev)
        if fmt == "fp8":
            q = q.to(torch.float8_e4m3fn); X = X.to(torch.float8_e4m3fn)
        else:
            q = q.half()
            X = X if xf32 else X.half()
        return q, X, rows, cols

    # ── readouts ──
    def read_ip_thr(self, cfg, q, X, rows, cols, M, N):
        torch = self.torch
        T = len(rows)
        keys = torch.as_tensor(rows * N + cols, device=self.dev)

        def hit(thr_vals, scale):
            thr = torch.full((M,), float("inf"), device=self.dev)
            thr[torch.as_tensor(rows, device=self.dev)] = torch.as_tensor(thr_vals, device=self.dev)
            got = self.ip_rowthr(cfg, q, X, thr, scale)
            return torch.isin(keys, got).cpu().numpy()

        tiny = np.full(T, 2.0 ** -149, np.float32)
        out = np.zeros(T, np.float64)
        launches = 0
        for scale in (1.0, -1.0):
            pos = hit(tiny, scale); launches += 1
            lo = np.full(T, _f2key(np.float32(2.0 ** -149)), np.int64)
            hi = np.full(T, _f2key(np.float32(np.inf)), np.int64)
            while (hi - lo > 1).any():
                mid = (lo + hi) // 2
                h = hit(_key2f(mid), scale); launches += 1
                lo = np.where(h, mid, lo); hi = np.where(h, hi, mid)
            v = _key2f(lo).astype(np.float64) * scale
            out = np.where(pos, v, out)
        return out, launches

    def read_l2_thr(self, fn, q, X, xn, rows, cols, M, N):
        torch = self.torch
        T = len(rows)
        keys = torch.as_tensor(rows * N + cols, device=self.dev)

        def hit(thr_vals):
            thr = torch.full((M,), float("-inf"), device=self.dev)
            thr[torch.as_tensor(rows, device=self.dev)] = torch.as_tensor(thr_vals, device=self.dev)
            return torch.isin(keys, fn(thr)).cpu().numpy()

        lo = np.full(T, _f2key(np.float32(-np.inf)), np.int64)     # g <= f(lo) false
        hi = np.full(T, _f2key(np.float32(np.inf)), np.int64)      # g <= f(hi) true
        launches = 0
        while (hi - lo > 1).any():
            mid = (lo + hi) // 2
            h = hit(_key2f(mid)); launches += 1
            hi = np.where(h, mid, hi); lo = np.where(h, lo, mid)
        g = _key2f(hi).astype(np.float64)
        return -g / 2.0, launches

    # ── one (kernel, config, DP, shape, variant) cell ──
    def cell(self, kernel, cfg, DP, M, N, tests, exact, fmt="fp16", xf32=False, BN=256):
        torch = self.torch
        q, X, rows, cols = self.operands(tests, DP, M, N, fmt, xf32)
        launches = 1
        t0 = time.perf_counter()
        if kernel == "ip_rowthr":
            outs, launches = self.read_ip_thr(cfg, q, X, rows, cols, M, N)
        elif kernel == "ip_blockmax":
            r = torch.as_tensor(rows, device=self.dev); b = torch.as_tensor(cols // BN, device=self.dev)
            o1 = self.ip_blockmax(cfg, q, X, 1.0, BN)[r, b].double().cpu().numpy()
            o2 = self.ip_blockmax(cfg, q, X, -1.0, BN)[r, b].double().cpu().numpy()
            outs = np.where(o1 > 0, o1, -o2); launches = 2
            assert ((o1 == 0) | (o2 == 0)).all()
        else:
            xn = torch.full((N,), 3e38, dtype=torch.float32, device=self.dev)
            xn[torch.as_tensor(cols, device=self.dev)] = 0.0
            if kernel == "l2_rowthr":
                outs, launches = self.read_l2_thr(lambda thr: self.l2_rowthr(cfg, q, X, xn, thr), q, X, xn, rows,
                                                  cols, M, N)
            elif kernel == "l2_rowthr_rows":
                outs, launches = self.read_l2_thr(lambda thr: self.l2_rowthr_rows(cfg, q, X, xn, thr), q, X, xn,
                                                  rows, cols, M, N)
            elif kernel == "l2_sparse":
                outs, launches = self.read_l2_thr(
                    lambda thr: self.l2_sparse(cfg, q, X, xn, thr, rows, cols // BN, BN), q, X, xn, rows, cols, M, N)
            elif kernel == "l2_blockmin":
                r = torch.as_tensor(rows, device=self.dev); b = torch.as_tensor(cols // BN, device=self.dev)
                g = self.l2_blockmin(cfg, q, X, xn, BN)[r, b].double().cpu().numpy()
                outs = -g / 2.0
            else:
                raise ValueError(kernel)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        v = A.verdict(tests, outs, "fp32", exact)
        if fmt == "fp16":
            Qm = np.stack([t[4] for t in tests]); Xm = np.stack([t[5] for t in tests])
            hop = A.emulate(Qm, Xm, F=25, out="fp32")
            v["hopper_F25_model_bit_mismatches"] = int((outs.astype(np.float32).view(np.uint32)
                                                        != hop.astype(np.float32).view(np.uint32)).sum())
        v.update(kernel=kernel, config=str(cfg), DP=DP, rows=M, cols=N, fmt=fmt, xf32=xf32,
                 BN=BN if kernel in ("ip_blockmax", "l2_blockmin", "l2_sparse") else None,
                 launches=launches, seconds=dt)
        del q, X
        return v

    def tdtr_blockmax16(self, seed=0):
        """the TDTR per-tile cut: fp16 block maxima must equal torch's amax bit for bit (as values; +-0 compare
        equal, so -0/+0 choices are reported separately)"""
        torch, tt = self.torch, self.tt
        g = torch.Generator(device="cpu").manual_seed(seed)
        res = []
        for ch in (64, 128, 256, 512, 1024, 2048, 4096):
            m, W = 300, ch * 37
            S = (torch.randn((m, W + 64), generator=g) * 3).half()
            S[:, ::7] = torch.where(torch.rand((m, S[:, ::7].shape[1]), generator=g) < 0.5, -0.0, 0.0).half()
            S[::5, ::11] = 2.0 ** -24 * torch.randint(-3, 4, (S[::5, ::11].shape), generator=g).half()
            S[3, :] = -0.0
            S[4, :] = float("-inf"); S[4, 5] = -65504.0
            S = S.to(self.dev)
            MX = tt.blockmax(S, W, ch)
            ref = S[:, :W].view(m, -1, ch).amax(2)
            same_val = bool(torch.equal(MX.float(), ref.float()))
            same_bits = bool(torch.equal(MX.view(torch.int16), ref.view(torch.int16)))
            res.append({"ch": ch, "rows": m, "W": W, "values_equal": same_val, "bits_equal": same_bits})
        return res


def configs_of(P, kernel):
    tk, l2t = P.tk, P.l2t
    return {"ip_rowthr": tk._gemm_rowthr, "ip_blockmax": tk._gemm_blockmax, "l2_rowthr": l2t._l2_rowthr,
            "l2_rowthr_rows": l2t._l2_rowthr_rows, "l2_blockmin": l2t._l2_blockmin,
            "l2_sparse": l2t._l2_sparse}[kernel].configs


KERNELS = ("ip_rowthr", "ip_blockmax", "l2_rowthr", "l2_rowthr_rows", "l2_blockmin", "l2_sparse")


def probe(DPS=(96, 128, 224, 512, 960, 1024, 4096), kernels=KERNELS, shapes=((256, 32768),), xf32=(False, True),
          nrand=24, controls=True, bns=(256, 128), P=None, log=print):
    """run the probe; returns {"cells": [...], "summary": {...}, "PASS": bool (fp16 kernels only), "seconds": ...}"""
    t0 = time.perf_counter()
    P = P or Probe()
    cells = []
    skipped = []
    tests = {}
    for DP in DPS:
        tests[(DP, "fp16")] = A.build_tests(DP, "fp16", nrand)
    for DP in DPS:
        T, ex = tests[(DP, "fp16")]
        for kernel in kernels:
            for cfg in configs_of(P, kernel):
                for (M, N) in shapes:
                    for xf in xf32:
                        for BN in (bns if kernel in ("ip_blockmax", "l2_blockmin", "l2_sparse") else (None,)):
                            try:
                                v = P.cell(kernel, cfg, DP, M, max(N, (len(T) + 1) * 256), T, ex, "fp16", xf,
                                           BN or 256)
                            except Exception as e:  # noqa: BLE001
                                if "OutOfResources" not in type(e).__name__:
                                    raise
                                skipped.append({"kernel": kernel, "config": str(cfg), "DP": DP, "xf32": xf, "BN": BN,
                                                "reason": str(e)[:200]})
                                log(f"{kernel} DP={DP} {str(cfg)[:60]} SKIPPED (does not fit: autotune skips it)")
                                continue
                            cells.append(v)
                            log(f"{kernel:<15} DP={DP:<5} {M}x{N} xf32={int(xf)} BN={v['BN']} {str(cfg)[:60]:<60} "
                                f"{'PASS' if v['PASS'] else 'FAIL'} F_eff={v['F_eff']} round={v['rounding_mode']} "
                                f"bound={v['bound']['max_err_over_allowed']:.3g} "
                                f"F25model_mism={v.get('hopper_F25_model_bit_mismatches')} {v['seconds']:.2f}s")
    ctrl = []
    if controls:
        for DP in (DPS if len(DPS) <= 2 else (96, 512, 1024)):
            T8, ex8 = A.build_tests(DP, "fp8", nrand)
            for kernel in ("ip_rowthr", "ip_blockmax"):
                for cfg in configs_of(P, kernel)[:2]:
                    try:
                        v = P.cell(kernel, cfg, DP, 256, max(32768, (len(T8) + 1) * 256), T8, ex8, "fp8", False, 256)
                    except Exception as e:  # noqa: BLE001
                        v = {"kernel": kernel, "DP": DP, "config": str(cfg), "error": repr(e), "PASS": None}
                    v["control"] = "fp8"
                    ctrl.append(v)
                    log(f"CONTROL fp8 {kernel} DP={DP} {str(cfg)[:50]} PASS={v.get('PASS')} F_eff={v.get('F_eff')} "
                        f"reasons={v.get('fail_reasons')} {v.get('error', '')}")
    tdtr = P.tdtr_blockmax16()
    by = {}
    for c in cells:
        k = c["kernel"]
        b = by.setdefault(k, {"cells": 0, "pass": 0, "F_eff": set(), "rounding": set(), "max_bound_ratio": 0.0,
                              "F25_model_mismatch_cells": 0, "DP": set(), "configs": set()})
        b["cells"] += 1; b["pass"] += bool(c["PASS"]); b["F_eff"].add(c["F_eff"]); b["rounding"].add(c["rounding_mode"])
        b["max_bound_ratio"] = max(b["max_bound_ratio"], c["bound"]["max_err_over_allowed"])
        b["F25_model_mismatch_cells"] += c.get("hopper_F25_model_bit_mismatches", 0) > 0
        b["DP"].add(c["DP"]); b["configs"].add(c["config"])
    for b in by.values():
        for k in ("F_eff", "rounding", "DP"):
            b[k] = sorted(b[k], key=str)
        b["configs"] = len(b["configs"])
    summ = {"by_kernel": by, "cells": len(cells), "pass": sum(bool(c["PASS"]) for c in cells),
            "fp8_controls": {"runs": len(ctrl), "pass": sum(bool(c.get("PASS")) for c in ctrl),
                             "F_eff": sorted({str(c.get("F_eff")) for c in ctrl}),
                             "fail_reasons": sorted({r for c in ctrl for r in c.get("fail_reasons", [])})},
            "tdtr_blockmax16_all_values_equal": all(r["values_equal"] for r in tdtr),
            "tdtr_blockmax16_all_bits_equal": all(r["bits_equal"] for r in tdtr)}
    ok = summ["pass"] == summ["cells"] and summ["tdtr_blockmax16_all_values_equal"]
    summ["skipped_configs_out_of_resources"] = len(skipped)
    return {"PASS": bool(ok), "summary": summ, "skipped": skipped, "cells": cells, "controls": ctrl, "tdtr_blockmax16": tdtr,
            "asm": P.asm, "seconds": time.perf_counter() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--big", action="store_true", help="also production-size shapes (16384 x 262144) at DP <= 1024")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    env = A.environment()
    import triton
    env["triton"] = triton.__version__
    if a.quick:
        r = probe(DPS=(512,), shapes=((256, 32768),))
    else:
        r = probe()
        if a.big:
            rb = probe(DPS=(128, 512, 1024), shapes=((16384, 262144),), xf32=(False,), controls=False, bns=(256,))
            r["big_shapes"] = {"PASS": rb["PASS"], "summary": rb["summary"], "cells": rb["cells"],
                               "seconds": rb["seconds"]}
            r["PASS"] = r["PASS"] and rb["PASS"]
    r["environment"] = env
    name = "triton_probe_quick.json" if a.quick else "triton_probe.json"
    json.dump(r, open(os.path.join(a.out, name), "w"), indent=1,
              default=lambda o: o.item() if hasattr(o, "item") else sorted(o) if isinstance(o, set) else str(o))
    print(json.dumps(r["summary"], indent=1, default=str))
    print(f"PASS={r['PASS']} seconds={r['seconds']:.1f}")


if __name__ == "__main__":
    main()
