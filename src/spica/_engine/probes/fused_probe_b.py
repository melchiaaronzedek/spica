"""Probe of the second-pass kernels of the fused scan. Same tests as fused_probe.py."""
import math
import os
import sys
import time

import numpy as np

# probe modules are the copies in this directory (v21_startup/probes); the frozen twinflat package from code/
HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import fused_probe as FP0  # noqa: E402
A = FP0.A
TP = FP0.TP


class BProbe(FP0.FProbe):
    def fa_blockmax_ns(self, cfg, q, X, scale, BN, NS):
        torch, fk = self.torch, self.fk
        M, D = q.shape; N = X.shape[0]
        NB = math.ceil(N / BN)
        out = torch.empty((M, NB * NS), dtype=torch.float32, device=self.dev)
        c = self._cfg(cfg)
        grid = (math.ceil(M / c["BM"]) * NB,)
        xf32 = X.dtype == torch.float32
        kmask = X.shape[1] < D
        xpad = (not xf32) and (not kmask) and X.shape[0] >= NB * BN
        ck = fk._fa_blockmax.fn[grid](q, X, out, M, N, NB, float(scale), X.stride(0), X.shape[1], D=D, BK=fk._bk(D),
                                      XF32=xf32, KMASK=kmask, SCALE1=float(scale) == 1.0, XPAD=xpad, BN=BN, NS=NS,
                                      **c)
        self._keep_asm(f"fa_blockmax|{D}|{X.dtype}|{BN}|NS{NS}|{float(scale) == 1.0}|{cfg}", ck)
        return out

    def fa_tma_ns(self, cfg, q, X, scale, BN, NS):
        torch = self.torch
        M = q.shape[0]
        NB = math.ceil(X.shape[0] / BN)
        out2 = torch.empty((M, NB), dtype=torch.float32, device=self.dev) if getattr(self.fk, "CUT_DUAL", False) else None
        out = self.fk.block_max_tma(q.contiguous(), X, X.shape[0], BN, cfg=cfg, scale=scale, NS=NS, out2=out2)
        if out2 is not None:                 # the dual block-maximum output must equal the max of the sub maxima
            assert torch.equal(out2, out.view(M, NB, NS).amax(2)), "dual block maxima differ"
            self.dual_checked = getattr(self, "dual_checked", 0) + 1
        self.asm.setdefault(f"fa_tma|{q.shape[1]}|{BN}|NS{NS}|{cfg}", {"note": "TMA persistent kernel (asm not kept)"})
        return out

    def fcell_ns(self, kernel, cfg, DP, M, N, tests, exact, xf32, BN, NS):
        torch = self.torch
        q, X, rows, cols = self.operands(tests, DP, M, N, "fp16", xf32)
        t0 = time.perf_counter()
        fn = self.fa_blockmax_ns if kernel == "fa_blockmax" else self.fa_tma_ns
        W = BN // NS
        r = torch.as_tensor(rows, device=self.dev); b = torch.as_tensor(cols // W, device=self.dev)
        o1 = fn(cfg, q, X, 1.0, BN, NS)[r, b].double().cpu().numpy()
        o2 = fn(cfg, q, X, -1.0, BN, NS)[r, b].double().cpu().numpy()
        assert ((o1 == 0) | (o2 == 0)).all()
        outs = np.where(o1 > 0, o1, -o2)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        v = A.verdict(tests, outs, "fp32", exact)
        Qm = np.stack([t[4] for t in tests]); Xm = np.stack([t[5] for t in tests])
        hop = A.emulate(Qm, Xm, F=25, out="fp32")
        v["hopper_F25_model_bit_mismatches"] = int((outs.astype(np.float32).view(np.uint32)
                                                    != hop.astype(np.float32).view(np.uint32)).sum())
        v.update(kernel=kernel, config=str(cfg), DP=DP, rows=M, cols=N, fmt="fp16", xf32=xf32, BN=BN, NS=NS,
                 launches=2, seconds=dt)
        del q, X
        return v


def probe_fused_b(DPS, BNS, xf32=(False,), shapes=((256, 32768),), nsfn=None, nrand=24, P=None, log=print):
    """v5's probe set (fused_probe.probe_fused at BNS + the sub-block widths) plus every pass-A configuration at the
    NS = nsfn(BN) > 1 epilogues. nsfn(BN) -> NS (the candidate's nsub_for)."""
    t0 = time.perf_counter()
    P = P or BProbe()
    fk = P.fk
    nsfn = nsfn or (lambda bn: 1)
    subw = sorted({bn // nsfn(bn) for bn in BNS} | set(BNS), reverse=True)
    base = FP0.probe_fused(DPS=DPS, BNS=tuple(subw), xf32=xf32, shapes=shapes, nrand=nrand, P=P, log=log)
    cells, skipped = list(base["cells"]), list(base["skipped"])
    for DP in DPS:
        T, ex = A.build_tests(DP, "fp16", nrand)
        for kernel in ("fa_blockmax", "fa_tma"):
            cfgs = fk.FA_CONFIGS if kernel == "fa_blockmax" else fk.FA_TMA_CONFIGS
            for cfg in cfgs:
                for (M, N) in shapes:
                    for xf in (xf32 if kernel != "fa_tma" else (False,)):
                        for BN in BNS:
                            NS = nsfn(BN)
                            if NS <= 1 or (kernel == "fa_tma" and BN not in fk.FA_TMA_BY_BN):
                                continue
                            try:
                                v = P.fcell_ns(kernel, cfg, DP, M, max(N, (len(T) + 1) * 256), T, ex, xf, BN, NS)
                            except Exception as e:  # noqa: BLE001
                                if "OutOfResources" not in type(e).__name__:
                                    raise
                                skipped.append({"kernel": kernel, "config": str(cfg), "DP": DP, "xf32": xf, "BN": BN,
                                                "NS": NS, "reason": str(e)[:200]})
                                continue
                            cells.append(v)
                            log(f"{kernel:<12} DP={DP:<5} BN={BN} NS={NS} {str(cfg)[:58]:<58} "
                                f"{'PASS' if v['PASS'] else 'FAIL'} F_eff={v['F_eff']}")
    by = {}
    for c in cells:
        kname = c["kernel"] + (f"_ns{c['NS']}" if c.get("NS", 1) > 1 else "")
        b = by.setdefault(kname, {"cells": 0, "pass": 0, "F_eff": set(), "DP": set(), "BN": set(), "configs": set()})
        b["cells"] += 1; b["pass"] += bool(c["PASS"]); b["F_eff"].add(c["F_eff"])
        b["DP"].add(c["DP"]); b["BN"].add(c["BN"]); b["configs"].add(c["config"])
    for b in by.values():
        for k in ("F_eff", "DP", "BN"):
            b[k] = sorted(b[k], key=str)
        b["configs"] = len(b["configs"])
    summ = {"by_kernel": by, "cells": len(cells), "pass": sum(bool(c["PASS"]) for c in cells),
            "skipped_configs_out_of_resources": len(skipped), "dual_output_checks": getattr(P, "dual_checked", 0)}
    return {"PASS": bool(cells) and summ["pass"] == summ["cells"], "summary": summ, "skipped": skipped,
            "cells": cells, "seconds": time.perf_counter() - t0}
