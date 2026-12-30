"""Distributed study driver for torchrun. One process per GPU. See docs/distributed.md."""
import argparse
import sys
import ctypes
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import time
import types

from vectors import matrix, read_rows

RANK = int(os.environ.get("RANK", "0"))
W = int(os.environ.get("WORLD_SIZE", "1"))
LOCAL = int(os.environ.get("LOCAL_RANK", "0"))
V18_FAISSM, V19_IL2, V18_FORCE = True, True, False
V26_FRESH, V26_GC = False, True
RESERVE_DEFAULT = 6 << 30
FLT_MAX = 3.4028234663852886e38
ROLE = {"sharded": "ref", "matched": "faissb", "canonical": "twinc", "compat": "twinb", "direct": "single"}


def log(*args):
    print(f"[rank {RANK}]", *args, flush=True)


def save(path, values):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(values, indent=2, default=lambda v: v.item()) + "\n")
    tmp.replace(path)


def tile_cols_for(d, dev):
    """FAISS DistanceUtils.cuh chooseTileSize (same rule as twinflat.faiss_tiles)"""
    rows = 1024 if d <= 32 else 512
    mem = torch.cuda.get_device_properties(dev).total_memory
    target = (512 << 20) if mem <= (4 << 30) else (768 << 20) if mem <= (8 << 30) else (1 << 30)
    return rows, target // (2 * 4) // rows


def load_rows_to(path, a, b, dev, chunk=1 << 22):
    """rows [a, b) of .fbin/.f32bin/.u8bin into a new fp32 CUDA tensor on dev (uint8 converted exactly)"""
    mm = matrix(path)
    d = mm.shape[1]
    X = torch.empty((b - a, d), dtype=torch.float32, device=dev)
    pin = torch.empty((min(chunk, b - a), d), dtype=torch.float32).pin_memory()
    for i in range(a, b, chunk):
        j = min(b, i + chunk)
        pin[:j - i].numpy()[:] = mm[i:j]
        X[i - a:j - a].copy_(pin[:j - i], non_blocking=False)
    del mm
    return X


def bfknn(res, dev, X, Q, k, Dout, Iout, l2):
    a = faiss.GpuDistanceParams()
    a.metric = faiss.METRIC_L2 if l2 else faiss.METRIC_INNER_PRODUCT
    a.k = k; a.dims = X.shape[1]
    a.vectors = faiss.cast_integer_to_void_ptr(X.data_ptr()); a.vectorsRowMajor = True
    a.vectorType = faiss.DistanceDataType_F32; a.numVectors = X.shape[0]
    a.queries = faiss.cast_integer_to_void_ptr(Q.data_ptr()); a.queriesRowMajor = True
    a.queryType = faiss.DistanceDataType_F32; a.numQueries = Q.shape[0]
    a.outDistances = faiss.cast_integer_to_float_ptr(Dout.data_ptr())
    a.outIndicesType = faiss.IndicesDataType_I64
    a.outIndices = faiss.cast_integer_to_void_ptr(Iout.data_ptr())
    a.device = dev
    faiss.bfKnn(res, a)


def tstats(ts):
    a = np.asarray(ts, dtype=np.float64)
    rng = np.random.default_rng(0)
    m = np.median(rng.choice(a, (10000, len(a))), 1)
    return {"median_s": float(np.median(a)), "min_s": float(a.min()), "max_s": float(a.max()),
            "ci95_median_s": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))],
            "all_s": [float(x) for x in a]}


def same_rows(D, I, Dr, Ir):
    return (D.view(np.int32) == Dr.view(np.int32)).all(1) & (I == Ir).all(1)


def mem(dev):
    f, t = torch.cuda.mem_get_info(dev)
    return {"free": int(f), "total": int(t), "torch_reserved": int(torch.cuda.memory_reserved(dev)),
            "torch_allocated": int(torch.cuda.memory_allocated(dev))}


class TdtrLeftRows(MemoryError):
    """v17: TDTR left rows to the caller (its own out-of-memory exit): treated as an out-of-memory error (A3)"""


def is_oom(e):
    """v17: an out-of-memory error of torch, or a FAISS / CUDA allocation failure surfaced as a RuntimeError (the
    tests of tdtr._is_oom and twinflat._alloc_failure)"""
    if isinstance(e, getattr(torch, "OutOfMemoryError", ())) or isinstance(e, MemoryError):
        return True
    s = str(e).lower()
    return isinstance(e, RuntimeError) and ("out of memory" in s or "cudamalloc" in s or "cudaerrormemoryallocation" in s
                                            or "temporarymemoryoverflow" in s or ("alloc" in s and "fail" in s))


# ======================================================================== v17 (A2) + v22: the measured route policy
MODES = ("rows", "whole")
P1_CODES = (None, "faiss", "scores")
BUILDERS = ("tdtr", "emu", "faiss", "faissm", "il2")
KINDS = ("default", "probe", "trial", "keep", "pair", "frozen")      # v22: + "pair" (the incumbent's call of a paired
#                                                                      trial) and "frozen" (a call after the warm-up)
# v21 (14 Dec): re-check. Trials run in the warm-up calls, which are slower than settled calls and not by the same
# factor for every plan. Once, from call V21_RECHECK_CALL on, a rejected plan whose rejected value is near the
# incumbent's is trialled again. V21_RECHECK=0 disables it. v22: the re-check is a paired trial like every other, its
# margin is V22_RECHECK_MARGIN, and it has no last call (the warm-up lasts until the policy is settled).
V21_RECHECK = os.environ.get("V21_RECHECK", "1") != "0"
V21_RECHECK_CALL = int(os.environ.get("V21_RECHECK_CALL", "10"))
# v22 (20 Dec 2026): robust route selection. In v21 a plan was accepted on the minimum of two calls against the
# incumbent's minimum, and the switch-back rule cut the incumbent's history to its last two calls. On Deep1B 3x4, K = 10
# (the study) three slow warm-up calls of the incumbent (1.3-1.9 s, usual 0.6-0.9 s; the extra time in the
# first pass and the gather) made the rule adopt a slower list builder (1.15 s), and that trial ran into the timed calls.
# v22 keeps v21's model, probes and trial triggers and changes four things, the same for all layouts, K and builders:
#  1. A trial is PAIRED. After one unscored call of the challenger (compilation, allocation), challenger and incumbent
#     calls alternate (C I C I ...), so slow periods of the nodes hit both plans. After V22_PAIRS (5) pairs the
#     challenger is adopted when median(C) < (1 - V22_MARGIN) * median(I) (margin 3 %), else rejected. From
#     V22_MIN_PAIRS (3) pairs on the trial ends early when the samples are separated: adopted when
#     max(C) < (1 - V22_MARGIN) * min(I), rejected when min(C) > max(I).
#  2. The incumbent's history is never cut. The switch-back test uses the median of its last V22_HIST (5) calls and
#     only opens a paired trial. A plan is trialled at most V22_MAX_TRIALS (2) times.
#  3. The warm-up lasts until the policy is settled: at least --warm calls, then until no probe or trial is open and
#     the last V22_SETTLE (3) calls kept the incumbent; at most V22_WARM_MAX (160) calls or V22_WARM_SECONDS (1800 s)
#     per K. Rank 0 decides and an all-reduce tells all ranks.
#  4. Before the first timed call the route is FROZEN: timed calls run the incumbent only, with no probe, trial or
#     switch. An open trial is abandoned at the freeze and the incumbent stays.
# Routes return the same bytes (every warm and timed call is still byte-compared), so only time changes.
V22_PAIRS = int(os.environ.get("V22_PAIRS", "5"))
V22_MIN_PAIRS = int(os.environ.get("V22_MIN_PAIRS", "3"))
V22_MARGIN = float(os.environ.get("V22_MARGIN", "0.03"))
V22_MAX_TRIALS = int(os.environ.get("V22_MAX_TRIALS", "2"))
V22_HIST = int(os.environ.get("V22_HIST", "5"))
V22_SETTLE = int(os.environ.get("V22_SETTLE", "3"))
V22_WARM_MAX = int(os.environ.get("V22_WARM_MAX", "160"))
V22_WARM_SECONDS = float(os.environ.get("V22_WARM_SECONDS", "1800"))
V22_RECHECK_MARGIN = float(os.environ.get("V22_RECHECK_MARGIN", "0.25"))
V22_CONSTS = {"V22_PAIRS": V22_PAIRS, "V22_MIN_PAIRS": V22_MIN_PAIRS, "V22_MARGIN": V22_MARGIN,
              "V22_MAX_TRIALS": V22_MAX_TRIALS, "V22_HIST": V22_HIST, "V22_SETTLE": V22_SETTLE,
              "V22_WARM_MAX": V22_WARM_MAX, "V22_WARM_SECONDS": V22_WARM_SECONDS,
              "V22_RECHECK_MARGIN": V22_RECHECK_MARGIN, "V21_RECHECK": V21_RECHECK, "V21_RECHECK_CALL": V21_RECHECK_CALL}


def plan_str(p):
    return f"{p[0]}/{p[1] or '-'}/{p[2]}" if p else None


def _med(v):
    s = sorted(v)
    n = len(s)
    return float(s[n // 2]) if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def paired_verdict(C, I, pairs=None, min_pairs=None, margin=None):
    """v22 rule 1 on the samples of one paired trial: 'adopt', 'reject' or None (another pair is needed)"""
    pairs = V22_PAIRS if pairs is None else pairs
    min_pairs = V22_MIN_PAIRS if min_pairs is None else min_pairs
    margin = V22_MARGIN if margin is None else margin
    n = min(len(C), len(I))
    if n < min_pairs:
        return None
    C, I = C[:n], I[:n]
    if max(C) < (1.0 - margin) * min(I):
        return "adopt"
    if min(C) > max(I):
        return "reject"
    if n >= pairs:
        return "adopt" if _med(C) < (1.0 - margin) * _med(I) else "reject"
    return None


class Route:
    """v17 (A2), v22: the measured route policy of one K. Every rank holds one; only rank 0's decide() / update() run,
    and its plan reaches every rank at the start of each call. All times are maxima over ranks of one call.
    Plans are (mode, first-pass contract, builder) tuples: ("rows", "faiss" | "scores", b) or ("whole", None, b)."""

    def __init__(self, k, n, builders, p1s, fused, consts):
        self.k, self.n = int(k), int(n)
        self.builders = list(builders)        # usable on every rank; the default builder first
        self.p1s = list(p1s)                  # first-pass contracts; the default first
        self.inc = ("rows", self.p1s[0], self.builders[0])     # the incumbent (the default plan to start)
        self.inc_cost = None                  # its last measured seconds (probe work excluded)
        self.inc_hist = []                    # its measured seconds since adoption (v22: never cut)
        self.trial = None                     # v22: {"plan", "C", "I", "warmed", "next"} of a paired trial in progress
        self.fused = bool(fused)              # the default first pass is the fused IP kernel
        self.c = dict(consts)                 # ALL_OFF_MARGIN(_FUSED), ALL_OFF_LOSSES, EMU_REPROBE_FACTOR, DISPATCH_SAMPLES
        self.p1_s = {}                        # contract -> first-pass seconds
        self.g = None                         # gather to rank 0 + merge + broadcast seconds (rows mode)
        self.l = {}                           # builder -> list seconds per row
        self.x = None                         # exchange + pair pass + gather seconds per row
        self.f = None                         # tied fraction of the last call
        self.ntie = 0                         # tied rows of the last call
        self.verified = {}                    # builder -> True / False (probe: merged rows == the incumbent's)
        self.probe_n = {}                     # builder -> tied rows of the call that probed it
        self.rejected = {}                    # plan -> its median in the paired trial that rejected or displaced it
        self.losses = 0
        self.pending = None                   # plan to trial on the next call (switch back, re-check)
        self.calls = 0
        self.events = []
        self.faiss_limited = None             # v18: FAISS lists ran in chunks smaller than the call (memory-limited)
        self.rechecked = set()                # v21: plans already re-checked
        self.frozen = False                   # v22: set before the first timed call
        self.ntrials = {}                     # v22: plan -> paired trials opened
        self.trials = []                      # v22: log of finished trials
        self.hist = {}                        # v22: plan -> all measured seconds, in call order
        self.keep_streak = 0                  # v22: consecutive calls that kept the incumbent and opened nothing
        self.freeze_info = None

    # ---- model
    def plans(self):
        out = []
        for b in self.builders:
            if self.verified.get(b) is False:
                continue
            if b == "faissm":                 # v18: whole mode only (the copy is released for the whole call)
                out += [("whole", None, b)]
                continue
            out += [("rows", c, b) for c in self.p1s] + [("whole", None, b)]
        return out

    def predict(self, plan):
        mode, c, b = plan
        if b not in self.l:
            return None
        lx = self.l[b] + (self.x or 0.0)
        if mode == "whole":
            return self.n * lx
        if c not in self.p1_s or self.f is None:
            return None
        return self.p1_s[c] + (self.g or 0.0) + self.f * self.n * lx

    def estimate(self, plan):
        """a rejected or displaced plan's median in its paired trial; the incumbent's own minimum; otherwise the
        incumbent's minimum plus the model's difference between the plan and the incumbent (anchored on measurement,
        so that what the linear model gets wrong for both cancels)"""
        if plan in self.rejected:
            return self.rejected[plan]
        imin = self.inc_min()
        if plan == self.inc and imin is not None:
            return imin
        pp = self.predict(plan)
        if pp is None:
            return None
        pi = self.predict(self.inc)
        if pi is None or imin is None:
            return pp
        return imin + (pp - pi)

    def margin(self, *plans):
        """ALL_OFF_MARGIN_FUSED when one of the compared plans runs the fused pass 1, else ALL_OFF_MARGIN"""
        fused_p1 = self.fused and any(p[0] == "rows" and p[1] == "faiss" for p in plans)
        return self.c["ALL_OFF_MARGIN_FUSED"] if fused_p1 else self.c["ALL_OFF_MARGIN"]

    def inc_min(self):                       # the incumbent's best measurement: the trial trigger
        return min(self.inc_hist) if self.inc_hist else None

    def recent_med(self):                    # v22: median of its last V22_HIST calls: switch-back and re-check tests
        return _med(self.inc_hist[-V22_HIST:]) if self.inc_hist else None

    def can_trial(self, p):                  # v22: a plan is trialled at most V22_MAX_TRIALS times, never when frozen
        return (not self.frozen) and self.ntrials.get(p, 0) < V22_MAX_TRIALS

    def best_builder(self):
        ok = [b for b in self.builders if b in self.l and self.verified.get(b) is not False and b != "faissm"]
        return min(ok, key=lambda b: self.l[b]) if ok else self.inc[2]

    # ---- decisions (rank 0)
    def _next(self):
        """(plan, builder to probe or None, kind, plan of the trial to open or None) for the next call; no state change"""
        if self.frozen:
            return self.inc, None, "frozen", None
        if self.calls == 0:
            return self.inc, None, "default", None
        if self.trial is not None:                              # the next call of the paired trial in progress
            t = self.trial
            if (not t["warmed"]) or t["next"] == "C":
                return t["plan"], None, "trial", None
            return self.inc, None, "pair", None
        if self.pending is not None:
            return self.pending, None, "trial", self.pending
        if self.ntie > 0:                                       # 1. a builder without a rate (or due for a re-probe)
            for b in self.builders:
                if b == self.inc[2] or self.verified.get(b) is False or b == "faissm":     # v18: trialled, not probed
                    continue
                due = b not in self.l or self.ntie >= max(64, self.c["EMU_REPROBE_FACTOR"] * self.probe_n.get(b, 1 << 62))
                if due:
                    return self.inc, b, "probe", None
        if len(self.inc_hist) < 2:                              # two measurements (the first is the cold call)
            return self.inc, None, "keep", None
        for c in self.p1s:                                      # 2. a first-pass contract without a rate
            if c not in self.p1_s:
                p = ("rows", c, self.best_builder())
                if p not in self.rejected and self.can_trial(p):
                    return p, None, "trial", p
        est = [(self.estimate(p), i, p) for i, p in enumerate(self.plans())]
        est = [e for e in est if e[0] is not None]
        if est:                                                 # 3. the predicted best plan
            e_best, _, best = min(est)
            imin = self.inc_min()
            if (best != self.inc and best not in self.rejected and imin is not None and e_best < imin
                    and self.can_trial(best)):
                return best, None, "trial", best
        pm = ("whole", None, "faissm")                         # v18: 2b. FAISS lists at the matched geometry
        if ("faissm" in self.builders and "faissm" not in self.l and pm not in self.rejected
                and self.verified.get("faissm") is not False and self.ntie > 0 and self.can_trial(pm)):
            imin = self.inc_min()
            ef = self.estimate(("whole", None, "faiss"))
            go = (self.faiss_limited is True and ef is not None and imin is not None
                  and ef <= (1.0 + self.c["ALL_OFF_MARGIN_FUSED"]) * imin)
            if go or (V18_FORCE and self.ntie >= self.n):
                return pm, None, "trial", pm
        return self.inc, None, "keep", None

    def decide(self):
        """(plan, builder to probe or None, kind) for the next call"""
        plan, pb, kind, opn = self._next()
        if opn is not None:                                     # v22: open a paired trial
            self.pending = None
            self.trial = {"plan": opn, "C": [], "I": [], "warmed": False, "next": "C", "first_call": self.calls + 1}
            self.ntrials[opn] = self.ntrials.get(opn, 0) + 1
        return plan, pb, kind

    def settled(self, warm_min):
        """v22 rule 3: the warm-up may end (rank 0, after a call)"""
        return (self.calls >= warm_min and self.trial is None and self.pending is None
                and self.keep_streak >= V22_SETTLE and self._next()[2] == "keep")

    def freeze(self, reason="settled"):
        """v22 rule 4: before the first timed call; an open trial is abandoned and the incumbent stays"""
        if self.frozen:
            return
        self.freeze_info = {"after_call": self.calls, "reason": reason, "incumbent": plan_str(self.inc),
                            "abandoned_trial": (dict(self.trial, plan=plan_str(self.trial["plan"])) if self.trial else None),
                            "dropped_pending": plan_str(self.pending)}
        self.trial = None
        self.pending = None
        self.frozen = True

    def update(self, plan, kind, probe_b, m):
        """after a call: m = this call's measurements, maxima over ranks (tied_owner: sum over ranks)"""
        self.calls += 1
        mode, c, b = plan
        ev = {"call": self.calls, "kind": kind, "plan": plan_str(plan), "seconds": round(m["total"], 6)}
        if mode == "rows":
            self.p1_s[c] = m["p1"]
            self.g = m["g"]
            self.ntie = int(m["ntie"])
        else:
            self.ntie = int(m["tied_owner"])
        self.f = self.ntie / max(1, self.n)
        if m.get("faiss_limited", -1) >= 0:
            self.faiss_limited = bool(m["faiss_limited"] > 0)
        if m.get("copy_ok", 1) < 1:               # v18: the copy was not released on some rank: faissm not used
            self.verified["faissm"] = False
        ev["tied_rows"] = self.ntie
        if m["rows_listed"] > 0:
            self.l[b] = m["lists"] / m["rows_listed"]
            self.x = m["x"] / m["rows_listed"]
        if probe_b is not None and m["probe_rows"] > 0:
            ok = bool(m["probe_equal"])
            self.verified[probe_b] = ok
            self.probe_n[probe_b] = self.ntie
            if ok:
                self.l[probe_b] = m["probe_lists"] / m["probe_rows"]
            ev.update(probe=probe_b, probe_rows=int(m["probe_rows"]), probe_equal=ok,
                      probe_s_per_row=(m["probe_lists"] / m["probe_rows"]))
        cost = m["total"]
        self.hist.setdefault(plan_str(plan), []).append(cost)
        if self.frozen or kind == "frozen":                     # v22: timed calls only record
            if plan == self.inc:
                self.inc_cost = cost
                self.inc_hist = (self.inc_hist + [cost])[-64:]
            self.events.append(ev)
            return
        if kind == "trial":                                     # v22: the challenger's call of a paired trial
            t = self.trial
            self.keep_streak = 0
            if not t["warmed"]:
                t["warmed"] = True
                ev["decision"] = "paired trial: first call of the challenger, not scored"
            else:
                t["C"].append(cost)
                t["next"] = "I"
                ev["decision"] = f"paired trial: challenger sample {len(t['C'])}"
            self.events.append(ev)
            return
        if kind == "pair":                                      # v22: the incumbent's call of a paired trial
            t = self.trial
            self.keep_streak = 0
            t["I"].append(cost)
            t["next"] = "C"
            self.inc_cost = cost
            self.inc_hist = (self.inc_hist + [cost])[-64:]
            v = paired_verdict(t["C"], t["I"])
            if v is None:
                ev["decision"] = f"paired trial: incumbent sample {len(t['I'])}"
                self.events.append(ev)
                return
            mc, mi = _med(t["C"]), _med(t["I"])
            early = len(t["I"]) < V22_PAIRS
            rec = {"plan": plan_str(t["plan"]), "incumbent": plan_str(self.inc), "C": list(t["C"]), "I": list(t["I"]),
                   "median_C": mc, "median_I": mi, "verdict": v, "early": early, "calls": [t["first_call"], self.calls]}
            self.trials.append(rec)
            self.trial = None
            if v == "adopt":
                ev["decision"] = (f"adopted {plan_str(t['plan'])}: median {mc:.4f} s of {len(t['C'])} calls < "
                                  f"(1 - {V22_MARGIN}) x incumbent {plan_str(self.inc)} median {mi:.4f} s"
                                  + (" (samples separated)" if early else ""))
                self.rejected[self.inc] = mi            # the displaced incumbent keeps its paired median as estimate
                self.inc, self.inc_cost, self.inc_hist = t["plan"], t["C"][-1], list(t["C"])
                self.rejected.pop(t["plan"], None)
                self.losses = 0
            else:
                ev["decision"] = (f"rejected {plan_str(t['plan'])}: median {mc:.4f} s of {len(t['C'])} calls against "
                                  f"incumbent {plan_str(self.inc)} median {mi:.4f} s" + (" (samples separated)" if early else ""))
                self.rejected[t["plan"]] = mc
            self.events.append(ev)
            return
        opened = False
        if plan == self.inc:
            self.inc_cost = cost
            self.inc_hist = (self.inc_hist + [cost])[-64:]
        alts = [(self.estimate(p), i, p) for i, p in enumerate(self.plans()) if p != self.inc]
        alts = [e for e in alts if e[0] is not None]
        if alts and len(self.inc_hist) >= 3:                    # switch back: v22 on the median of the incumbent's
            est, _, alt = min(alts)                             # last V22_HIST calls; it only opens a paired trial
            if self.recent_med() >= (1.0 + self.margin(self.inc, alt)) * est:
                self.losses += 1
            else:
                self.losses = 0
            ev["best_alternative"] = [plan_str(alt), round(est, 6), self.losses]
            if self.losses >= self.c["ALL_OFF_LOSSES"]:
                self.losses = 0
                if self.can_trial(alt):
                    self.rejected.pop(alt, None)
                    self.pending = alt
                    opened = True
                    ev["decision"] = f"switch back: paired trial of {plan_str(alt)} next call"
        if (V21_RECHECK and kind == "keep" and self.pending is None and self.trial is None
                and self.calls >= V21_RECHECK_CALL and self.recent_med() is not None):
            imed = self.recent_med()
            near = sorted((v, plan_str(p), p) for p, v in self.rejected.items()
                          if p not in self.rechecked and p != self.inc and p in self.plans() and self.can_trial(p)
                          and v <= (1.0 + V22_RECHECK_MARGIN) * imed)
            if near:
                v, _, p = near[0]
                self.rechecked.add(p)
                self.rejected.pop(p, None)
                self.pending = p
                opened = True
                ev["decision"] = (f"re-check: paired trial of {plan_str(p)} next call (its median {v:.4f} s, incumbent's "
                                  f"recent median {imed:.4f} s)")
        self.keep_streak = (self.keep_streak + 1) if (kind == "keep" and not opened) else 0
        self.events.append(ev)

    def summary(self):
        return {"incumbent": plan_str(self.inc), "incumbent_seconds": self.inc_cost,
                "incumbent_samples_s": list(self.inc_hist),
                "trial_in_progress": plan_str(self.trial["plan"]) if self.trial else None,
                "builders": self.builders,
                "first_pass_contracts": self.p1s, "first_pass_s": dict(self.p1_s), "merge_s": self.g,
                "list_s_per_row": dict(self.l), "exchange_s_per_row": self.x, "tied_fraction": self.f,
                "verified": dict(self.verified), "rejected": {plan_str(p): v for p, v in self.rejected.items()},
                "estimates": {plan_str(p): self.estimate(p) for p in self.plans()}, "calls": self.calls,
                "events": list(self.events), "fused_first_pass": self.fused, "constants": dict(self.c),
                "faiss_limited": self.faiss_limited,
                "v22": {"constants": dict(V22_CONSTS), "frozen": self.frozen, "freeze": self.freeze_info,
                        "trials": list(self.trials), "trials_opened": {plan_str(p): n for p, n in self.ntrials.items()},
                        "samples_s": {p: list(v) for p, v in self.hist.items()},
                        "medians_s": {p: _med(v) for p, v in self.hist.items()}}}



def owner_merge(Dl, Il, k, nq, W, RANK, keep_max, dev, dist, tm, sync, cdev):
    """v25 (26 Dec 2026): canonical merge shared by all workers. Worker w owns rows [nq w / W, nq (w+1) / W). It receives
    these rows of every worker's list (one all-to-all; row slices are contiguous, so nothing is packed), merges them, and
    the root receives finished rows only. Ranks hold ascending identifier ranges and every list is in (score, identifier)
    order, so a stable sort on the score of the lists in rank order gives the (score, identifier) order (Theorem 2)."""
    t0 = time.perf_counter()
    if W == 1:
        sync(); tm["gather1"] = tm["merge"] = tm["gather2"] = 0.0
        return Dl[:, :k], Il[:, :k]
    own = [(nq * w // W, nq * (w + 1) // W) for w in range(W)]
    p0, p1 = own[RANK]; mp = p1 - p0
    ins = [(b - a) * k for a, b in own]; outs = [mp * k] * W
    rD = torch.empty(W * mp * k, dtype=torch.float32, device=cdev); rI = torch.empty(W * mp * k, dtype=torch.int64, device=cdev)
    dist.all_to_all_single(rD, Dl.contiguous().view(-1).to(cdev), outs, ins)
    dist.all_to_all_single(rI, Il.contiguous().view(-1).to(cdev), outs, ins)
    sync(); t1 = time.perf_counter(); tm["gather1"] = t1 - t0
    Dc = rD.to(dev).view(W, mp, k).permute(1, 0, 2).reshape(mp, W * k); Ic = rI.to(dev).view(W, mp, k).permute(1, 0, 2).reshape(mp, W * k)
    vals, pos = torch.sort(Dc, dim=1, descending=keep_max, stable=True)
    Dm = vals[:, :k].contiguous(); Im = torch.gather(Ic, 1, pos[:, :k]).contiguous()
    sync(); t2 = time.perf_counter(); tm["merge"] = t2 - t1
    if RANK == 0:
        Do = torch.empty((nq, k), dtype=torch.float32, device=cdev); Io = torch.empty((nq, k), dtype=torch.int64, device=cdev)
        Do[p0:p1] = Dm; Io[p0:p1] = Im
        for g in range(1, W):
            a, b = own[g]
            if b > a:
                dist.recv(Do[a:b], g); dist.recv(Io[a:b], g)
        sync(); tm["gather2"] = time.perf_counter() - t2
        return Do, Io
    if mp:
        dist.send(Dm.to(cdev), 0); dist.send(Im.to(cdev), 0)
    sync(); tm["gather2"] = time.perf_counter() - t2
    return None, None



def main():
    global np, torch, dist, faiss, il2_lists, LOCAL
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--metric", choices=["ip", "l2"], required=True)
    ap.add_argument("--role", choices=list(ROLE), required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n", type=int, help="Prefix length of the base matrix")
    ap.add_argument("--nq", type=int, default=10000)
    ap.add_argument("--ks", default="10,100,1000")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--warm", type=int, help="Untimed calls including the first")
    ap.add_argument("--tile-split", default="", help="Positive comma-separated shard weights for tiled roles")
    ap.add_argument("--two-pass", action="store_true", help="Use the older tie path in compatibility order")
    ap.add_argument("--validate-only", action="store_true", help="Check input shapes on CPU without running a search")
    a = ap.parse_args()
    import numpy as np
    role = a.role
    a.role = ROLE[role]
    l2 = a.metric == "l2"
    a.warm = a.warm if a.warm is not None else (16 if role == "compat" else 8)
    a.xport = "nccl"
    a.oldref = a.oldb = a.ref_b = a.ref_single = a.btag = ""
    a.tie_skip = a.tie_chunk = a.l2_emu = a.qchunk = 0
    a.tie_budget = None
    a.bdir = str(a.out/"answers")
    a.refdir = str(a.out/"shards")
    a.save_ref = a.role == "ref"
    target = a.out/(role+".json")
    path = a.base
    m, q = matrix(path), matrix(a.queries)
    a.n = len(m) if a.n is None else a.n
    ks = [int(k) for k in a.ks.split(",")]
    if not 1 <= a.n <= len(m) or not 1 <= a.nq <= len(q) or m.shape[1] != q.shape[1]:
        ap.error("Check --n, --nq and the dimensions of both matrices")
    if not ks or not 1 <= min(ks) <= max(ks) <= min(1024, a.n//W) or len(ks)!=len(set(ks)):
        ap.error("Use distinct K from 1 to 1024 that fit on all workers")
    if a.reps < 1 or a.warm < 1 or (role == "direct" and W != 1):
        ap.error("Use positive counts. The direct reference uses one process")
    if l2 and (m.shape[1]>128 or m.dtype != np.uint8 or q.dtype != np.uint8):
        ap.error("Distributed L2 uses byte matrices of dimension at most 128")
    if a.two_pass and role != "compat":
        ap.error("--two-pass is a compatibility ablation")
    if a.validate_only:
        print(role, a.metric, a.n, a.nq, m.shape[1], ks)
        return
    if not __debug__:
        ap.error("Run with Python assertions enabled")
    if target.exists():
        ap.error("Choose a new output directory for another trial")
    if role == "compat" and not all((Path(a.bdir)/f"faissb_k{k}.npz").is_file() for k in ks):
        ap.error("Run --role matched on the same inputs in this output directory first")
    os.environ["SPICA_FAISS"] = "require"
    os.environ.setdefault("TRITON_CACHE_DIR", str(a.out.resolve()/".triton"/str(RANK)))
    if role in ("canonical", "compat"):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        os.environ.update(ANCHORK_IL2="off", ANCHORK_ROUTE_TRIALS="off", ANCHORK_VERDICTS="off")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible:
        devices = visible.split(",")
        if LOCAL >= len(devices):
            ap.error("Expose one allocated GPU per local process")
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(devices[LOCAL:] + devices[:LOCAL])
        LOCAL = 0
    import torch
    import torch.distributed as dist
    import faiss
    import il2_lists
    if faiss.__version__ != "1.8.0" or not hasattr(faiss, "GpuDistanceParams"):
        ap.error("This experiment requires GPU FAISS 1.8.0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_device(LOCAL)
    dev = torch.device("cuda", LOCAL)
    if W > 1:
        dist.init_process_group("nccl", timeout=timedelta(seconds=7200), device_id=dev)
    host = RANK // int(os.environ.get("LOCAL_WORLD_SIZE", W))
    hosts = [i // int(os.environ.get("LOCAL_WORLD_SIZE", W)) for i in range(W)]
    other = [g != host for g in hosts]
    tiled_ref = legacy_b = legacy_f = False
    PL15 = role == "compat" and W > 1 and not a.two_pass
    a.out.mkdir(parents=True, exist_ok=True)
    log(role, a.metric, a.n, a.nq, W, torch.cuda.get_device_name(LOCAL))

    def barrier():
        if W > 1:
            dist.barrier()
        torch.cuda.synchronize(dev)

    def gather_obj(o):
        if W == 1:
            return [o]
        out = [None] * W
        dist.all_gather_object(out, o)
        return out

    CDEV = torch.device("cpu") if a.xport == "gloo" else dev      # device of the tensors handed to the transport

    def rmax(v):                                   # max over ranks of a float (every rank gets it)
        if W == 1:
            return v
        t = torch.tensor([v], dtype=torch.float64, device=CDEV)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return float(t.item())

    def rmin_int(v):
        if W == 1:
            return int(v)
        t = torch.tensor([int(v)], dtype=torch.int64, device=CDEV)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        return int(t.item())

    OKT = torch.zeros(1, dtype=torch.int64, device=CDEV)          # v17: preallocated (usable when memory is short)

    def ok_all(ok):
        """v17: 1 if every rank's ok is 1 (a collective; also the barrier before an exchange)"""
        OKT.fill_(int(ok))
        if W > 1:
            dist.all_reduce(OKT, op=dist.ReduceOp.MIN)
        return bool(int(OKT.item()))

    Q = read_rows(a.queries, 0, a.nq)
    nq, d = Q.shape
    Qd = torch.from_numpy(Q).to(dev)
    TR, TC = tile_cols_for(d, dev)
    nT = -(-a.n // TC)
    qn = None
    if l2:
        assert np.array_equal(Q, np.round(Q)) and Q.min() >= 0 and Q.max() <= 255
        qn_host = (Q.astype(np.float64) ** 2).sum(1)
        assert qn_host.max() < 2 ** 24
        qn = torch.from_numpy(qn_host.astype(np.float32)).to(dev)
    if nT < W:
        raise ValueError("Use at least one full reference tile per GPU")
    tfmod = None
    if role in ("canonical", "compat", "matched"):
        import spica
        mod = spica.load("canonical" if role == "canonical" else "compat")
        if role != "matched":
            tfmod = mod
            if role == "canonical" and l2:
                tfmod.BATCH = int(os.environ.get("V21_BATCH", "2500"))
    RESERVE = int(getattr(tfmod, "RESERVE", RESERVE_DEFAULT)) if tfmod is not None else RESERVE_DEFAULT
    # ---- partition and build
    if a.role in ("ref", "twin"):
        bounds = [a.n * s // W for s in range(W + 1)]
        R0, R1 = bounds[RANK], bounds[RANK + 1]
    elif a.role == "single":
        assert W == 1
        R0, R1 = 0, a.n
        bounds = [0, a.n]
    else:
        tiles = [(nT * g // W, nT * (g + 1) // W) for g in range(W)]
        if a.tile_split:                         # v15: unequal contiguous ranges; every rank keeps at least one tile
            wt = np.array([float(x) for x in a.tile_split.split(",")], dtype=np.float64)
            assert len(wt) == W and (wt > 0).all(), "tile_split needs one positive weight per rank"
            cut = np.round(np.cumsum(wt) / wt.sum() * nT).astype(np.int64)
            cut = [0] + [int(c) for c in cut]
            for g in range(1, W):
                cut[g] = max(cut[g], cut[g - 1] + 1)
            cut[W] = nT
            assert all(cut[g + 1] > cut[g] for g in range(W)), cut
            tiles = [(cut[g], cut[g + 1]) for g in range(W)]
        t_0, t_1 = tiles[RANK]
        nt = t_1 - t_0
        R0, R1 = t_0 * TC, min(a.n, t_1 * TC)
        bounds = [tiles[g][0] * TC for g in range(W)] + [a.n]
    tb = time.time()
    build = {"rows": [R0, R1]}
    sh = None
    Xg = None
    if tiled_ref:                                # tpds_bugfix
        assert not l2, "reft: inner product only"
        Xg = load_rows_to(path, R0, R1, LOCAL)
        res = faiss.StandardGpuResources()
        ix = TiledRef(Xg, res, LOCAL, dev, l2, TR, TC)
        build["reference"] = ("FAISS bfKnn per column tile (each tile alone, the call's own 512-row query tiles) + "
                              "FAISS 1.8.0's incrementIndex + BlockSelectPair (frozen release libtieemu)")
    elif a.role in ("ref", "single"):
        X = read_rows(path, R0, R1)
        res = faiss.StandardGpuResources()
        cfg = faiss.GpuIndexFlatConfig(); cfg.device = LOCAL
        ix = (faiss.GpuIndexFlatL2 if l2 else faiss.GpuIndexFlatIP)(res, d, cfg)
        ix.add(X)
        del X
    elif a.role == "faissb":
        Xg = load_rows_to(path, R0, R1, LOCAL)
        res = faiss.StandardGpuResources()
        if l2:
            for c0 in range(0, len(Xg), 1 << 24):
                xc = Xg[c0:c0 + (1 << 24)]
                assert torch.equal(xc, xc.round()) and float(xc.min()) >= 0 and float(xc.max()) <= 255
            del xc
    else:
        X = read_rows(path, R0, R1)
        build["read_s"] = time.time() - tb
        with torch.cuda.device(LOCAL):
            ix = (tfmod.GpuIndexFlatL2 if l2 else tfmod.GpuIndexFlatIP)(d, [LOCAL])
            ix.add(X)
            for k in ks:
                ix._ready(k + 1 if a.role == "twinb" else k)
            assert ix.mode == "twinflat", f"rank {RANK}: not on the TwinFlat path ({ix.mode})"
            sh = ix._shards[0]
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        build["shard"] = {kk: getattr(sh, kk, None) for kk in ("N", "d", "DP", "tile_cols", "tile_rows", "prec",
                                                               "fma_ok", "col_tail_ok", "tdtr_ok", "emu_ok",
                                                               "lowp_exact", "force_nocopy", "zero_canon")}
        build["shard"]["fp16_copy"] = getattr(sh, "Xlp", None) is not None
        build["shard"]["faiss_replica"] = getattr(sh, "fidx", None) is not None
        build["fallback"] = getattr(ix, "fallback", None)
        build["calibration_ok"] = [c_.get("ok") for c_ in (ix.calibration or [])]
        build["calibration_probe_s"] = [c_.get("probe_seconds") for c_ in (ix.calibration or [])]
        if a.role in ("twinb", "twinc"):
            assert sh.tile_cols == TC and sh.tile_rows == TR, (sh.tile_cols, TC, sh.tile_rows, TR)
    build["build_s"] = time.time() - tb
    build["mem_after_build"] = mem(dev)
    log(f"rows [{R0}, {R1}) built in {build['build_s']:.0f}s; free {build['mem_after_build']['free']/2**30:.1f} GiB"
        + (f"; shard {build['shard']}" if 'shard' in build else ""))
    nq_full = nq - nq % TR                          # rows [nq_full, nq) form FAISS's partial last query tile
    part_ok = True
    if a.role == "twinb" and nq % TR and (not l2 or a.l2_emu or not legacy_b):     # v17: every twinb of the policy
        part_ok = bool(sh.height_ok(nq % TR))       # TwinFlat's own check: that height gives full-tile bits
    use_tdtr = bool(a.role == "twinb" and not l2 and sh.tdtr_usable())
    use_emu = bool(a.role == "twinb" and l2 and sh.emu_usable())
    IL2 = None                                      # v19: integer-L2 list builder (exact int8 keys)
    use_il2 = False
    if a.role == "twinb" and l2 and V19_IL2 and not legacy_b and not PL15:
        IL2 = il2_lists.IntL2(sh.X32, TC)
        use_il2 = bool(IL2.ok and IL2.queries_ok(Qd))
        build["il2"] = {"eligible": use_il2, "block_width": il2_lists.BW, "triton": il2_lists.HAVE_TRITON}
        torch.cuda.synchronize(dev)
    if a.role == "twinb":
        build["tdtr_usable"] = use_tdtr
        build["emu_usable"] = use_emu
    # NCCL cudaMallocs its buffers lazily at the first use of a peer pair; after TwinFlat's search has filled torch's
    # cache that allocation failed (the study), and an explicit p2p warm-up segfaulted (the study). So during
    # the untimed warm calls torch's cache is returned to the driver before every communication (prep_comm); the
    # timed calls run with every channel already open and do not call it.
    info = gather_obj({"rank": RANK, "host": host, "gpu": LOCAL, "build": build,
                       "partial_height_ok": part_ok,
                       "use_tdtr": use_tdtr, "use_emu": use_emu, "use_il2": use_il2})
    # v17: the route policy's builders and contracts, usable on every rank
    G_PART_OK = all(r["partial_height_ok"] for r in info)
    ROUTES = {}
    if a.role == "twinb" and not legacy_b:
        g_tdtr = all(r["use_tdtr"] for r in info)
        g_emu = all(r["use_emu"] for r in info)
        g_il2 = all(r["use_il2"] for r in info)
        fused = bool(not l2 and sh._topk_kernel() == "fused")
        fused = all(gather_obj(fused))
        consts = {kk: getattr(tfmod, kk) for kk in ("ALL_OFF_MARGIN", "ALL_OFF_MARGIN_FUSED", "ALL_OFF_LOSSES",
                                                     "EMU_REPROBE_FACTOR", "DISPATCH_SAMPLES")}
        for k in ks:
            if l2:
                bl = (["faiss"] + (["emu"] if g_emu and k > 1 else []) + (["il2"] if g_il2 and k > 1 else [])
                      + (["faissm"] if V18_FAISSM else []))
                p1s = ["scores"]                                      # A1 ("faiss" = the same keys + local tie order)
            else:
                bl = (["tdtr"] if g_tdtr else []) + ["faiss"] + (["faissm"] if V18_FAISSM else [])
                p1s = ["faiss", "scores"]
            ROUTES[k] = Route(k, nq, bl, p1s, fused, consts)
    out = None
    if RANK == 0:
        out = {"role": role, "metric": a.metric, "n": a.n, "d": d, "nq": nq,
               "world": W, "bounds": bounds, "tile_rows": TR, "tile_cols": TC, "tiles": nT,
               "ks": ks, "ranks": info, "cells": [], "one_scan": PL15, "torch": torch.__version__,
               "cuda": torch.version.cuda, "faiss": faiss.__version__, "gpu": torch.cuda.get_device_name(LOCAL),
               "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        if role == "canonical" and l2:
            out["batch"] = tfmod.BATCH
        if a.role in ("faissb", "twinb", "twinc"):
            out["tiles_per_rank"] = tiles
            out["tile_split"] = a.tile_split
    keep_max = not l2

    # ---- helpers: GPU-staged point-to-point
    WARMPHASE = [True]

    def prep_comm():
        if WARMPHASE[0]:
            torch.cuda.synchronize(dev)
            torch.cuda.empty_cache()

    def send_t(t, dst):
        dist.send(t.contiguous().to(CDEV), dst)

    def recv_t(shape, dtype, src):
        t = torch.empty(shape, dtype=dtype, device=CDEV)
        dist.recv(t, src)
        return t

    def cmp_file(D, I, f):
        if not f or not os.path.exists(f):
            return None
        z = np.load(f)
        Dr, Ir = z["D"], z["I"]
        n_ = min(len(Dr), len(D))
        idn = same_rows(D[:n_], I[:n_], Dr[:n_], Ir[:n_])
        return {"file": f, "rows": int(n_), "byte_identical": int(idn.sum()),
                "same_D_bits": int((D[:n_].view(np.int32) == Dr[:n_].view(np.int32)).all(1).sum())}

    def twin_state():
        """tpds_bugfix: this rank's TwinFlat state after a cell (delegation paths, TieEmu / TDTR choices, FAISS
        out-of-memory counters of the v7 fix)"""
        ls = dict(getattr(ix, "last_stats", {}) or {})
        o = {"rank": RANK, "rows_by_path": ls.get("rows_by_path"), "faiss_rows_by_reason": ls.get("faiss_rows_by_reason"),
             "emulated_rows": ls.get("emulated_rows"), "emu_faiss_rows": ls.get("emu_faiss_rows"),
             "tie_rows": ls.get("tie_rows"), "delegated_rows": ls.get("delegated_rows"),
             "tie_order_last_call": ls.get("tie_order"), "nonexact_rows_last_call": ls.get("nonexact_rows")}
        if sh is not None:
            o.update(emu_choice={str(kk): v for kk, v in sh.emu_choice.items()},
                     emu_verified={str(kk): v for kk, v in sh.emu_verified.items()},
                     tdtr_choice={str(kk): v for kk, v in sh.tdtr_choice.items()},
                     emu_usable=bool(sh.emu_usable()) if hasattr(sh, "emu_usable") else None,
                     faiss_oom=dict(getattr(sh, "faiss_oom", None) or {}))
            l2m = sys.modules.get(tfmod.__name__ + ".l2")
            o["tieemu_l2_loaded"] = bool(l2m is not None and getattr(l2m, "_TIEEMU_L2", None) is not None)
        if tfmod is not None:
            o["engine_tie_order_now"] = tfmod.TIE_ORDER
        if sh is not None:                                  # v20: the engine's own il2 (never used by this harness)
            e2 = getattr(sh, "_il2", None)
            o["engine_il2"] = {"setting": getattr(tfmod, "IL2", None), "built": bool(e2 not in (None, False)),
                               "why": getattr(sh, "_il2_why", None),
                               "choice": {str(kk): v for kk, v in (getattr(sh, "il2_choice", None) or {}).items()},
                               "all_state": {str(kk): v for kk, v in (getattr(sh, "il2_all_state", None) or {}).items()}}
            if o["engine_il2"]["built"]:
                print(f"[{RANK}] ENGINE IL2 BUILT (the engine's own il2 object exists; setting "
                      f"{o['engine_il2']['setting']}): not the v20 design unless V20_ENGINE_IL2 was set", flush=True)
            if hasattr(tfmod, "props_stats"):
                o["props_stats"] = list(tfmod.props_stats())
            if hasattr(tfmod, "FREE_QUERIES"):
                o["free_queries"] = int(tfmod.FREE_QUERIES[0])
        return o

    # ================================================================ contract (a): ref / twin
    def fresh():
        """before every call, outside the timed region: return torch's cache to the driver, so each call starts from
        the state of the first one (TwinFlat sizes its batches from the driver's free memory; with the cache of the
        previous call still held, batches of the 5-GPU Deep1B twin hit OutOfMemory and were split / sent to FAISS,
        the study: 2.3 s first call, 10 s after)"""
        if tfmod is not None and (V26_FRESH or a.role in ("ref", "twin")):
            torch.cuda.synchronize(dev)
            torch.cuda.empty_cache()

    def call_a(k):
        fresh()
        barrier()
        t0 = time.perf_counter()
        D, I = ix.search(Q, k)
        I = np.where(I >= 0, I + R0, I)
        torch.cuda.synchronize(dev)
        t_local = time.perf_counter() - t0
        rec = {"t_local": t_local}
        prep_comm()
        if RANK != 0:
            ts = time.perf_counter()
            send_t(torch.from_numpy(np.ascontiguousarray(D, dtype=np.float32)).to(dev), 0)
            send_t(torch.from_numpy(np.ascontiguousarray(I, dtype=np.int64)).to(dev), 0)
            torch.cuda.synchronize(dev)
            send_t(torch.tensor([t_local, time.perf_counter() - ts], dtype=torch.float64, device=dev), 0)
            return None, rec
        tw = time.perf_counter()
        Dall = np.empty((W, nq, k), np.float32); Iall = np.empty((W, nq, k), np.int64)
        Dall[0], Iall[0] = D, I
        tl = {0: t_local}
        for r in range(1, W):
            Dall[r] = recv_t((nq, k), torch.float32, r).cpu().numpy()
            Iall[r] = recv_t((nq, k), torch.int64, r).cpu().numpy()
            tl[r] = float(recv_t((2,), torch.float64, r)[0].item())
        t_wait = time.perf_counter() - tw
        tm = time.perf_counter()
        Dm, Im = faiss.merge_knn_results(Dall, Iall, keep_max=keep_max)
        t_merge = time.perf_counter() - tm
        t_total = time.perf_counter() - t0
        rec.update(t_wait=t_wait, t_merge=t_merge, t_total=t_total, t_local_rank=tl,
                   t_comm=t_total - max(tl.values()) - t_merge)
        return (Dm, Im, Dall, Iall), rec

    # ================================================================ contract (b): FAISS's per-tile lists
    def lists_faiss(qrows, k, rs_=None, tiles_=None):
        """FAISS's BlockSelect lists of this rank's tiles for the query rows qrows (sorted global row ids, cuda
        long), TILE-MAJOR (nt, m, k): keys (IP: D; L2: -(D - |q|^2), exact for integer data) and tile-relative ids.
        Rows of full query tiles go in calls padded with zero rows to whole 512-row tiles; rows of the partial last
        query tile in one call with exactly that tile's rows (the SGEMM shapes of FAISS's own call). bfKnn runs on
        FAISS's stream: every tile writes its own buffer, one synchronisation before any read."""
        m = len(qrows)
        X32 = Xg if Xg is not None else sh.X32
        rs = res if Xg is not None else sh.res
        if rs_ is not None:
            rs = rs_
        fsel = torch.nonzero(qrows < nq_full).flatten()
        psel = torch.nonzero(qrows >= nq_full).flatten()
        mf_ = len(fsel)
        mpad = -(-mf_ // TR) * TR
        direct = (len(psel) == 0 and mpad == m)          # write straight into the output
        TL_ = list(range(nt)) if tiles_ is None else list(tiles_)     # v19: a subset of this rank's tiles
        ntl = len(TL_)
        KT = torch.empty((ntl, m, k), dtype=torch.float32, device=dev)
        IT = torch.empty((ntl, m, k), dtype=torch.int64, device=dev)

        def run(qq, D3, I3):
            torch.cuda.synchronize(dev)
            for jj, j in enumerate(TL_):
                c0 = j * TC
                c1 = min(R1 - R0, (j + 1) * TC)
                bfknn(rs, LOCAL, X32[c0:c1], qq, k, D3[jj], I3[jj], l2)
            torch.cuda.synchronize(dev)
        q_lo, q_hi = (int(qrows[0]), int(qrows[-1]) + 1) if m else (0, 0)
        if m and q_hi - q_lo == m and q_lo % TR == 0 and (q_hi == nq or m % TR == 0):
            # v17: one contiguous range of rows (qrows are sorted and distinct) that starts on a query-tile boundary and ends
            # on one or at nq: one call per tile with exactly these rows, the matched baseline's own call (its query tiles
            # are those of FAISS's single call, the last one partial when the range ends at nq), so the same bytes with no
            # padding, no copies and no second call for the partial query tile (whole mode; every row tied)
            run(Qd[q_lo:q_hi], KT, IT)
            mf_ = 0
            psel = psel[:0]
            tm_fast = True
        else:
            tm_fast = False
        if mf_:
            qq = torch.zeros((mpad, d), dtype=torch.float32, device=dev)
            qq[:mf_] = Qd[qrows[fsel]]
            if direct:
                run(qq, KT, IT)
            else:
                D3 = torch.empty((ntl, mpad, k), dtype=torch.float32, device=dev)
                I3 = torch.empty((ntl, mpad, k), dtype=torch.int64, device=dev)
                run(qq, D3, I3)
                KT[:, :mf_] = D3[:, :mf_]; IT[:, :mf_] = I3[:, :mf_]          # full-tile rows come first (sorted)
                del D3, I3
        if len(psel):
            qq = Qd[nq_full:nq].contiguous()
            D3 = torch.empty((ntl, len(qq), k), dtype=torch.float32, device=dev)
            I3 = torch.empty((ntl, len(qq), k), dtype=torch.int64, device=dev)
            run(qq, D3, I3)
            pick = qrows[psel] - nq_full
            KT[:, mf_:] = D3[:, pick]; IT[:, mf_:] = I3[:, pick]
            del D3, I3
        if l2:
            qv = qn[qrows].view(1, -1, 1)
            Kl = KT - qv
            assert bool(torch.equal(Kl + qv, KT)) and bool(torch.equal(KT, KT.round())), "L2 keys"
            KT = -Kl
            del Kl
        FAST_CALLS[0] += int(tm_fast)
        return KT, IT

    FAST_CALLS = [0]                                # v17: lists_faiss calls on the contiguous fast path

    # ---- TieEmu-L2 lists: TieEmuL2.search's tile loop, stopped before its increment and pair pass (harness copy; the
    # engine is unchanged). Keys and ids as lists_faiss returns them: tile-major, -g, tile-relative ids.
    def emu_l2_on(k):
        """v16 code path (--l2_emu) only"""
        if not (a.l2_emu and l2 and a.role == "twinb" and sh.emu_usable()):
            return False
        key = tfmod._emu_bucket(k)
        if a.l2_emu == 2:
            # v17 comment fix: forced. The engine's probe had timed FAISS faster on ALL of the call's delegated rows
            # (10,000 rows on every rank of the study, not a small sample), but for the shard's merged top K (one
            # FAISS call that keeps its tile lists internal); this layer needs per-tile lists, which FAISS gives
            # only as one call per tile, and at the 512-row chunk of v16's memory rule those calls were the slower.
            return bool(sh.emu_verified.get(key))
        return sh.emu_choice.get(key) == "emu" and bool(sh.emu_verified.get(key))

    def lists_emu_l2(qrows, k):
        T = sys.modules[tfmod.__name__ + ".l2"]._TIEEMU_L2
        em = sh._emu()
        assert em.n_tiles == nt and em.tile_cols == TC and k > 1, (em.n_tiles, nt, em.tile_cols, TC, k)
        L = T.lib()
        q32 = Qd[qrows].contiguous()
        assert bool(torch.isfinite(q32).all()) and float(q32.abs().max()) <= 6.0e4, "row outside TieEmu-L2's envelope"
        m_all = len(q32)
        KT = torch.empty((nt, m_all, k), dtype=torch.float32, device=dev)
        IT = torch.empty((nt, m_all, k), dtype=torch.int64, device=dev)
        RB = min(m_all, tfmod.EMU_ROWS_PER_PASS)
        S = torch.empty((RB, TC), dtype=torch.float32, device=dev)
        CMN = torch.empty((RB, -(-TC // 32)), dtype=torch.float32, device=dev)
        FLX = torch.full((RB, -(-TC // 32)), -1, dtype=torch.int32, device=dev)
        cnt = torch.zeros((m_all, T.NCNT), dtype=torch.int32, device=dev)
        Xh = em.X16 if (em.exact16 and em.d % 8 == 0) else None
        OK = torch.empty((RB, nt * k), dtype=torch.float32, device=dev)
        OV = torch.empty((RB, nt * k), dtype=torch.int64, device=dev)
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        P = T._p
        for r0 in range(0, m_all, RB):
            r1 = min(m_all, r0 + RB)
            mm = r1 - r0
            qb = q32[r0:r1]
            q16, E = em.bound(qb)
            for t in range(nt):
                c0, c1 = t * TC, min(em.N, (t + 1) * TC)
                nc = c1 - c0
                rag = em.ragged_faiss and t == nt - 1 and nc < TC
                rip = em.ragged_ip(qb, c0, c1) if rag else None
                T.keys16(q16, em.X16[c0:c1], em.xn[c0:c1], S[:mm], CMN[:mm])
                if rag:
                    S[:mm, :nc] = rip
                    S[:mm, :nc] = em.xn[c0:c1][None, :] + (-2.0 * S[:mm, :nc])
                ext = (P(qb), P(em.X32), P(E), P(CMN), CMN.stride(0), P(cnt[r0:r1]), em.d, em.tol_mult,
                       0 if rag else 1, P(Xh), em.DP, P(em.xn))
                F = (P(FLX), FLX.stride(0)) if rag else (None, 0)
                T._check(L.tie2_tile(1, P(S), S.stride(0), nc, c0, ctypes.c_void_p(OK.data_ptr() + t * k * 4),
                                     ctypes.c_void_p(OV.data_ptr() + t * k * 8), nt * k, k, mm, *ext, *F, stream), "tile")
            torch.cuda.synchronize(dev)
            KT[:, r0:r1] = -OK[:mm].view(mm, nt, k).permute(1, 0, 2)
            IT[:, r0:r1] = OV[:mm].view(mm, nt, k).permute(1, 0, 2)
        del S, CMN, FLX, OK, OV
        return KT, IT

    # ---- TDTR lists (IP): tdtr.search with its pair pass intercepted
    def lists_tdtr(qrows, k, strict=False):
        """v17: strict=True raises an out-of-memory error when TDTR leaves rows to the caller (its own out-of-memory
        exit), so the policy halves the chunk; strict=False is v16's handling (FAISS lists for all rows)"""
        T = tfmod._tdtr
        orig = T.pair_pass
        cap = []

        def grab(sh_, OK, OV, k_, TC_, nT_, qb):
            cap.append((OK, OV))
            m_ = len(OK)
            return (torch.empty((m_, k_), dtype=torch.float32, device=dev),
                    torch.empty((m_, k_), dtype=torch.int64, device=dev))
        T.pair_pass = grab
        try:
            _, _, ok, stt = T.search(sh, Qd[qrows].contiguous(), k)
        finally:
            T.pair_pass = orig
        if cap and sum(len(c[0]) for c in cap) == len(qrows):
            KL = torch.cat([c[0] for c in cap]) if len(cap) > 1 else cap[0][0]
            IL = torch.cat([c[1] for c in cap]) if len(cap) > 1 else cap[0][1]
        elif cap:
            KL = torch.cat([c[0] for c in cap]); IL = torch.cat([c[1] for c in cap])
        else:
            KL = torch.empty((0, nt * k), dtype=torch.float32, device=dev)
            IL = torch.empty((0, nt * k), dtype=torch.int64, device=dev)
        cap.clear()
        if KL.shape[0] != len(qrows):               # engine left rows to the caller (out of memory): FAISS lists for all
            print(f"[{RANK}] tdtr left rows to the caller: {KL.shape[0]} of {len(qrows)} lists, k={k}", flush=True)
            del KL, IL
            torch.cuda.empty_cache()
            if strict:
                raise TdtrLeftRows(f"TDTR left rows to the caller ({len(qrows)} rows, k={k})")
            KL = torch.zeros((len(qrows), nt * k), dtype=torch.float32, device=dev)
            IL = torch.zeros((len(qrows), nt * k), dtype=torch.int64, device=dev)
            ok = torch.zeros(len(qrows), dtype=torch.bool, device=dev)
        assert KL.shape == (len(qrows), nt * k), (KL.shape, len(qrows), nt, k)
        return KL, IL, ok, stt

    PAIR = None

    def pair_pass(OK, OV, k, qb):
        nonlocal PAIR
        if PAIR is None:
            if tfmod is not None:
                PAIR = tfmod._tdtr.pair_pass
            else:
                import twinflat  # noqa: F401  (frozen package: libtieemu, verbatim FAISS 1.8.0 pair pass)
                from twinflat import tdtr as _td
                PAIR = _td.pair_pass
        return PAIR(types.SimpleNamespace(X32=torch.zeros((1, d), dtype=torch.float32, device=dev)), OK, OV, k, TC,
                    nT, qb)

    def exchange_pair(KL, IL, qrows, k, tm, tile_major=False):
        """row-partitioned merge of the lists (m, nt k) of rows qrows: owner w gets rows [m w / W, m (w+1) / W);
        returns (D, I) of the owner's rows (cuda) and its row slice  [v16 code paths]"""
        m = len(qrows)
        own = [(m * w // W, m * (w + 1) // W) for w in range(W)]
        tx = time.perf_counter()
        if tile_major:                              # (nt, m, k)
            L3, V3 = KL, IL
        else:                                       # (m, nt k)
            L3 = KL.view(m, nt, k).permute(1, 0, 2)
            V3 = IL.view(m, nt, k).permute(1, 0, 2)
        sendK = torch.cat([L3[:, a_:b_, :].reshape(-1) for a_, b_ in own])
        sendI = torch.cat([V3[:, a_:b_, :].reshape(-1) for a_, b_ in own])
        del L3, V3
        p0, p1 = own[RANK]
        mp = p1 - p0
        in_split = [nt * (b_ - a_) * k for a_, b_ in own]
        out_split = [(tiles[g][1] - tiles[g][0]) * mp * k for g in range(W)]
        recvK = torch.empty(nT * mp * k, dtype=torch.float32, device=dev)
        recvI = torch.empty(nT * mp * k, dtype=torch.int64, device=dev)
        torch.cuda.synchronize(dev)
        tm["pack"] = tm.get("pack", 0.0) + time.perf_counter() - tx
        prep_comm()
        tb_ = time.perf_counter()
        barrier()
        tm["wait"] = tm.get("wait", 0.0) + time.perf_counter() - tb_
        tw = time.perf_counter()
        if W > 1:
            dist.all_to_all_single(recvK, sendK, out_split, in_split)
            dist.all_to_all_single(recvI, sendI, out_split, in_split)
        else:
            recvK.copy_(sendK); recvI.copy_(sendI)
        torch.cuda.synchronize(dev)
        tm["wire"] = tm.get("wire", 0.0) + time.perf_counter() - tw
        del sendK, sendI
        tp = time.perf_counter()
        OK = recvK.view(nT, mp, k).permute(1, 0, 2).reshape(mp, nT * k)
        OV = recvI.view(nT, mp, k).permute(1, 0, 2).reshape(mp, nT * k)
        del recvK, recvI
        rows_p = qrows[p0:p1]
        if mp:
            Db, Ib = pair_pass(OK, OV, k, Qd[rows_p].contiguous())
        else:                                       # fewer rows than workers: this owner has none (empty CUDA grid)
            Db = torch.empty((0, k), dtype=torch.float32, device=dev)
            Ib = torch.empty((0, k), dtype=torch.int64, device=dev)
        if l2:
            Db = qn[rows_p].view(-1, 1) - Db
        torch.cuda.synchronize(dev)
        tm["pair"] = tm.get("pair", 0.0) + time.perf_counter() - tp
        sent_other = sum(nt * (b_ - a_) * k * 12 for w, (a_, b_) in enumerate(own) if other[w])
        sent_same = sum(nt * (b_ - a_) * k * 12 for w, (a_, b_) in enumerate(own) if w != RANK and not other[w])
        tm["bytes_cross_node"] = tm.get("bytes_cross_node", 0) + sent_other
        tm["bytes_same_node"] = tm.get("bytes_same_node", 0) + sent_same
        return Db, Ib, own

    def gather_rows(Db, Ib, own, qrows, Dout, Iout, k):
        """owners -> rank 0: rows qrows[own[w]] of (D, I) into the host arrays Dout / Iout (rank 0)"""
        prep_comm()
        if RANK == 0:
            Dout[qrows[own[0][0]:own[0][1]].cpu().numpy()] = Db.cpu().numpy()
            Iout[qrows[own[0][0]:own[0][1]].cpu().numpy()] = Ib.cpu().numpy()
            for g in range(1, W):
                mg = own[g][1] - own[g][0]
                if mg == 0:
                    continue
                Dg = recv_t((mg, k), torch.float32, g); Ig = recv_t((mg, k), torch.int64, g)
                rr = qrows[own[g][0]:own[g][1]].cpu().numpy()
                Dout[rr] = Dg.cpu().numpy(); Iout[rr] = Ig.cpu().numpy()
        elif own[RANK][1] > own[RANK][0]:
            send_t(Db, 0); send_t(Ib, 0)
            torch.cuda.synchronize(dev)

    # ================================================================ v17 (A3): chunk sizes from live bytes
    CAP = {}                                         # (role, k, builder) -> chunk after an out-of-memory halving
    NT_MAX = max(t1 - t0 for t0, t1 in tiles) if a.role in ("faissb", "twinb", "twinc") else 0
    RB_EMU = int(getattr(tfmod, "EMU_ROWS_PER_PASS", 1024)) if tfmod is not None else 1024

    def live_bytes(b, k):
        """bytes held per chunk row (the largest phase of one chunk) and the builder's fixed bytes"""
        Lr = 12 * NT_MAX * k                          # lists of one row on the rank with the most tiles: fp32 key +
                                                      # int64 id per slot (the same on every rank: the chunk must be)
        Rr = -(-12 * k * nT // W)                     # the owner's receive buffer per chunk row (rows m / W each)
        x = max(2 * Lr + Rr, Lr + 2 * Rr)             # lists + send + receive | lists + receive + owner copy
        fixed = 2 * 12 * k * nT                       # one more owner row (ceil(m / W)) in receive and owner copy
        if b in ("faiss", "faissm"):                  # list build: lists + FAISS's padded outputs or L2 key temporaries,
            return max(x, 2 * Lr), fixed + TR * Lr, None      # + the outputs of the partial query tile's own call
        if b == "il2":                                # v19: lists + the (K+1)-th keys; per tile: S, block maxima,
            Ct = 4 * TC + 4 * (-(-TC // il2_lists.BW)) + 4 * (k + 1) * il2_lists.BW + 32 * (k + 1)
            return max(x, Lr + 4 * NT_MAX + Ct + 4 * W * k), fixed + TR * 12 * k * 4 + TC * d, None
        if b == "tdtr":                               # list build: captured sub-batch lists + their concatenation; TDTR
            return max(x, 2 * Lr), fixed, None        # sizes its own sub-batches from the free memory
        # emulator: all rows' lists + one pass of RB rows: OK / OV, the negated copy, S, CMN, FLX
        RB = RB_EMU
        fixed_l = RB * (12 * NT_MAX * k + 4 * NT_MAX * k + 4 * TC + 8 * (-(-TC // 32)))
        if not G_PART_OK:                             # rows of an unverified partial query tile: FAISS's lists of those
            return x, fixed, (2 * Lr, fixed_l + TR * Lr)      # rows and a copy of the emulator's
        return x, fixed, (Lr, fixed_l)

    def free_eff():
        f = torch.cuda.mem_get_info(dev)[0] + torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
        return rmin_int(f) - RESERVE

    def chunk_rows(b, k, n, role="twinb"):
        """rows per chunk of builder b (identical on every rank)"""
        F = free_eff()
        per, fixed, lp = live_bytes(b, k)
        C = (F - fixed) // per
        if lp is not None:
            C = min(C, (F - lp[1]) // lp[0])
        C = max(1, int(C))
        cap = CAP.get((role, k, b))
        if cap is not None:
            C = min(C, cap)
        C = rmin_int(C)                               # one chunk on every rank (the all-to-all splits depend on it)
        if C >= n:
            return int(n), F, per
        if b in ("faiss", "faissm", "il2") and C >= TR:
            C = C // TR * TR
        elif b == "emu" and C >= RB_EMU:
            C = C // RB_EMU * RB_EMU
        return int(C), F, per

    def halve(b, k, C, role="twinb"):
        if role == "faissb" and C <= TR:            # contiguous, unpadded query rows: below one query tile FAISS's
            raise RuntimeError(f"out of memory at one query tile ({C} rows, k={k})")    # GEMM shape would change
        if b == "faissm" and C > TR:                # v18 r2: one query tile down, not half
            C2 = C - TR
        elif b in ("faiss", "faissm", "il2") and C > TR:
            C2 = max(TR, (C // 2) // TR * TR)
        elif b == "emu" and C > RB_EMU:
            C2 = max(RB_EMU, (C // 2) // RB_EMU * RB_EMU)
        else:
            C2 = max(1, C // 2)
        if C2 >= C:
            raise RuntimeError(f"out of memory at a chunk of {C} rows ({b}, k={k})")
        CAP[(role, k, b)] = C2
        log(f"out of memory: k={k} {role} {b} chunk {C} -> {C2} rows")
        return C2

    def lists_il2(qrows, k):
        """v19: TILE-MAJOR (nt, m, k) keys -(D - |q|^2) and tile-relative ids, as lists_faiss returns them: L'_t from
        exact integer keys; FAISS's own list for every flagged (row, tile) and for tiles narrower than BW (k+1).
        One collective (all-gather of the local top-k keys, same shapes on every rank); an out-of-memory error is
        raised after it, so every rank runs the same collectives."""
        m = len(qrows)
        st = {"il2_flag_pairs": 0, "il2_flag_tiles": 0, "il2_faiss_tile_calls": 0, "il2_faiss_rows": 0}
        KT = IT = S1 = None
        err = None
        top = torch.full((m, k), -3.0e38, dtype=torch.float32, device=dev)
        none_tiles = []
        try:
            KT = torch.empty((nt, m, k), dtype=torch.float32, device=dev)
            IT = torch.empty((nt, m, k), dtype=torch.int64, device=dev)
            S1 = torch.empty((nt, m), dtype=torch.float32, device=dev)
            qp = IL2.prep(Qd[qrows].contiguous())
            G = 32
            for g0 in range(0, nt, G):
                for j in range(g0, min(nt, g0 + G)):
                    r_ = IL2.tile_lists(j, qp, k)
                    if r_ is None:
                        none_tiles.append(j)
                        KT[j].fill_(-3.0e38); IT[j].fill_(-1); S1[j].fill_(-3.0e38)
                        continue
                    KT[j], IT[j], S1[j] = r_[0][:, :k], r_[1][:, :k], r_[0][:, k]
                g1 = min(nt, g0 + G)
                cand = torch.cat([top, KT[g0:g1].permute(1, 0, 2).reshape(m, -1)], 1)
                top = torch.topk(cand, k, dim=1, largest=True, sorted=False).values
                del cand
        except Exception as e:  # noqa: BLE001
            if not is_oom(e):
                raise
            err = e
            KT = IT = S1 = None
            top = torch.full((m, k), -3.0e38, dtype=torch.float32, device=dev)
        if none_tiles and err is None:              # FAISS's lists of the narrow tile (all rows): keys feed T
            Kf, If_ = lists_faiss(qrows, k, tiles_=none_tiles)
            for jj, j in enumerate(none_tiles):
                KT[j], IT[j] = Kf[jj], If_[jj]
            S1[none_tiles] = -3.0e38                # no (k+1)-th key: such a tile is FAISS's list already
            cand = torch.cat([top, Kf.permute(1, 0, 2).reshape(m, -1)], 1)
            top = torch.topk(cand, k, dim=1, largest=True, sorted=False).values
            st["il2_faiss_tile_calls"] += len(none_tiles)
            del Kf, If_, cand
        if W > 1:                                   # the row's global k-th key T (exact: every rank's top k)
            allt = torch.empty((W, m, k), dtype=torch.float32, device=dev)
            dist.all_gather_into_tensor(allt.view(-1), top.reshape(-1).contiguous())
            T = torch.topk(allt.permute(1, 0, 2).reshape(m, -1), k, dim=1).values[:, k - 1]
            del allt
        else:
            T = torch.topk(top, k, dim=1).values[:, k - 1]
        if err is not None:
            raise err
        flagged = {}
        G = 32
        for g0 in range(0, nt, G):                  # the flag of TDTR_PROOF.md (Lemma 5)
            g1 = min(nt, g0 + G)
            Kg = KT[g0:g1]
            ge = Kg[:, :, 1:] >= T.view(1, -1, 1)
            fa = ((Kg[:, :, 1:] == Kg[:, :, :-1]) & ge).any(2)
            fb = (Kg[:, :, k - 1] == S1[g0:g1]) & (S1[g0:g1] >= T.view(1, -1))
            fl = fa | fb
            for jj in torch.nonzero(fl.any(1)).flatten().tolist():
                j = g0 + jj
                if j in none_tiles:
                    continue
                flagged[j] = torch.nonzero(fl[jj]).flatten()
        for j, pos in flagged.items():              # FAISS's own list of a flagged (row, tile): bfKnn on the tile
            Kf, If_ = lists_faiss(qrows[pos], k, tiles_=[j])
            if not bool(torch.equal(Kf[0], KT[j, pos])):
                raise RuntimeError(f"il2: FAISS's keys of tile {j} differ from L' keys (Cor. 4) on "
                                   f"{int((Kf[0] != KT[j, pos]).any(1).sum())} rows")
            KT[j, pos] = Kf[0]
            IT[j, pos] = If_[0]
            st["il2_flag_pairs"] += len(pos)
            st["il2_faiss_rows"] += len(pos)
            st["il2_faiss_tile_calls"] += 1
        st["il2_flag_tiles"] = len(flagged)
        del S1
        return KT, IT, st

    # ================================================================ v17: one chunk of lists, OOM-checked
    def lists_for(b, rows, k, tm):
        """per-tile lists of builder b for rows (sorted global ids): (KL, IL, tile_major). Rows a builder must not take
        (an unverified partial query tile; rows TDTR does not answer) get FAISS's lists."""
        m = len(rows)
        if b == "il2":
            KL, IL, st = lists_il2(rows, k)
            for kk_, v_ in st.items():
                tm[kk_] = tm.get(kk_, 0) + v_
            tm["rows_il2_lists"] = tm.get("rows_il2_lists", 0) + m
            return KL, IL, True
        if b == "faissm":                           # v18: the matched baseline's calls (r2: the engine's FAISS
            KL, IL = lists_faiss(rows, k)           # resources; a second StandardGpuResources cost memory, the study)
            tm["rows_faissm_lists"] = tm.get("rows_faissm_lists", 0) + m
            return KL, IL, True
        if b == "faiss":
            KL, IL = lists_faiss(rows, k)
            tm["rows_faiss_lists"] = tm.get("rows_faiss_lists", 0) + m
            return KL, IL, True
        allm = torch.ones(m, dtype=torch.bool, device=dev) if part_ok else rows < nq_full
        if b == "emu":
            full = torch.nonzero(allm).flatten()
            rest = torch.nonzero(~allm).flatten()
            if len(rest) == 0:
                KL, IL = lists_emu_l2(rows, k)
            else:
                KL = torch.empty((nt, m, k), dtype=torch.float32, device=dev)
                IL = torch.empty((nt, m, k), dtype=torch.int64, device=dev)
                if len(full):
                    Ke, Ie = lists_emu_l2(rows[full], k)
                    KL[:, full] = Ke; IL[:, full] = Ie
                    del Ke, Ie
                Ke, Ie = lists_faiss(rows[rest], k)
                KL[:, rest] = Ke; IL[:, rest] = Ie
                del Ke, Ie
            tm["rows_emu_lists"] = tm.get("rows_emu_lists", 0) + int(len(full))
            tm["rows_faiss_lists"] = tm.get("rows_faiss_lists", 0) + int(len(rest))
            return KL, IL, True
        # tdtr
        it = torch.nonzero(allm).flatten()
        okm = torch.zeros(m, dtype=torch.bool, device=dev)
        if len(it) == m:
            KL, IL, okt, stt = lists_tdtr(rows, k, strict=True)
            okm = okt
        else:
            KL = torch.empty((m, nt * k), dtype=torch.float32, device=dev)
            IL = torch.empty((m, nt * k), dtype=torch.int64, device=dev)
            stt = {}
            if len(it):
                Kt, It_, okt, stt = lists_tdtr(rows[it], k, strict=True)
                KL[it], IL[it] = Kt, It_
                okm[it] = okt
                del Kt, It_
        if stt:
            tm.setdefault("tdtr_stats", []).append({kk: v for kk, v in stt.items() if isinstance(v, (int, float))})
        tm["rows_tdtr_ok"] = tm.get("rows_tdtr_ok", 0) + int(okm.sum())
        fl = torch.nonzero(~okm).flatten()
        if len(fl):
            Kf, If_ = lists_faiss(rows[fl], k)
            KL[fl] = Kf.permute(1, 0, 2).reshape(len(fl), nt * k)
            IL[fl] = If_.permute(1, 0, 2).reshape(len(fl), nt * k)
            tm["rows_faiss_lists"] = tm.get("rows_faiss_lists", 0) + int(len(fl))
            del Kf, If_
        return KL, IL, False

    def tied_at_owner(Db, OK, k):
        """whole mode: owner rows whose K + 1 best keys are not pairwise distinct, from the merged top K (keys, best
        first) and the slots: equal keys inside the top K, or more slots at or above the K-th key than K (the first
        pass's test; a (K+1)-th key held only beyond a tile's own top K is not seen: a lower bound)"""
        if len(Db) == 0:
            return 0
        adj = (Db[:, 1:] == Db[:, :-1]).any(1) if k > 1 else torch.zeros(len(Db), dtype=torch.bool, device=dev)
        kth = Db[:, -1]
        cnt = torch.empty(len(Db), dtype=torch.int64, device=dev)
        step = max(1, (256 << 20) // max(1, OK.shape[1]))
        for r0 in range(0, len(Db), step):
            cnt[r0:r0 + step] = (OK[r0:r0 + step] >= kth[r0:r0 + step, None]).sum(1)
        return int((adj | (cnt > k)).sum())

    def exchange17(KL, IL, qrows, k, tm, tile_major, ok, want_tie=False, count=True):
        """exchange_pair with collective out-of-memory checks: None if any rank failed (lists, buffers, owner copy or
        pair pass), else (D, I, own, tied rows at this owner (want_tie))"""
        m = len(qrows)
        own = [(m * w // W, m * (w + 1) // W) for w in range(W)]
        p0, p1 = own[RANK]
        mp = p1 - p0
        tx = time.perf_counter()
        sendK = sendI = recvK = recvI = None
        if ok:
            try:
                if tile_major:                      # (nt, m, k)
                    L3, V3 = KL, IL
                else:                               # (m, nt k)
                    L3 = KL.view(m, nt, k).permute(1, 0, 2)
                    V3 = IL.view(m, nt, k).permute(1, 0, 2)
                sendK = torch.cat([L3[:, a_:b_, :].reshape(-1) for a_, b_ in own])
                sendI = torch.cat([V3[:, a_:b_, :].reshape(-1) for a_, b_ in own])
                del L3, V3
                recvK = torch.empty(nT * mp * k, dtype=torch.float32, device=dev)
                recvI = torch.empty(nT * mp * k, dtype=torch.int64, device=dev)
                torch.cuda.synchronize(dev)
            except Exception as e:  # noqa: BLE001
                if not is_oom(e):
                    raise
                ok = 0
                sendK = sendI = recvK = recvI = None
        tm["pack"] = tm.get("pack", 0.0) + time.perf_counter() - tx
        prep_comm()
        tb_ = time.perf_counter()
        allok = ok_all(ok)                          # the barrier before the exchange
        tm["wait"] = tm.get("wait", 0.0) + time.perf_counter() - tb_
        if not allok:
            del sendK, sendI, recvK, recvI
            torch.cuda.empty_cache()
            return None
        in_split = [nt * (b_ - a_) * k for a_, b_ in own]
        out_split = [(tiles[g][1] - tiles[g][0]) * mp * k for g in range(W)]
        tw = time.perf_counter()
        if W > 1:
            dist.all_to_all_single(recvK, sendK, out_split, in_split)
            dist.all_to_all_single(recvI, sendI, out_split, in_split)
        else:
            recvK.copy_(sendK); recvI.copy_(sendI)
        torch.cuda.synchronize(dev)
        tm["wire"] = tm.get("wire", 0.0) + time.perf_counter() - tw
        del sendK, sendI
        tp = time.perf_counter()
        ok, Db, Ib, tied = 1, None, None, 0
        try:
            OK = recvK.view(nT, mp, k).permute(1, 0, 2).reshape(mp, nT * k)
            OV = recvI.view(nT, mp, k).permute(1, 0, 2).reshape(mp, nT * k)
            del recvK, recvI
            rows_p = qrows[p0:p1]
            if mp:
                Db, Ib = pair_pass(OK, OV, k, Qd[rows_p].contiguous())
                if want_tie:
                    tied = tied_at_owner(Db, OK, k)
            else:                                   # fewer rows than workers: this owner has none (empty CUDA grid)
                Db = torch.empty((0, k), dtype=torch.float32, device=dev)
                Ib = torch.empty((0, k), dtype=torch.int64, device=dev)
            del OK, OV
            if l2:
                Db = qn[rows_p].view(-1, 1) - Db
            torch.cuda.synchronize(dev)
        except Exception as e:  # noqa: BLE001
            if not is_oom(e):
                raise
            ok, Db, Ib = 0, None, None
            recvK = recvI = OK = OV = None
            torch.cuda.empty_cache()
        tm["pair"] = tm.get("pair", 0.0) + time.perf_counter() - tp
        tg = time.perf_counter()
        allok = ok_all(ok)                          # before the gather (counted with it)
        tm["gather2"] = tm.get("gather2", 0.0) + time.perf_counter() - tg
        if not allok:
            del Db, Ib
            torch.cuda.empty_cache()
            return None
        if count:
            sent_other = sum(nt * (b_ - a_) * k * 12 for w, (a_, b_) in enumerate(own) if other[w])
            sent_same = sum(nt * (b_ - a_) * k * 12 for w, (a_, b_) in enumerate(own) if w != RANK and not other[w])
            tm["bytes_cross_node"] = tm.get("bytes_cross_node", 0) + sent_other
            tm["bytes_same_node"] = tm.get("bytes_same_node", 0) + sent_same
        return Db, Ib, own, tied

    def chunk_lists(b, rows, k, tm):
        """lists of one chunk (try): (KL, IL, tile_major, ok)"""
        tl = time.perf_counter()
        try:
            KL, IL, tmaj = lists_for(b, rows, k, tm)
            torch.cuda.synchronize(dev)
            ok = 1
        except Exception as e:  # noqa: BLE001
            if not is_oom(e):
                raise
            KL = IL = None
            tmaj, ok = True, 0
            torch.cuda.empty_cache()
        tm["lists"] = tm.get("lists", 0.0) + time.perf_counter() - tl
        return KL, IL, tmaj, ok

    def run_rows(b, rows_all, k, tm, Dout, Iout, want_tie, role="twinb"):
        """every row of rows_all through builder b in chunks (A3): lists -> exchange -> pair pass -> gather to rank 0;
        an out-of-memory error on any rank halves the chunk and repeats it. Returns tied rows at this owner."""
        n = len(rows_all)
        C, F, per = chunk_rows(b, k, n, role)
        tm["chunk"] = C
        tm["chunk_free_bytes"] = int(F)
        tm["chunk_bytes_per_row"] = int(per)
        tied = 0
        c0 = 0
        while c0 < n:
            rows = rows_all[c0:c0 + C]
            KL, IL, tmaj, ok = chunk_lists(b, rows, k, tm)
            r = exchange17(KL, IL, rows, k, tm, tmaj, ok, want_tie=want_tie)
            del KL, IL
            if r is None:
                C = halve(b, k, C, role)
                tm["oom_halvings"] = tm.get("oom_halvings", 0) + 1
                tm["chunk"] = C
                continue
            Db, Ib, own, t_ = r
            tied += t_
            tg2 = time.perf_counter()
            gather_rows(Db, Ib, own, rows, Dout, Iout, k)
            tm["gather2"] = tm.get("gather2", 0.0) + time.perf_counter() - tg2
            del Db, Ib
            if b in ("faissm", "il2"):              # v18 r2 (timed): torch's cache back to the driver after each chunk,
                tf_ = time.perf_counter()           # so FAISS's own allocations in the next chunk's list build find it
                torch.cuda.synchronize(dev)         # (the study: first timed call ran out of memory at 3,584 rows)
                torch.cuda.empty_cache()
                tm["faissm_release"] = tm.get("faissm_release", 0.0) + time.perf_counter() - tf_
            c0 += len(rows)
            tm["chunks"] = tm.get("chunks", 0) + 1
        return tied

    def probe_builder(b, tie_rows, k, Dout, Iout):
        """A2: one chunk of builder b's own geometry, once untimed and once timed, merged, gathered to rank 0 and
        compared there byte for byte with the incumbent's rows of this call: (lists seconds, rows, equal)"""
        tmp = {}
        n = len(tie_rows)
        C, _, _ = chunk_rows(b, k, n)
        while True:
            P = tie_rows[:C]
            KL, IL, tmaj, ok = chunk_lists(b, P, k, tmp)              # warm-up (Triton autotuning, allocations)
            del KL, IL
            if not ok_all(ok):
                C = halve(b, k, C); continue
            torch.cuda.synchronize(dev)
            tl = time.perf_counter()
            tq = {}
            KL, IL, tmaj, ok = chunk_lists(b, P, k, tq)
            t_lists = time.perf_counter() - tl
            r = exchange17(KL, IL, P, k, tmp, tmaj, ok, want_tie=False, count=False)
            del KL, IL
            if r is None:
                C = halve(b, k, C); continue
            break
        Db, Ib, own, _ = r
        m = len(P)
        Dp = np.empty((m, k), np.float32) if RANK == 0 else None
        Ip = np.empty((m, k), np.int64) if RANK == 0 else None
        gather_rows(Db, Ib, own, torch.arange(m, device=dev), Dp, Ip, k)
        del Db, Ib
        equal = 1
        if RANK == 0:
            Pn = P.cpu().numpy()
            same = same_rows(Dp, Ip, Dout[Pn], Iout[Pn])
            equal = int(same.all())
            if not equal:
                log(f"PROBE MISMATCH k={k} builder {b}: {int((~same).sum())} of {m} merged rows differ from the "
                    f"incumbent's; {b} not used for this k")
        return t_lists, m, equal, tq

    # ================================================================ contract (b): FAISS's lists (faissb)
    def call_faissb(k):
        tm = {}
        barrier()
        tc = time.perf_counter()
        Dout = np.empty((nq, k), np.float32) if RANK == 0 else None
        Iout = np.empty((nq, k), np.int64) if RANK == 0 else None
        if legacy_f:                                # v16 code path (--qchunk)
            qc = a.qchunk
            qc = rmin_int(qc)
        else:                                       # v17 (A3): the twinb rule for FAISS lists, contiguous query tiles
            F = free_eff()
            per, fixed, _ = live_bytes("faiss", k)
            qc = max(TR, int((F - fixed) // per) // TR * TR)
            cap = CAP.get(("faissb", k, "faiss"))
            if cap is not None:
                qc = min(qc, cap)
            qc = rmin_int(qc)                       # one chunk on every rank (the all-to-all splits depend on it)
            tm["chunk_free_bytes"] = int(F)
            tm["chunk_bytes_per_row"] = int(per)
        tm["qchunk"] = qc
        q0 = 0
        while q0 < nq:
            q1 = min(nq, q0 + qc)
            rows = torch.arange(q0, q1, device=dev)
            tl = time.perf_counter()
            ok = 1
            try:
                KL = torch.empty((nt, q1 - q0, k), dtype=torch.float32, device=dev)     # tile-major, as tile_x.py
                IL = torch.empty((nt, q1 - q0, k), dtype=torch.int64, device=dev)
                qq = Qd[q0:q1]
                torch.cuda.synchronize(dev)
                for j in range(nt):
                    c0, c1 = j * TC, min(R1 - R0, (j + 1) * TC)
                    bfknn(res, LOCAL, Xg[c0:c1], qq, k, KL[j], IL[j], l2)
                torch.cuda.synchronize(dev)
                if l2:
                    qv = qn[q0:q1].view(1, -1, 1)
                    Kl = KL - qv
                    assert bool(torch.equal(Kl + qv, KL)) and bool(torch.equal(KL, KL.round())), "L2 keys"
                    KL = -Kl
                    del Kl
            except Exception as e:  # noqa: BLE001
                if legacy_f or not is_oom(e):
                    raise
                ok = 0
                KL = IL = None
                torch.cuda.empty_cache()
            tm["tile"] = tm.get("tile", 0.0) + time.perf_counter() - tl
            if legacy_f:
                Db, Ib, own = exchange_pair(KL, IL, rows, k, tm, tile_major=True)
            else:
                r = exchange17(KL, IL, rows, k, tm, True, ok)
                if r is None:                       # out of memory on some rank: halve (whole query tiles), repeat
                    del KL, IL
                    qc = halve("faiss", k, qc, "faissb")
                    tm["oom_halvings"] = tm.get("oom_halvings", 0) + 1
                    tm["qchunk"] = qc
                    continue
                Db, Ib, own, _ = r
            del KL, IL
            tg = time.perf_counter()
            gather_rows(Db, Ib, own, rows, Dout, Iout, k)
            tm["gather"] = tm.get("gather", 0.0) + time.perf_counter() - tg
            q0 = q1
        tm["total"] = time.perf_counter() - tc
        return Dout, Iout, tm

    # ================================================================ contract (b): TwinFlat's lists (twinb)
    LAST_TIE = {}

    def call_twinb_v16(k):
        """the v16 code path (old flags --tie_skip / --l2_emu / --tie_chunk / --tie_budget), unchanged"""
        tm = {}
        skip = bool(a.tie_skip > 0 and LAST_TIE.get(k, 0) >= a.tie_skip * nq)
        tm["first_pass_skipped"] = int(skip)
        if skip:                                    # nearly every row ties: its first-pass work would be thrown away
            fresh()
            barrier()
            tc = time.perf_counter()
            tm.update(phase1=0.0, gather1=0.0, merge=0.0, phase1_paths=None)
            prep_comm()
            Dout = np.empty((nq, k), np.float32) if RANK == 0 else None
            Iout = np.empty((nq, k), np.int64) if RANK == 0 else None
            tie_rows = torch.arange(nq, device=dev)
            n_tie = nq
            tb_ = time.perf_counter()
        else:
            k1 = k + 1
            fresh()
            barrier()
            tc = time.perf_counter()
            D1, I1 = ix.search(Q, k1)
            torch.cuda.synchronize(dev)
            tm["phase1"] = time.perf_counter() - tc
            ls = dict(getattr(ix, "last_stats", {}) or {})
            tm["phase1_paths"] = ls.get("rows_by_path")
            prep_comm()
            tg = time.perf_counter()
            Dl = torch.from_numpy(np.ascontiguousarray(D1)).to(dev)
            Il = torch.from_numpy(np.ascontiguousarray(I1)).to(dev)
            Il = torch.where(Il >= 0, Il + R0, Il)
            tie_rows = None
            Dout = Iout = None
            if RANK == 0:
                Ds, Is = [Dl], [Il]
                for r in range(1, W):
                    Ds.append(recv_t((nq, k1), torch.float32, r)); Is.append(recv_t((nq, k1), torch.int64, r))
                torch.cuda.synchronize(dev)
                tm["gather1"] = time.perf_counter() - tg
                tmg = time.perf_counter()
                Dc = torch.cat(Ds, 1); Ic = torch.cat(Is, 1)
                vals, pos = torch.sort(Dc, dim=1, descending=keep_max)
                top = vals[:, :k1]
                tie = (top[:, 1:] == top[:, :-1]).any(1)
                Dout = top[:, :k].cpu().numpy().copy()
                Iout = torch.gather(Ic, 1, pos[:, :k]).cpu().numpy().copy()
                tie_rows = torch.nonzero(tie).flatten()
                ntie = torch.tensor([len(tie_rows)], dtype=torch.int64, device=dev)
                torch.cuda.synchronize(dev)
                tm["merge"] = time.perf_counter() - tmg
            else:
                send_t(Dl, 0); send_t(Il, 0)
                torch.cuda.synchronize(dev)
                tm["gather1"] = time.perf_counter() - tg
                ntie = torch.zeros(1, dtype=torch.int64, device=dev)
            prep_comm()
            tb_ = time.perf_counter()
            if W > 1:
                dist.broadcast(ntie, 0)
            n_tie = int(ntie.item())
            if RANK != 0:
                tie_rows = torch.empty(n_tie, dtype=torch.int64, device=dev)
            if W > 1 and n_tie:
                dist.broadcast(tie_rows, 0)
            LAST_TIE[k] = n_tie
        torch.cuda.synchronize(dev)
        tm["bcast"] = time.perf_counter() - tb_
        tm["tie_rows"] = n_tie
        tm["rows_tdtr_ok"] = 0
        tm["rows_faiss_lists"] = 0
        tm["tdtr_stats"] = []
        if n_tie:
            per_row = nt * k * 12 * 4 + nT * k * 12 * 3 // W + 1
            free = torch.cuda.mem_get_info(dev)[0] + torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
            C = rmin_int(max(64, int((0.30 if a.tie_budget is None else a.tie_budget) * free) // per_row))
            if not use_tdtr and n_tie > C:     # FAISS lists: whole 512-row query tiles waste no padded rows
                C = (C // TR) * TR if C >= TR else (TR if C >= TR // 2 else C)
            if a.tie_chunk:
                C = a.tie_chunk
            tm["tie_chunk"] = C
            for c0 in range(0, n_tie, C):
                rows = tie_rows[c0:c0 + C]
                tl = time.perf_counter()
                tmaj = False
                if emu_l2_on(k):
                    tmaj = True
                    full = torch.nonzero(rows < nq_full if not part_ok else torch.ones(len(rows), dtype=torch.bool, device=dev)).flatten()
                    rest = torch.nonzero(rows >= nq_full).flatten() if not part_ok else full[:0]
                    KL = torch.empty((nt, len(rows), k), dtype=torch.float32, device=dev)
                    IL = torch.empty((nt, len(rows), k), dtype=torch.int64, device=dev)
                    if len(full):
                        Ke, Ie = lists_emu_l2(rows[full], k)
                        KL[:, full] = Ke; IL[:, full] = Ie
                        del Ke, Ie
                    if len(rest):
                        Ke, Ie = lists_faiss(rows[rest], k)
                        KL[:, rest] = Ke; IL[:, rest] = Ie
                        del Ke, Ie
                    tm["rows_emu_lists"] = tm.get("rows_emu_lists", 0) + len(full)
                    tm["rows_faiss_lists"] += len(rest)
                elif not use_tdtr:
                    KL, IL = lists_faiss(rows, k)
                    tmaj = True
                    tm["rows_faiss_lists"] += len(rows)
                else:
                    use_t = torch.ones(len(rows), dtype=torch.bool, device=dev) if part_ok else rows < nq_full
                    it = torch.nonzero(use_t).flatten()
                    KL = torch.empty((len(rows), nt * k), dtype=torch.float32, device=dev)
                    IL = torch.empty((len(rows), nt * k), dtype=torch.int64, device=dev)
                    okm = torch.zeros(len(rows), dtype=torch.bool, device=dev)
                    if len(it):
                        Kt, It_, okt, stt = lists_tdtr(rows[it], k)
                        KL[it], IL[it] = Kt, It_
                        okm[it] = okt
                        del Kt, It_
                        tm["tdtr_stats"].append({kk: v for kk, v in stt.items() if isinstance(v, (int, float))})
                    tm["rows_tdtr_ok"] += int(okm.sum())
                    fl = torch.nonzero(~okm).flatten()
                    if len(fl):
                        Kf, If_ = lists_faiss(rows[fl], k)
                        KL[fl] = Kf.permute(1, 0, 2).reshape(len(fl), nt * k)
                        IL[fl] = If_.permute(1, 0, 2).reshape(len(fl), nt * k)
                        tm["rows_faiss_lists"] += len(fl)
                        del Kf, If_
                torch.cuda.synchronize(dev)
                tm["lists"] = tm.get("lists", 0.0) + time.perf_counter() - tl
                Db, Ib, own = exchange_pair(KL, IL, rows, k, tm, tile_major=tmaj)
                del KL, IL
                tg2 = time.perf_counter()
                gather_rows(Db, Ib, own, rows, Dout, Iout, k)
                tm["gather2"] = tm.get("gather2", 0.0) + time.perf_counter() - tg2
        tm["total"] = time.perf_counter() - tc
        return Dout, Iout, tm

    # ---- v17 (A1, A2): the route policy's call
    PLAN_T = torch.zeros(5, dtype=torch.int64, device=CDEV)
    STOP_T = torch.zeros(1, dtype=torch.int64, device=CDEV)      # v22: the end of the warm-up, decided by rank 0
    P1_WARMED = set()
    I64_MIN = -(1 << 62)
    MEAS = ("p1", "g", "lists", "rows_listed", "x", "total", "ntie", "tied_owner", "probe_lists", "probe_rows",
            "probe_equal", "p1_warmup", "probe_total", "faiss_limited", "copy_ok")

    RES_M = [None]
    COPY = {"dropped": False, "bytes": 0, "sum": None, "prec": None}

    def xlp_sum():
        """int64 sum of the copy's 16-bit patterns (chunked): restore check"""
        X = sh.Xlp
        tot = torch.zeros(1, dtype=torch.int64, device=dev)
        step = 1 << 20
        for r0 in range(0, X.shape[0], step):
            tot += X[r0:r0 + step].view(torch.int16).sum(dtype=torch.int64)
        return int(tot.item())

    def copy_drop():
        """v18: release the engine's fp16 copy through its own no-copy mode; returns (seconds, freed bytes, ok)"""
        t0 = time.perf_counter()
        torch.cuda.synchronize(dev)
        COPY["prec"] = (getattr(sh, "lowp_key", None) or ("fp16",))[0]
        COPY["bytes"] = sh.Xlp.numel() * sh.Xlp.element_size() if sh.Xlp is not None else 0
        COPY["sum"] = xlp_sum() if sh.Xlp is not None else None
        a0 = torch.cuda.memory_allocated(dev)
        sh.emu = None                               # TieEmu holds a reference (X16): rebuilt on first use
        sh.force_nocopy = True
        with torch.cuda.device(LOCAL):
            sh.build_lowp(COPY["prec"])
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        freed = a0 - torch.cuda.memory_allocated(dev)
        ok = int(sh.Xlp is None and COPY["bytes"] > 0 and freed >= 0.9 * COPY["bytes"])
        COPY["dropped"] = True
        return time.perf_counter() - t0, freed, ok

    def copy_restore():
        """v18: rebuild the copy (the engine's own build_lowp) and check it equals the released one"""
        t0 = time.perf_counter()
        sh.emu = None
        sh.force_nocopy = False
        with torch.cuda.device(LOCAL):
            sh.build_lowp(COPY["prec"])
        if hasattr(ix, "_canon"):
            ix._canon = None                        # canonical searcher (IP graph) built on the old copy
        torch.cuda.synchronize(dev)
        same = int(sh.Xlp is not None and xlp_sum() == COPY["sum"])
        COPY["dropped"] = False
        return time.perf_counter() - t0, same

    def sync_plan(Rt):
        """rank 0 decides; every rank receives the plan (an all-reduce MAX: the call's first collective, a barrier)"""
        if RANK == 0:
            plan, pb, kind = Rt.decide()
            code = [MODES.index(plan[0]), P1_CODES.index(plan[1]), BUILDERS.index(plan[2]),
                    BUILDERS.index(pb) if pb else -1, KINDS.index(kind)]
            PLAN_T.copy_(torch.tensor(code, dtype=torch.int64))
        else:
            PLAN_T.fill_(I64_MIN)
        if W > 1:
            dist.all_reduce(PLAN_T, op=dist.ReduceOp.MAX)
        c = [int(v) for v in PLAN_T.cpu().tolist()]
        torch.cuda.synchronize(dev)
        plan = (MODES[c[0]], P1_CODES[c[1]], BUILDERS[c[2]])
        return plan, (BUILDERS[c[3]] if c[3] >= 0 else None), KINDS[c[4]]

    def warm_stop(k, done, t0):
        """v22 rule 3: 0 = another warm call, 1 = the policy is settled, 2 = the cap. Rank 0 decides; one all-reduce
        (MAX) tells all ranks, between two calls and outside all timed regions."""
        if RANK == 0:
            Rt = ROUTES[k]
            fl = 1 if (done >= warm and Rt.settled(warm)) else \
                (2 if (done >= V22_WARM_MAX or time.time() - t0 >= V22_WARM_SECONDS) else 0)
            STOP_T.fill_(fl)
        else:
            STOP_T.fill_(I64_MIN)
        if W > 1:
            dist.all_reduce(STOP_T, op=dist.ReduceOp.MAX)
        fl = int(STOP_T.cpu().item())
        torch.cuda.synchronize(dev)
        return fl

    def first_pass(k1, contract):
        """A1: the shard's top-(K+1) under the given TIE_ORDER contract, restored afterwards"""
        prev = tfmod.TIE_ORDER
        tfmod.TIE_ORDER = contract
        try:
            return ix.search(Q, k1)
        finally:
            tfmod.TIE_ORDER = prev

    def gather_meas(vec):
        t = torch.tensor([float(v) for v in vec], dtype=torch.float64, device=CDEV)
        if W == 1:
            return t.view(1, -1).cpu().numpy()
        out = torch.empty(W * len(vec), dtype=torch.float64, device=CDEV)
        dist.all_gather_into_tensor(out, t)
        return out.view(W, len(vec)).cpu().numpy()

    class Comm15:                                     # v23: the four collectives twinflat/plists.py needs
        rank, W = RANK, W

        def allgather(self, t):
            if W == 1:
                return [t]
            o = torch.empty((W,) + tuple(t.shape), dtype=t.dtype, device=dev)
            dist.all_gather_into_tensor(o.view(W * t.shape[0], *t.shape[1:]), t.contiguous())
            return list(o.unbind(0))

        def alltoallv(self, parts):
            if W == 1:
                return parts
            c = torch.tensor([p_.shape[1] for p_ in parts], dtype=torch.int64, device=dev)
            r = torch.empty(W, dtype=torch.int64, device=dev)
            dist.all_to_all_single(r, c)
            rc = r.tolist()
            sb = torch.cat([p_.t() for p_ in parts]).contiguous()
            rb = torch.empty((sum(rc), 4), dtype=torch.int32, device=dev)
            dist.all_to_all_single(rb, sb, rc, [p_.shape[1] for p_ in parts])
            return [rb.t().contiguous()]

        def sum(self, v):
            t = torch.tensor([int(v)], dtype=torch.int64, device=dev)
            if W > 1:
                dist.all_reduce(t)
            return int(t.item())

        def min(self, v):
            return rmin_int(v)

    PL15_BE = {}

    def call_twinb15(k):
        """v23: engine_r15's one scan; the owners' rows are gathered at rank 0 (every rank owns the same number, +-1)"""
        import importlib
        PLm = importlib.import_module(tfmod.__name__ + ".plists")
        tm = {}
        fresh()
        barrier()
        tc = time.perf_counter()
        be = PLm.L2Backend(tfmod, ix, sh, Qd) if l2 else PLm.IPBackend(tfmod, sh, Qd)
        tms = {"sync": bool(int(os.environ.get("R15_SYNC", "0")))}
        prep_comm()
        rows, Dg, Ig, st15 = PLm.search(be, k, Comm15(), tiles, nT, max(1 << 30, tfmod.free_avail(dev) - (2 << 30)), tms)
        torch.cuda.synchronize(dev)
        tm["lists"] = time.perf_counter() - tc
        tg = time.perf_counter()
        Dout = Iout = None
        mx_ = -(-nq // W) + int(st15["batches"])
        pad = torch.full((mx_, 3 * k + 1), -1, dtype=torch.int32, device=dev)
        pad[:len(rows), 0] = rows.to(torch.int32)
        pad[:len(rows), 1:k + 1] = Dg.contiguous().view(torch.int32)
        pad[:len(rows), k + 1:] = Ig.contiguous().view(torch.int32)
        if W > 1:
            box = [torch.empty_like(pad) for _ in range(W)] if RANK == 0 else None
            dist.gather(pad, box, dst=0)
            torch.cuda.synchronize(dev)
        else:
            box = [pad]
        if RANK == 0:
            al = torch.cat(box)
            al = al[al[:, 0] >= 0]
            al = al[torch.argsort(al[:, 0])]
            Dout = al[:, 1:k + 1].contiguous().view(torch.float32).cpu().numpy()
            Iout = al[:, k + 1:].contiguous().view(torch.int64).cpu().numpy()
        tm["gather2"] = time.perf_counter() - tg
        tm["total"] = time.perf_counter() - tc
        tms.pop("sync")
        tm.update(phase1=0.0, gather1=0.0, merge=0.0, bcast=0.0, route="r15/onescan", route_kind="fixed", tie_rows=nq,
                  chunk=int(st15["rows_batch"]), pair=tms.get("pair", 0.0) + tms.get("pair2", 0.0),
                  wire=tms.get("wire", 0.0), tdtr_stats={**{kk: vv for kk, vv in st15.items() if kk != "segments"},
                                                         "time": tms, "segments": st15["segments"]})
        return Dout, Iout, tm

    def call_twinb(k):
        if PL15:
            return call_twinb15(k)
        if legacy_b:
            return call_twinb_v16(k)
        Rt = ROUTES[k]
        tm = {}
        fresh()
        plan, probe_b, kind = sync_plan(Rt)
        mode, p1, b = plan
        tm.update(route=plan_str(plan), route_kind=kind, probe_builder=probe_b)
        copy_ok = 1
        if sh is not None:                          # v18: the copy's state for this call (outside the timed region)
            want_drop = (mode == "whole" and b in ("faissm", "il2") and probe_b in (None, "faiss", "il2"))
            if want_drop and not COPY["dropped"]:
                s_, fr_, copy_ok = copy_drop()
                tm.update(copy_drop_s=s_, copy_freed_bytes=fr_, copy_ok=copy_ok)
                log(f"k={k}: fp16 copy released in {s_:.2f} s, {fr_/2**30:.2f} GiB freed (copy {COPY['bytes']/2**30:.2f} GiB), ok {copy_ok}")
                fresh()
            elif not want_drop and COPY["dropped"]:
                s_, same_ = copy_restore()
                tm.update(copy_restore_s=s_, copy_restored_equal=same_)
                log(f"k={k}: fp16 copy rebuilt in {s_:.2f} s, equal to the released one: {same_}")
                assert same_, "rebuilt fp16 copy differs from the released one"
                fresh()
            tm["lowp_copy_dropped"] = int(COPY["dropped"])
            barrier()
        if mode == "rows" and p1 not in P1_WARMED and kind == "trial":
            tw0 = time.perf_counter()                   # first use of a contract in a trial: one untimed warm-up pass
            first_pass(k + 1, p1)
            torch.cuda.synchronize(dev)
            tm["p1_warmup"] = time.perf_counter() - tw0
            fresh()
            barrier()
        tc = time.perf_counter()
        n_tie = 0
        if mode == "whole":                         # no first pass: every row rebuilt (f measured at the owners)
            tm.update(phase1=0.0, gather1=0.0, merge=0.0, phase1_paths=None)
            prep_comm()
            Dout = np.empty((nq, k), np.float32) if RANK == 0 else None
            Iout = np.empty((nq, k), np.int64) if RANK == 0 else None
            rows_l = torch.arange(nq, device=dev)
            tb_ = time.perf_counter()
        else:
            k1 = k + 1
            D1, I1 = first_pass(k1, p1)
            P1_WARMED.add(p1)
            torch.cuda.synchronize(dev)
            tm["phase1"] = time.perf_counter() - tc
            ls = dict(getattr(ix, "last_stats", {}) or {})
            tm["phase1_paths"] = ls.get("rows_by_path")
            tm["phase1_tie_order"] = ls.get("tie_order")
            tm["phase1_nonexact_rows"] = ls.get("nonexact_rows")
            prep_comm()
            tg = time.perf_counter()
            Dl = torch.from_numpy(np.ascontiguousarray(D1)).to(dev)
            Il = torch.from_numpy(np.ascontiguousarray(I1)).to(dev)
            Il = torch.where(Il >= 0, Il + R0, Il)
            tie_rows = None
            Dout = Iout = None
            if RANK == 0:
                Ds, Is = [Dl], [Il]
                for r in range(1, W):
                    Ds.append(recv_t((nq, k1), torch.float32, r)); Is.append(recv_t((nq, k1), torch.int64, r))
                torch.cuda.synchronize(dev)
                tm["gather1"] = time.perf_counter() - tg
                tmg = time.perf_counter()
                Dc = torch.cat(Ds, 1); Ic = torch.cat(Is, 1)
                vals, pos = torch.sort(Dc, dim=1, descending=keep_max)
                top = vals[:, :k1]
                tie = (top[:, 1:] == top[:, :-1]).any(1)
                Dout = top[:, :k].cpu().numpy().copy()
                Iout = torch.gather(Ic, 1, pos[:, :k]).cpu().numpy().copy()
                tie_rows = torch.nonzero(tie).flatten()
                ntie = torch.tensor([len(tie_rows)], dtype=torch.int64, device=dev)
                torch.cuda.synchronize(dev)
                tm["merge"] = time.perf_counter() - tmg
            else:
                send_t(Dl, 0); send_t(Il, 0)
                torch.cuda.synchronize(dev)
                tm["gather1"] = time.perf_counter() - tg
                ntie = torch.zeros(1, dtype=torch.int64, device=dev)
            prep_comm()
            tb_ = time.perf_counter()
            if W > 1:
                dist.broadcast(ntie, 0)
            n_tie = int(ntie.item())
            if RANK != 0:
                tie_rows = torch.empty(n_tie, dtype=torch.int64, device=dev)
            if W > 1 and n_tie:
                dist.broadcast(tie_rows, 0)
            rows_l = tie_rows
        torch.cuda.synchronize(dev)
        tm["bcast"] = time.perf_counter() - tb_
        tm["tie_rows"] = n_tie if mode == "rows" else nq
        tm["rows_tdtr_ok"] = tm.get("rows_tdtr_ok", 0)
        tm["rows_faiss_lists"] = tm.get("rows_faiss_lists", 0)
        tied_owner = 0
        if len(rows_l):
            tied_owner = run_rows(b, rows_l, k, tm, Dout, Iout, want_tie=(mode == "whole"))
        tm["total"] = time.perf_counter() - tc
        tm["faiss_list_calls_contiguous"] = FAST_CALLS[0]
        # A2 probe: after the incumbent answered every row of this call
        pl = pr = 0.0
        peq = 1
        if probe_b is not None and len(rows_l):
            tp0 = time.perf_counter()
            pl, pr, peq, tq = probe_builder(probe_b, rows_l, k, Dout, Iout)
            tm["probe_total"] = time.perf_counter() - tp0
            tm["probe"] = {"builder": probe_b, "rows": int(pr), "lists_s": pl, "equal_rank0": int(peq),
                           "rows_by_builder": {kk: v for kk, v in tq.items() if kk.startswith("rows_")}}
        x = sum(tm.get(kk, 0.0) for kk in ("pack", "wait", "wire", "pair", "gather2"))
        fl_ = (1 if tm.get("chunk", 0) < len(rows_l) else 0) if (b == "faiss" and len(rows_l)) else -1
        vec = [tm.get("phase1", 0.0), tm.get("gather1", 0.0) + tm.get("merge", 0.0) + tm["bcast"], tm.get("lists", 0.0),
               len(rows_l), x, tm["total"], n_tie, tied_owner, pl, pr, peq, tm.get("p1_warmup", 0.0),
               tm.get("probe_total", 0.0), fl_, copy_ok]
        allm = gather_meas(vec)
        if mode == "whole":
            tm["tie_rows_owner_sum"] = int(allm[:, MEAS.index("tied_owner")].sum())
        if RANK == 0:
            mm = {nm: float(allm[:, i].max()) for i, nm in enumerate(MEAS)}
            mm["tied_owner"] = float(allm[:, MEAS.index("tied_owner")].sum())
            mm["probe_equal"] = float(allm[:, MEAS.index("probe_equal")].min())
            mm["copy_ok"] = float(allm[:, MEAS.index("copy_ok")].min())
            for nm in ("rows_listed", "ntie", "probe_rows"):
                mm[nm] = float(allm[0, MEAS.index(nm)])
            Rt.update(plan, kind, probe_b, mm)
            tm["route_event"] = Rt.events[-1] if Rt.events else None
            tm["route_next_incumbent"] = plan_str(Rt.inc)
        return Dout, Iout, tm

    # ================================================================ v15: canonical arm (twinc)
    def call_twinc(k):
        tm = {}
        fresh()
        barrier()
        tc = time.perf_counter()
        D1, I1 = ix.search(Q, k)
        torch.cuda.synchronize(dev)
        tm["phase1"] = time.perf_counter() - tc
        ls = dict(getattr(ix, "last_stats", {}) or {})
        tm["phase1_paths"] = ls.get("rows_by_path")
        tm["tie_rows"] = ls.get("tie_rows", 0)
        prep_comm()
        tg = time.perf_counter()
        Dl = torch.from_numpy(np.ascontiguousarray(D1)).to(dev)
        Il = torch.from_numpy(np.ascontiguousarray(I1)).to(dev)
        Il = torch.where(Il >= 0, Il + R0, Il)
        Dg, Ig = owner_merge(Dl, Il, k, nq, W, RANK, keep_max, dev, dist, tm, lambda: torch.cuda.synchronize(dev), CDEV)
        Dout = Iout = None
        if RANK == 0:
            Dout = Dg.cpu().numpy().copy(); Iout = Ig.cpu().numpy().copy()
        tm["total"] = time.perf_counter() - tc
        return Dout, Iout, tm

    # ================================================================ single-GPU FAISS (smoke)
    def call_single(k):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        D, I = ix.search(Q, k)
        return D, I, {"total": time.perf_counter() - t0}

    # ================================================================ timed loop
    warm = a.warm if a.warm >= 0 else (8 if a.role in ("twin", "twinb", "twinc") else 1)
    if a.bdir:
        os.makedirs(a.bdir, exist_ok=True)
    if a.refdir and RANK == 0:
        os.makedirs(a.refdir, exist_ok=True)
    NUMK = ("t_local", "t_wait", "t_merge", "t_total", "t_comm", "phase1", "gather1", "merge", "bcast", "lists",
            "pack", "wait", "wire", "pair", "gather2", "gather", "tile", "total", "probe_total", "p1_warmup", "faissm_release")
    KEEP = ("tie_rows", "rows_tdtr_ok", "rows_faiss_lists", "rows_emu_lists", "first_pass_skipped", "tie_chunk", "qchunk",
            "bytes_cross_node", "bytes_same_node", "phase1_paths", "tdtr_stats", "route", "route_kind",
            "probe_builder", "probe", "chunk", "chunks", "chunk_free_bytes", "chunk_bytes_per_row", "oom_halvings",
            "tie_rows_owner_sum", "route_event", "route_next_incumbent", "phase1_tie_order", "phase1_nonexact_rows",
            "faiss_list_calls_contiguous", "rows_faissm_lists", "copy_drop_s", "copy_freed_bytes", "copy_ok",
            "copy_restore_s", "copy_restored_equal", "lowp_copy_dropped", "rows_il2_lists", "il2_flag_pairs",
            "il2_flag_tiles", "il2_faiss_tile_calls", "il2_faiss_rows")
    for k in ks:
        tk0 = time.time()
        WARMPHASE[0] = True
        warm_recs = []
        fz_b = os.path.join(a.bdir, f"faissb_k{k}.npz") if (a.bdir and a.role in ("twinb", "twinc")) else ""
        Zb = None
        if RANK == 0 and fz_b and os.path.exists(fz_b):
            z = np.load(fz_b); Zb = (z["D"], z["I"])
        dyn = bool(a.role == "twinb" and not legacy_b and not PL15 and V22_WARM_MAX > warm)       # v22
        warm_k, warm_reason, tw0_k = warm, "fixed", time.time()
        for wi in range(max(warm, V22_WARM_MAX) if dyn else warm):
            if a.role in ("ref", "twin"):
                call_a(k)
                continue
            elif a.role == "faissb":
                Dw, Iw, recw = call_faissb(k)
            elif a.role == "twinb":
                Dw, Iw, recw = call_twinb(k)
            elif a.role == "twinc":
                Dw, Iw, recw = call_twinc(k)
            else:
                Dw, Iw, recw = call_single(k)
            if RANK == 0:                           # v17: every warm call recorded and byte-compared with faissb
                wr = {kk: v for kk, v in recw.items() if kk in NUMK or kk in KEEP}
                if Zb is not None:
                    wr["vs_faissb"] = int(same_rows(Dw, Iw, Zb[0], Zb[1]).sum())
                warm_recs.append(wr)
                log(f"k={k} warm {wi}: {recw.get('total', 0)*1e3:.0f} ms" + (f" route {recw.get('route')} "
                    f"({recw.get('route_kind')}{', probe ' + str(recw.get('probe_builder')) if recw.get('probe_builder') else ''})"
                    if 'route' in recw else "") + (f" ==faissb {wr['vs_faissb']}" if "vs_faissb" in wr else ""))
            if dyn:                                 # v22 rule 3: until the policy is settled (or the cap)
                fl = warm_stop(k, wi + 1, tw0_k)
                if fl:
                    warm_k, warm_reason = wi + 1, ("settled" if fl == 1 else "cap")
                    break
        if a.role == "twinb" and not legacy_b and not PL15:     # v22 rule 4: the route is frozen before the first timed call
            ROUTES[k].freeze(warm_reason)
            if RANK == 0:
                log(f"k={k}: warm-up ended after {warm_k} calls ({warm_reason}); route frozen at "
                    f"{plan_str(ROUTES[k].inc)}; trials {[(t['plan'], t['verdict']) for t in ROUTES[k].trials]}")
        WARMPHASE[0] = False
        if V26_GC:
            import gc; gc.collect(); gc.freeze(); gc.disable()
        recs, ranks_t, first = [], [], None
        cmps = {"R": [], "oldR": [], "b1node": [], "single": [], "faissb": [], "shards": [], "repeat": [], "oldb": []}
        Rref = None
        if RANK == 0 and a.refdir and not (a.role == "ref" and a.save_ref):
            f = os.path.join(a.refdir, f"k{k}.npz")
            if os.path.exists(f):
                z = np.load(f); Rref = {kk: z[kk] for kk in z.files}
        for rep in range(a.reps):
            if a.role in ("ref", "twin"):
                res_, rec = call_a(k)
                if RANK == 0:
                    Dm, Im, Dall, Iall = res_
            else:
                fn = {"faissb": call_faissb, "twinb": call_twinb, "twinc": call_twinc, "single": call_single}[a.role]
                Dm, Im, rec = fn(k)
            # per-rank timings of this call (every rank's numeric fields)
            mine = {kk: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                    for kk, v in rec.items() if kk in NUMK or kk in KEEP}
            allr = gather_obj(mine)
            if RANK != 0:
                continue
            rec_all = {"rank0": rec if a.role in ("ref", "twin") else None, "per_rank": allr}
            recs.append(rec_all)
            if first is None:
                first = (Dm.copy(), Im.copy())
            else:
                cmps["repeat"].append(int(same_rows(Dm, Im, first[0], first[1]).sum()))
            if Rref is not None:
                cmps["R"].append(int(same_rows(Dm, Im, Rref["D"], Rref["I"]).sum()))
                if a.role == "twin":
                    cmps["shards"].append([int(same_rows(Dall[s], Iall[s], Rref["Dall"][s], Rref["Iall"][s]).sum())
                                           for s in range(W)])
            if a.oldref:
                c_ = cmp_file(Dm, Im, os.path.join(a.oldref, f"k{k}.npz"))
                cmps["oldR"].append(c_)
            if a.oldb and a.role in ("faissb", "twinb", "twinc"):          # tpds_bugfix: stored (b) bytes, earlier job
                cmps["oldb"].append(cmp_file(Dm, Im, os.path.join(a.oldb, f"faissb_k{k}.npz")))
            if a.role in ("faissb", "twinb", "twinc", "single"):
                cmps["b1node"].append(cmp_file(Dm, Im, os.path.join(a.ref_b, f"tileb_k{k}.npz") if a.ref_b else ""))
                cmps["single"].append(cmp_file(Dm, Im, os.path.join(a.ref_single, f"single_um_k{k}_all.npz")
                                               if a.ref_single else ""))
                if a.role != "faissb" and a.bdir:
                    cmps["faissb"].append(cmp_file(Dm, Im, os.path.join(a.bdir, f"faissb_k{k}.npz")))
            log(f"k={k} rep {rep}: {_summ(a.role, rec_all, W)}; ==R {cmps['R'][-1] if cmps['R'] else None} "
                f"==b1 {_bi(cmps['b1node'])} ==single {_bi(cmps['single'])} ==faissb {_bi(cmps['faissb'])}")
        tstate = gather_obj(twin_state()) if tfmod is not None else None      # tpds_bugfix
        if RANK != 0:
            continue
        D0, I0 = first
        if a.role == "ref" and a.save_ref:
            np.savez(os.path.join(a.refdir, f"k{k}.npz"), D=D0, I=I0, Dall=Dall, Iall=Iall)
        if a.role in ("faissb", "twinb", "twinc", "single") and a.bdir:
            np.savez(os.path.join(a.bdir, (f"single_um_k{k}_all" if a.role == "single" else
                                          f"{a.role}{a.btag if a.role == 'twinb' else ''}_k{k}") + ".npz"),   # v20: --btag
                     D=D0, I=I0)
        cell = {"k": k, "rows": nq, "reps": a.reps, "warm_calls": warm_k, "warm_stop": warm_reason, "wall_s_cell": time.time() - tk0,
                "repeat_rows_identical_to_first": cmps["repeat"]}
        if a.role in ("ref", "twin"):
            tot = [r["rank0"]["t_total"] for r in recs]
            loc = [max(r["rank0"]["t_local_rank"].values()) for r in recs]
            com = [r["rank0"]["t_comm"] for r in recs]
            cell.update(e2e=tstats(tot), local_compute_max_rank=tstats(loc), comm_critical=tstats(com),
                        merge=tstats([r["rank0"]["t_merge"] for r in recs]),
                        comm_share_of_e2e=float(np.median(com) / np.median(tot)),
                        per_rank_local_median_s={rr: float(np.median([r["rank0"]["t_local_rank"][rr] for r in recs]))
                                                 for rr in recs[0]["rank0"]["t_local_rank"]},
                        bytes_to_rank0_per_call=int((W - 1) * nq * k * 12),
                        bytes_cross_node_per_call=int(sum(1 for g in range(1, W) if hosts[g] != hosts[0]) * nq * k * 12))
            if a.role == "twin":
                st = {kk: v for kk, v in (ix.last_stats or {}).items() if isinstance(v, (int, float, str, dict))
                      and (not isinstance(v, dict) or len(v) <= 16)}
                cell["twin_last_stats_rank0"] = st
        else:
            def mx(key):
                return [max(float(pr.get(key, 0.0) or 0.0) for pr in r["per_rank"]) for r in recs]
            cell["e2e"] = tstats([r["per_rank"][0]["total"] for r in recs])
            for key in ("phase1", "gather1", "merge", "bcast", "lists", "pack", "wait", "wire", "pair", "gather2",
                        "gather", "tile", "probe_total", "p1_warmup"):
                if any(key in pr for r in recs for pr in r["per_rank"]):
                    cell[key + "_max_rank"] = tstats(mx(key))
            for key in ("tie_rows", "qchunk", "tie_chunk", "chunk", "chunks", "route", "route_kind", "probe_builder",
                        "oom_halvings", "tie_rows_owner_sum", "chunk_bytes_per_row", "chunk_free_bytes"):
                if any(key in r["per_rank"][0] for r in recs):
                    cell[key] = [r["per_rank"][0].get(key) for r in recs]
            if a.role == "twinb":
                cell["rows_tdtr_ok_sum_over_ranks"] = [sum(pr.get("rows_tdtr_ok", 0) for pr in r["per_rank"]) for r in recs]
                cell["rows_faiss_lists_sum_over_ranks"] = [sum(pr.get("rows_faiss_lists", 0) for pr in r["per_rank"])
                                                           for r in recs]
                cell["rows_emu_lists_sum_over_ranks"] = [sum(pr.get("rows_emu_lists", 0) for pr in r["per_rank"])
                                                         for r in recs]
                cell["rows_faissm_lists_sum_over_ranks"] = [sum(pr.get("rows_faissm_lists", 0) for pr in r["per_rank"])
                                                            for r in recs]
                cell["il2_flag_pairs_sum_over_ranks"] = [sum(pr.get("il2_flag_pairs", 0) for pr in r["per_rank"])
                                                         for r in recs]
                cell["il2_faiss_tile_calls_rankmax"] = [max(pr.get("il2_faiss_tile_calls", 0) for pr in r["per_rank"])
                                                         for r in recs]
                cell["lowp_copy_dropped"] = [r["per_rank"][0].get("lowp_copy_dropped") for r in recs]
                cell["copy_events_in_timed_calls"] = [{kk: r["per_rank"][0].get(kk) for kk in ("copy_drop_s", "copy_restore_s")
                                                       if kk in r["per_rank"][0]} for r in recs
                                                      if "copy_drop_s" in r["per_rank"][0] or "copy_restore_s" in r["per_rank"][0]]
                cell["phase1_paths_rank"] = [pr.get("phase1_paths") for pr in recs[-1]["per_rank"]]
                cell["fixed_rows"] = [nq - t if t is not None else None for t in cell.get("tie_rows", [])]
                if not legacy_b and not PL15:
                    Rt = ROUTES[k]
                    cell["route_policy"] = Rt.summary()
                    cell["policy_events_in_timed_calls"] = [r["per_rank"][0].get("route_event") for r in recs
                                                            if r["per_rank"][0].get("route_kind") in ("probe", "trial")]
                    cell["tdtr_flag_threshold"] = ("local: each worker flags a (row, tile) against the K-th largest key "
                                                   "over its own tiles (tdtr.search, T_r), <= the global s*; engine "
                                                   "unchanged in Stage A") if not l2 else "n/a (L2: no TDTR)"
            if a.role in ("faissb", "twinb"):
                cell["bytes_cross_node_per_call"] = float(np.median([sum(pr.get("bytes_cross_node", 0) for pr in r["per_rank"])
                                                                     for r in recs]))
                cell["bytes_same_node_per_call"] = float(np.median([sum(pr.get("bytes_same_node", 0) for pr in r["per_rank"])
                                                                    for r in recs]))
                comm = [mx("wire")[i] + mx("gather1" if a.role == "twinb" else "gather")[i] + mx("gather2")[i] +
                        mx("bcast")[i] for i in range(len(recs))]
                cell["comm_wire_gather_bcast"] = tstats(comm)
                cell["comm_share_of_e2e"] = float(np.median(comm) / cell["e2e"]["median_s"])
            if a.role == "twinc":            # v15: keys against faissb's bytes (identifiers may differ on ties)
                for nm_, fz in (("faissb", os.path.join(a.bdir, f"faissb_k{k}.npz") if a.bdir else ""),
                                ("oldb", os.path.join(a.oldb, f"faissb_k{k}.npz") if a.oldb else "")):
                    if fz and os.path.exists(fz):
                        zb = np.load(fz)
                        same = (D0 == zb["D"]).all(1)
                        cell[f"keys_equal_{nm_}_rows"] = int(same.sum())
                        cell[f"keys_equal_{nm_}_file"] = fz
                        cell[f"ids_equal_{nm_}_rows"] = int((I0 == zb["I"]).all(1).sum())
                eq_ = D0[:, 1:] == D0[:, :-1]
                asc_ = (~eq_) | (I0[:, 1:] > I0[:, :-1])
                cell["order_ok_rows"] = int((asc_.all(1) & ((D0[:, 1:] <= D0[:, :-1]) if keep_max else (D0[:, 1:] >= D0[:, :-1])).all(1)).sum())
        cell["warm"] = warm_recs                                                       # v17
        if warm_recs and any("vs_faissb" in w for w in warm_recs):
            cell["warm_vs_faissb_all"] = [w.get("vs_faissb") for w in warm_recs]
            cell["warm_vs_faissb_min"] = min(w.get("vs_faissb", -1) for w in warm_recs)
        for key, v in cmps.items():
            if key == "repeat":
                continue
            if v and all(x is not None for x in v):
                if isinstance(v[0], dict):
                    cell[f"vs_{key}_min"] = min(x["byte_identical"] for x in v)
                    cell[f"vs_{key}_all"] = [x["byte_identical"] for x in v]          # tpds_bugfix: every call
                    cell[f"vs_{key}_rows"] = v[0]["rows"]
                    cell[f"vs_{key}_file"] = v[0]["file"]
                elif isinstance(v[0], list):
                    cell["shard_rows_identical_to_R_min"] = [min(x[s] for x in v) for s in range(W)]
                else:
                    cell[f"vs_{key}_min"] = min(v)
                    cell[f"vs_{key}"] = v
        cell["rows_tied_in_topk"] = int((D0[:, 1:] == D0[:, :-1]).any(1).sum())
        if tstate is not None:
            cell["twin_rank_state"] = tstate
        cell["calls"] = recs
        out["cells"].append(cell)
        out["mem_after_rank0"] = mem(dev)
        log(f"CELL k={k}: e2e median {cell['e2e']['median_s']:.3f} s; " +
            ", ".join(f"{kk}={cell[kk]}" for kk in cell if kk.startswith(("vs_", "warm_vs_")) and kk.endswith("_min")) +
            (f"; shards {cell.get('shard_rows_identical_to_R_min')}" if a.role == "twin" else "") +
            (f"; tie rows {cell.get('tie_rows')}" if a.role == "twinb" else "") +
            (f"; route {cell['route_policy']['incumbent']} (timed calls {sorted(set(cell.get('route', [])))}, chunks "
             f"{sorted({c_ for c_ in cell.get('chunk', []) if c_ is not None})})" if 'route_policy' in cell else "") +
            (f"; qchunk {sorted({c_ for c_ in cell.get('qchunk', []) if c_ is not None})}" if a.role == "faissb" else ""))
    if RANK == 0:
        save(target, out)
        if role == "compat" and any(c["vs_faissb_min"] != nq or c["warm_vs_faissb_min"] != nq for c in out["cells"]):
            raise RuntimeError("One or more rows differ from matched FAISS")
        print("Wrote", target)
    if W > 1:
        dist.destroy_process_group()


class TiledRef:
    """tpds_bugfix: FAISS's answer for one shard computed by FAISS's own program run column tile by column tile:
    bfKnn with each column tile alone as the index (the call's 512-row query tiles, the last one partial as in FAISS's
    call of nq rows), then incrementIndex + BlockSelectPair from the frozen release's libtieemu (verbatim FAISS 1.8.0
    headers). The construction of contract (b)'s faissb role applied to one shard; used where FAISS's own call needs
    more temporary memory than the GPU has left (K = 1000 at 3.3e8 rows per GPU)."""

    def __init__(self, X, res, devno, dev, l2, TR, TC):
        self.X, self.res, self.devno, self.dev, self.l2, self.TR, self.TC = X, res, devno, dev, l2, TR, TC
        import twinflat  # noqa: F401  (frozen release: libtieemu)
        from twinflat import tdtr as _td
        self.pair = _td.pair_pass
        self.stub = types.SimpleNamespace(X32=torch.zeros((1, X.shape[1]), dtype=torch.float32, device=dev))

    def search(self, Q, k):
        N, d = self.X.shape
        TR, TC = self.TR, self.TC
        nT = -(-N // TC)
        Qd = torch.from_numpy(np.ascontiguousarray(Q, dtype=np.float32)).to(self.dev)
        nq = len(Qd)
        D = np.empty((nq, k), np.float32)
        I = np.empty((nq, k), np.int64)
        per_row = nT * k * 12 * 2 + k * 12
        for a0 in range(0, nq, TR):
            qt = Qd[a0:a0 + TR].contiguous()
            h = len(qt)
            free = torch.cuda.mem_get_info(self.dev)[0] + torch.cuda.memory_reserved(self.dev) \
                - torch.cuda.memory_allocated(self.dev)
            sub = max(1, min(h, int(0.5 * free - (3 << 29)) // per_row))
            Dt = torch.empty((h, k), dtype=torch.float32, device=self.dev)
            It = torch.empty((h, k), dtype=torch.int64, device=self.dev)
            for s0 in range(0, h, sub):
                s1 = min(h, s0 + sub)
                OK = torch.empty((s1 - s0, nT * k), dtype=torch.float32, device=self.dev)
                OV = torch.empty((s1 - s0, nT * k), dtype=torch.int64, device=self.dev)
                for t in range(nT):
                    c0, c1 = t * TC, min(N, (t + 1) * TC)
                    torch.cuda.synchronize(self.dev)
                    bfknn(self.res, self.devno, self.X[c0:c1], qt, k, Dt, It, self.l2)
                    torch.cuda.synchronize(self.dev)
                    OK[:, t * k:(t + 1) * k] = Dt[s0:s1]
                    OV[:, t * k:(t + 1) * k] = It[s0:s1]
                Db, Ib = self.pair(self.stub, OK, OV, k, TC, nT, qt[s0:s1].contiguous())
                torch.cuda.synchronize(self.dev)
                D[a0 + s0:a0 + s1] = Db.cpu().numpy()
                I[a0 + s0:a0 + s1] = Ib.cpu().numpy()
                del OK, OV, Db, Ib
            del Dt, It
        return D, I


def _bi(v):
    return v[-1]["byte_identical"] if v and v[-1] else None


def _summ(role, r, W):
    if role in ("ref", "twin"):
        x = r["rank0"]
        return (f"{x['t_total']*1e3:.0f} ms (local max {max(x['t_local_rank'].values())*1e3:.0f}, comm "
                f"{x['t_comm']*1e3:.1f}, merge {x['t_merge']*1e3:.1f})")
    p0 = r["per_rank"][0]
    keys = ("phase1", "gather1", "merge", "bcast", "lists", "wire", "pair", "gather2", "tile", "gather")
    parts = ", ".join(f"{kk} {max(float(pr.get(kk, 0) or 0) for pr in r['per_rank'])*1e3:.0f}" for kk in keys
                      if any(kk in pr for pr in r["per_rank"]))
    extra = f"; tie rows {p0.get('tie_rows')}" if "tie_rows" in p0 else ""
    extra += f"; route {p0.get('route')} ({p0.get('route_kind')})" if "route" in p0 else ""
    extra += f"; chunk {p0.get('chunk', p0.get('qchunk'))}" if ("chunk" in p0 or "qchunk" in p0) else ""
    return f"{p0['total']*1e3:.0f} ms ({parts}){extra}"

if __name__ == "__main__":
    main()
