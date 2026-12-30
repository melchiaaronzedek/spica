"""The search engine.

Drop-in for faiss.IndexFlatIP + faiss.index_cpu_to_all_gpus (everything else is re-exported from faiss):

    import twinflat as faiss
    index = faiss.IndexFlatIP(d)
    gpu = faiss.index_cpu_to_all_gpus(index)      # or faiss.index_cpu_to_gpu(res, device, index)
    gpu.add(x)                                    # float32 (n, d), any number of calls
    D, I = gpu.search(q, k)                       # == FAISS GpuIndexFlatIP's (D, I), bit for bit
    lims, D, I = gpu.range_search(q, t)           # every pair with score >= t (FAISS's GPU score bits)

Contract
  THRESHOLD = None (default): D, I are bit-for-bit FAISS GPU's exact top-k, including the order of equal scores.
  THRESHOLD = t: the entries of FAISS's top-k whose fp32 score s satisfies s >= t compared in float64 (Python scalar
     semantics; t is not rounded to float32), at FAISS's positions with FAISS's bits; the other slots hold (-1.0, -1).
  TIE_ORDER = "scores": rows whose answer depends on FAISS's internal tie order keep TwinFlat's order instead
     (equal scores listed by ascending id; at the k-th place another of the equally scored items may be kept).
     Every score in D is still FAISS's. Rows answered by FAISS (delegated) keep FAISS's tie order; they are
     counted in last_stats["nonexact_rows"].
  TIE_ORDER = "fp64": every row is the fp64-exact answer (pairs scored by dot64, ties by ascending id, D = fp64 score
     rounded to fp32). Rows the fast path cannot take (candidate overflow, out of memory, partial tiles, k > MAX_K,
     beyond-fp16 entries) are answered by an fp64 brute force (core.fp64_topk), never by FAISS. Only rows with
     non-finite entries, or calls made while the index is not on the GPU, are answered by FAISS; they are counted in
     last_stats["nonexact_rows"], and last_stats["contract_met"] is False for such a call.
     Threshold t with TIE_ORDER = "fp64": the answer is the fp64-exact top-k (k = the cap) with the entries s64 < t
     blanked. When the estimated pairs >= t per row reach THR64_TOPK_DIRECT * k (or a threshold batch overflows),
     it is computed that way (top-k candidates, fp64 filter); otherwise on the threshold path (THR_TOPK rules).

Method (one batch of query rows)
  1. Low-precision scores on tensor cores (PRECISION: fp16 default, bf16, fp8-e4m3, int8). For every query row a
     bound b_r on |low-precision score - exact score| is computed from the measured rounding of q and x
     (bounds.py); the margin is m_r = MARGIN_MULT * b_r.
  2. Candidates.  top-k: the index is cut into blocks of CH columns and tau_r = the k-th largest block maximum.
     k distinct items have low-precision score >= tau_r, so the exact k-th score is >= tau_r - b_r, and every exact
     top-k item (and every item tied with the k-th) has low-precision score >= tau_r - 2 b_r. Those are kept.
     threshold t: keep low-precision >= t - m_r (fused Triton GEMM + filter; the score matrix is never written).
  3. Exact re-scoring with FAISS's bits. FAISS scores a query tile with one cuBLAS SGEMM; an SGEMM with >= QB rows
     and >= WC columns runs the same kernel, so each block of QB query rows is scored against the union of its
     candidates padded to >= WC columns. calibrate() checks this on the actual index at build time.
  4. Tie determinacy. A row whose answer is fixed by its scores (no equal scores inside the answer, the k-th
     strictly above the (k+1)-th) is returned from (3). Other rows are answered by FAISS's own brute-force routine
     (bfKnn, the routine behind GpuIndexFlat.search) on the same device memory, padded to whole 512-row tiles.
  Outside the checked envelope (index < MIN_COLS rows, k > MAX_K, failed calibration, not enough memory, other
  metric) the whole search is done by FAISS.
  5. TDTR (tile-decomposed tie resolution, tdtr.py; index of more than one FAISS column tile): rows whose answer
     depends on FAISS's tie order are answered from per-tile sorted lists built from certified per-tile candidates
     and exact chain scores, FAISS's own tile list only for the (row, tile) pairs with equal keys at or above the
     row's k-th key, and FAISS's verbatim pair pass (docs/TDTR_PROOF.md). When most rows of a k bucket tie, the
     whole batch goes through TDTR (TDTR_ALL). TDTR works in sub-batches sized from the free memory and halves a
     sub-batch that runs out of memory (tdtr.sub_rows / SUB_ROWS_MIN). Dispatch floor (AUTO_DISPATCH, on by
     default): per key (k, top-k or threshold, floor(log2 nq)) -- GpuIndexFlatIP.dispatch_key(), state in
     dispatch_state() -- the first call runs TwinFlat untimed, then (unless its choices are already settled after
     that call) up to DISPATCH_SETTLE_MAX (4) calls run TwinFlat until its own per-bucket choices have settled, the next DISPATCH_SAMPLES (2) run TwinFlat and FAISS (both timed,
     TwinFlat's answer returned), later calls run FAISS only if its minimum time was at least DISPATCH_MARGIN (10%)
     below TwinFlat's minimum, else TwinFlat. A handed-over call runs each shard's FAISS replica directly on the host
     queries (HANDOVER_DIRECT; no device round trip through TwinFlat).

Instrumentation: index.last_stats (per search call) and index.stats (cumulative): candidates per row, rows
delegated to FAISS, time per phase (h2d, quantize, score, select, rescore, assemble, fallback, d2h; phases are
only separated when PROFILE = True, which synchronises the GPU between phases).
"""
import os
import sys
import threading
import time

# cuBLAS documents bit-wise reproducibility with more than one CUDA stream per handle
# (FAISS's runDistance alternates two) only with a per-stream workspace or CUBLAS_WORKSPACE_CONFIG=:4096:8 / :16:8.
# Set before torch / FAISS create a cuBLAS handle. A value the caller exported is kept. cublas_determinism() reports
# what holds in this process; calibrate() records it (fp["cublas_ws"]).
CUBLAS_WS_DOCUMENTED = (":4096:8", ":16:8")
_CUBLAS_WS_PRESET = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
_TORCH_PRELOADED = "torch" in sys.modules

import numpy as np
import torch
_CUDA_INIT_AT_IMPORT = bool(torch.cuda.is_initialized())
from . import _platform as _plat
NO_FAISS = not _plat.USE_FAISS                       # canonical order only
if NO_FAISS:
    from . import _faiss_shim as _faiss
else:
    import faiss as _faiss
    from faiss import *  # noqa: F401,F403

# FAISS 1.8.0 calls cudaGetDeviceProperties uncached in should_use_raft() on every bfKnn call (TDTR's
# tile calls, il2-free FAISS lists, delegated rows); a driver call that can stall like cudaMemGetInfo. faissprops/
# (copied from exact_search/faissprops, md5 cfec3e57 / source 8efde6f2, the exactflat v9 fix) reroutes only libfaiss's
# own GOT slots to a per-device cache filled from the same libcudart 11.8 function; torch is untouched. Off:
# ANCHORK_PROPS_CACHE=0; any failure: FAISS as is. Props are a constant of the device: outputs cannot change.
_PROPS = None
_PROPS_PIN = None           # the shim's source and binary against twinflat/_pins.py, before it is loaded
if os.environ.get("ANCHORK_PROPS_CACHE", "1") != "0" and not NO_FAISS:
    try:
        import ctypes as _ct
        if os.environ.get("ANCHORK_PINS", "enforce") != "off":
            from . import _pins as _pins0
            _PROPS_PIN = _pins0.check(_pins0.SHIM)
            if not _PROPS_PIN["ok"] and os.environ.get("ANCHORK_PINS", "enforce") == "enforce":
                raise ImportError("faissprops differs from twinflat/_pins.py: FAISS as is")
        _PROPS = _ct.CDLL(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "faissprops",
                                       "libfaissprops.so"))
        _PROPS.faissprops_hits.restype = _ct.c_long
        _PROPS.faissprops_real_calls.restype = _ct.c_long
        if _PROPS.faissprops_install() <= 0:
            _PROPS = None
    except Exception:  # noqa: BLE001
        _PROPS = None


def props_stats():
    """(installed, cached hits, real calls) of the cudaGetDeviceProperties cache"""
    if _PROPS is None:
        return (False, 0, 0)
    return (True, int(_PROPS.faissprops_hits()), int(_PROPS.faissprops_real_calls()))

from . import bounds as _bounds
from .core import assemble, assemble64, dot64, effective_block, faiss_contract_threshold
from .core import UP64, norm64_up, f32_down, lowp_down, fp64_topk, cut_down, up64, down64, l2_cut_up
from .core import subnormal_probe_queries, count_subnormal, canon_zero, count_negzero, probe_queries
from .core import fp16_normal, fp16_subnormal_count
from . import core as _core
from . import tdtr as _tdtr


_bounds.FP16_IN_FLOOR = _core.FP16_IN_FLOOR[_core.FP16_NORMAL]   # G3: a-priori input bound of the fp16 copy in use


def cublas_determinism():
    """GAPS G2 / axiom X5: is CUBLAS_WORKSPACE_CONFIG one of the documented values, and was it in the environment
    before this process could have created a cuBLAS handle? "exported" = set by the caller before the package was
    imported (the job script; covers FAISS and torch whatever ran first); "set_at_import" = set by this package, which
    is in time only if no cuBLAS handle existed yet (CUDA not initialised when the package was imported)."""
    v = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    exported = _CUBLAS_WS_PRESET is not None and _CUBLAS_WS_PRESET == v
    in_time = exported or not _CUDA_INIT_AT_IMPORT
    return {"value": v, "exported_before_import": exported, "set_at_import": _CUBLAS_WS_PRESET is None,
            "cuda_initialised_at_import": _CUDA_INIT_AT_IMPORT, "torch_imported_before": _TORCH_PRELOADED,
            "documented": bool(v in CUBLAS_WS_DOCUMENTED and in_time)}


# ── settings (module level; read at search time) ────────────────────────────────────────────────────────────────
THRESHOLD = None
TIE_ORDER = os.environ.get("TWINFLAT_TIE_ORDER", os.environ.get("CERTFLAT_TIE_ORDER", "faiss"))
# TIE_ORDER = "canonical" -- D = RN32(exact score) (rounded once, zero -> +0), order (score desc / L2 distance asc,
# identifier asc): a function of (Q, X, K) alone (twinflat/canonical.py; contract and proofs in its docstring)
# "faiss" (FAISS's D, I bit for bit) | "scores" (FAISS's scores; equal scores by ascending id) |
# "fp64" (fp64-exact contract: candidates re-scored in float64, ties by ascending id, D = fp64 score rounded to fp32)
EMULATE = "off" if NO_FAISS else os.environ.get("TWINFLAT_EMULATE", "auto")
# rows whose answer depends on FAISS's tie order (TIE_ORDER = "faiss"): "off" -> FAISS's brute force (bfKnn);
# "on" -> TieEmu (tieemu: FAISS's own selection code on certified fp16 scores, exact scores where compared;
# checked by calibrate()); "auto" -> per k bucket, the first call with >= EMU_PROBE_ROWS such rows runs both (after
# an untimed warm-up of each), checks that they agree bit for bit and keeps the faster
EMU_PROBE_ROWS = 1          # The first call of a k bucket with ANY delegated tie row probes TieEmu against
                            # FAISS on those rows (both timed, every probe row bit-compared; as TDTR_PROBE_ROWS = 1 in
                            # ): v8 never probed below 64 rows, so a few L2 tie rows always went to FAISS
                            # padded to a full 512-row tile (BIGANN 10M, 4 rows: 37 ms of a 47 ms call)
EMU_REPROBE_FACTOR = 8      # a later call with >= this many times the probe's rows (and >= 64) probes again
EMU_ROWS_PER_PASS = 1024
AUTO_DISPATCH = os.environ.get("TWINFLAT_AUTO_DISPATCH", "1") == "1"
ONESCAN = os.environ.get("TWINFLAT_ONESCAN", "auto")   # "auto" = plists.search joins the run-time choice of a
                                                       # one-GPU index; "off" = r15's one-GPU routes only
                            # dispatch floor -- per (k, mode, log2 nq): the first call warms up (TwinFlat), the second
                            # times TwinFlat and FAISS (TwinFlat's answer returned), later calls use the faster
TDTR = "off" if NO_FAISS else os.environ.get("TWINFLAT_TDTR", "auto")
# rows whose answer depends on FAISS's tie order, index of > 1 column tile (TIE_ORDER = "faiss"): "on" -> TDTR (the
# first use of each k bucket is bit-compared with FAISS on EMU_VERIFY_ROWS rows; a mismatch turns it off for that
# bucket); "auto" -> per k bucket, the first call with >= TDTR_PROBE_ROWS such rows runs TDTR (after an untimed
# warm-up) and FAISS on up to TDTR_PROBE_MAX of them, requires bit identity on every row TDTR answered and keeps
# TDTR if it was faster; "off" -> the TwinFlat 1.0 path (EMULATE). Rows TDTR does not answer go on to that path.
TDTR_PROBE_ROWS = 1         # The first call of a k bucket with ANY delegated row probes TDTR (bit
                            # comparison with FAISS on every probe row + timing); below 64 rows v4 never probed, so a few
                            # delegated rows paid a whole-index FAISS call on every call (19 rows: 157 ms on Deep 50M).
                            # Covered by the TDTR theorem (docs/TDTR_PROOF.md s.4: any row TDTR answers, any batch size)
TDTR_PROBE_MAX = 2048
PROBE_REPS = 2              # timed runs per path in the TDTR first-use probe (minimum of each)
# (r3: the value is set from TWINFLAT_TDTR_ALL below)
# TDTR_ALL = "auto"         # whole batches through TDTR (no pass 1): True | False | "auto": per k bucket, once TDTR is
                            # chosen and verified and the tie-row fraction of a batch is >= TDTR_ALL_TRY, the next two
                            # batches run whole (a warm-up, then a timed trial); whole batches are kept while their
                            # measured seconds per row
                            # are below those of rows mode (pass 1 + TDTR on the tie rows, per row of the call)
TDTR_ALL_TRY = 0.3
# TWINFLAT_TDTR_ALL = auto | on | off forces / forbids whole batches (attribution, forced-route
# sweeps); an unknown value stops the import (never a silent default)
_v = os.environ.get("TWINFLAT_TDTR_ALL", "auto")
if _v not in ("auto", "on", "off"):
    raise ValueError(f"TWINFLAT_TDTR_ALL={_v!r}: must be auto, on or off")
TDTR_ALL = {"auto": "auto", "on": True, "off": False}[_v]
# how the whole-batch / rows-mode choice of a k bucket is taken (TDTR_ALL = "auto").
#   "on"  (default) A/B trials: after the whole-batch warm-up call, whole batches and rows mode run on alternating
#         calls, each timed with the SAME clock (wall seconds of the whole call per query row), ROUTE_TRIAL_N samples
#         each; the route with the smaller minimum is kept and FROZEN (no more comparisons, no steady-state cost).
#         A pair of samples that disagree by more than ROUTE_TRIAL_SPREAD buys one more pair (at most
#         ROUTE_TRIAL_EXTRA). The decision belongs to (k bucket, floor(log2 rows of the call)): a call of another
#         size class takes its own trial; a tie-row fraction that moved by >= ROUTE_RETRIAL_TIE from the fraction at
#         decision time on ROUTE_RETRIAL_CALLS consecutive calls re-opens it (at most ROUTE_RETRIAL_MAX times).
#   "off" the r2 / v9 rule: one early rows-mode estimate (pass-1 rate + TDTR per call row) against every whole
#         batch, off only when >= ALL_OFF_MARGIN(_FUSED) slower on ALL_OFF_LOSSES consecutive calls.
# Every route is the same exact path as before (pass 1 + TDTR on the tied rows, or TDTR on every row): the choice
# changes time, never a byte.
ROUTE_TRIALS = os.environ.get("ANCHORK_ROUTE_TRIALS", "on")
if ROUTE_TRIALS not in ("on", "off"):
    raise ValueError(f"ANCHORK_ROUTE_TRIALS={ROUTE_TRIALS!r}: must be on or off")
ROUTE_TRIAL_N = 2           # timed samples per route (minimum of each decides)
ROUTE_TRIAL_SPREAD = 0.08   # max / min of a route's samples above 1 + this: one more pair ...
ROUTE_TRIAL_EXTRA = 2       # ... at most this many extra pairs
ROUTE_TRIAL_ABORT = 1.5     # when the trial starts, and when it stops early. r2 tried whole batches only from a tie-row
                            # fraction of TDTR_ALL_TRY (il2: IL2_ALL_FRAC) on; batches with fewer tied rows were never
                            # tried although whole batches were faster (DataComp 32 x 10: 8 tied rows of 32, 10.8
                            # against 13.8 ms; BIGANN 32 x 10: 1 of 32, 15.2 against 17.6 ms; BIGANN 512 x 200: 0.82,
                            # 31.8 against 40.2 ms). r3: a call in rows mode with at least one tied row answered by
                            # TDTR (il2) starts the trial. Below the old fraction the trial is new ground, so its cost
                            # is bounded: when the first timed whole batch costs >= ROUTE_TRIAL_ABORT x the rows-mode
                            # call (the call that started the trial, else the first timed rows-mode call; same clock),
                            # rows mode is kept at once. A lost trial then costs two whole-batch calls; an early stop
                            # by a noisy sample leaves the r2 choice (rows mode)
ROUTE_RETRIAL_TIE = 0.2
ROUTE_RETRIAL_CALLS = 2
ROUTE_RETRIAL_MAX = 4
DISPATCH_MARGIN = 0.10      # dispatch floor: FAISS is chosen only if at least this much faster than TwinFlat
DISPATCH_SAMPLES = 2        # dispatch floor: calls that time both paths (after TwinFlat's own choices settled); min each
DISPATCH_SETTLE_MAX = 4     # dispatch floor: at most this many TwinFlat-only calls wait for TwinFlat's choices to settle
# dispatch floor key: GpuIndexFlatIP.dispatch_key(k, n) = (k, top-k/threshold, floor(log2 n)); state: dispatch_state()
DISPATCH_HOLD_MAX = 14      # the decision waits for the trials of TwinFlat's own routes, at most this many calls in all
ONESCAN_MARGIN = 0.03       # the one-scan builder is chosen only if at least this much faster than the best other route
HANDOVER_DIRECT = True      # a handed-over call (dispatch floor -> FAISS) runs each shard's FAISS replica directly on
                            # the host queries (no device round trip through TwinFlat); False: bfKnn path of the shards
ALL_OFF_MARGIN = 0.10       # whole batches switch off only when >= this much slower than rows mode ...
ALL_OFF_MARGIN_FUSED = 0.25 # ... this much when the fused pass 1 runs (TOPK_KERNEL = "fused")
ALL_OFF_LOSSES = 2          # ... on this many consecutive calls (R6: per call, all replicas aggregated)
TDTR_OFF_MARGIN = 0.10      # TDTR turns off for a k bucket only when >= this much slower than FAISS ...
TDTR_OFF_LOSSES = 2         # ... on this many probing calls (R6)
OUTLIER_MULT = 3.0          # R6: a timing sample > this x the median of its peers (other replicas of the call; with
                            # one replica the last accepted value) is discarded and re-taken on the next call ...
RETAKE_MAX = 2              # ... at most this many times per decision (then the remaining samples decide)
REPLICA_MODE = os.environ.get("TWINFLAT_REPLICA_MODE", "process")
                            # multi-GPU replicas (index_cpu_to_all_gpus with > 1 GPU): "process" = one worker
                            # process per GPU (_mp.py; queries and results in shared memory, no GIL between replicas),
                            # "thread" = one process, one thread per GPU (v4). Single GPU: always in-process.
WORKER_INIT = []            # process mode: [(path of a .py file, function name)] each worker imports and calls with the
                            # package module after loading it (add-ons, e.g. the Assumption-1 probe hooks)
SHAPE_GUARD = "probe"       # every cuBLAS low-precision score GEMM (_Shard._score: TDTR's
                            # score chunks, the torch top-k / threshold paths) is issued in canonical shapes -- query rows
                            # padded to a row class (_rows_class), column sub-chunks of SHAPE_W0 -- and each distinct GEMM
                            # descriptor (rows, cols, inner dim, output leading dimension, dtype, flags, GPU, libraries)
                            # must have passed the Assumption-1 probe of SHAPE_PROBE before its result is used:
                            # "probe": a descriptor seen for the first time is probed at call time (cached per process);
                            # "probed": only descriptors probed earlier (e.g. at build) may run, others raise
                            # UnprobedShape (the batch goes to FAISS); "off": v4 behaviour (one GEMM per chunk, no check).
                            # No hook installed (SHAPE_PROBE None): as "off".
EMU_GEMM_GUARD = os.environ.get("TWINFLAT_EMU_GEMM_GUARD", "probe")
                            # TieEmu's fp16 tensor-core score GEMM (tieemu._gemm16_f32 /
                            # tieemu_l2._gemm16_l2; TDTR's emulated tile lists and the delegated-row emulator) decides
                            # FAISS's comparisons from the node bound, so it must have passed the Assumption-1 probe:
                            # "probe": emu_usable() needs shard.emu_gemm_probe["PASS"] (set by the probe add-on before
                            # calibrate(); no verdict = not usable: flagged tiles then use FAISS's own lists and
                            # delegated rows FAISS); "off": behaviour (no probe needed).
SHAPE_PROBE = None          # hook fn(shard, key, run, A_shape, B_shape, out_view) -> {"PASS": bool, ...}; installed by the
                            # probe add-on; run(A, B, out) issues the exact
                            # torch call of the search path
SHAPE_W0 = 262144           # column sub-chunk width of the guarded score GEMMs (one FAISS column tile on an H200, d > 32)
SHAPE_W0_SMALL = 1 << 22    # the same for GEMMs of <= SHAPE_SMALL_ROWS padded rows (TDTR's few tie rows): 16 tiles
SHAPE_SMALL_ROWS = 64       # per GEMM instead of one (fewer launches); each new descriptor is probed at first use
_SHAPE_CACHE = {}           # descriptor -> verdict dict (process-wide)
SHAPE_EVENTS = []           # first-seen descriptors: (key, PASS, seconds) -- the call-time probe cost
_SHAPE_LOCK = threading.Lock()
DELEGATE_PAD = "min"        # delegated rows go to FAISS as a call of exactly that many rows when that partial-tile
                            # height is verified to give full-tile bits (height_ok), else padded to whole 512-row tiles;
                            # "tile" = always whole tiles
FAISS_OOM = "tiles"         # a FAISS call of the delegation path (faiss_rows) that fails to allocate:
                            # (1) release TwinFlat's own FAISS temporary memory and repeat the same call; (2) "tiles":
                            # FAISS's program column tile by column tile (bfKnn per tile with the call's query tiles +
                            # FAISS's pair pass, TDTR_PROOF.md Lemma 6), guarded (see _faiss_tiles_why) and bit-checked
                            # at first use; "retry": step (1) only; "raise": no handling (v6)
FAISS_OOM_CHECK_K = 32      # k of the first-use bit check of the column-tile route (FAISS's own call must fit)
FAISS_OOM_FRACTION = 0.5    # of the free memory for the per-tile lists of the rows in flight
LOWP_ROWS_MIN = 16          # no fp16/bf16 cuBLAS score GEMM runs with fewer rows (zero rows pad it); one-row GEMMs
                            # take other kernels (sm_86: F = 23 at d = 96/128, outside Assumption 1). = _rows_class(1)
FUSED_FALLBACK = "torch"    # top-k kernel of a shard whose fused kernels cannot run (e.g. no TMA before sm_90):
                            # "triton" (fused block-max + filter, GEMM twice) | "torch"; recorded in fp["fused_check"].
                            # "triton" is itself launch-checked at calibrate(); if its kernels cannot run either (e.g.
                            # sm_86 shared memory with the fp32 operand, no fp16 copy) the shard uses "torch" (cuBLAS
                            # scores in probed shapes + block selection)
FUSED_PLAIN = True          # fallback order of a fused shard = TMA pass A -> plain pass A (_fused.
                            # block_max_plain: no TMA, one configuration; used only after the probe add-on's fused probe
                            # of it passed on this shard: fa_plain = True) -> FUSED_FALLBACK. False: v9 (TMA -> fallback)
VERIFY_EVERY = int(os.environ.get("TWINFLAT_VERIFY_EVERY", os.environ.get("CERTFLAT_VERIFY_EVERY", "0")))
LOG = os.environ.get("TWINFLAT_LOG", os.environ.get("CERTFLAT_LOG", "1")) == "1"
PROFILE = False             # synchronise between phases to time them
BATCH = 16384               # query rows per GPU pass
PRECISION = "fp16"          # "fp16" | "bf16" | "fp8" | "int8" | "int8f" (int8, threshold filter fused with an
                            # exact per-pair bound in the kernel epilogue; top-k uses the int8 torch path)
LOWP_COPY = "auto"          # "auto": keep the fp16 copy when it fits, else none; False (fp16 only): no persistent fp16 copy of the index -- the Triton kernels read the
                            # fp32 copy and round each tile to fp16 in registers; the cuBLAS path converts one column
                            # chunk at a time into a reusable buffer. Memory: 4 B/element like FAISS.
CH = 512                    # top-k block width (power of two, 1..4096)
MARGIN_MULT = 1.0           # margin = MARGIN_MULT * bound  (>= 1: certified, see bounds.status)
MARGIN = None               # absolute per-side margin (times ||q|| max||x||) instead of the bound
BOUND = "aposteriori"       # "aposteriori" (measured rounding) | "apriori" (worst case) | "theory" (fp16:
                            # code/theory/bounds.py budget with Q = max||q||, X = max||x||, fixed margins as floor)
DEFAULT_TOPK = "fused"
TOPK_KERNEL = DEFAULT_TOPK  # "torch" (cuBLAS scores + block selection) | "triton" (fused block-max, fused filter,
                            # GEMM twice) | "fused" (fused GEMM + block-max epilogue, sparse second
                            # pass over the blocks that reach the cut; the score matrix is never written)
FUSED_BN = 256              # block width of the fused cut and of its second pass (power of two, 16..256)
TOPK_PASSES = 1             # 1: running-tau single pass over the column chunks; 2: block maxima first, then select
THR_KERNEL = "auto"         # "triton" (fused GEMM + filter) | "torch" (cuBLAS score chunks + compare + nonzero) |
                            # "auto": fused when the estimated candidate density is low (< THR_DENSE per row, from a
                            # 1/64 column sample of the first batch), else the cuBLAS path
THR_DENSE = 32.0
THR_TOPK = "auto"           # threshold mode, two exact paths with identical output: (a) all pairs >= t - margin, or
                            # (b) the byte-identical top-k path (k = the cap) followed by FAISS's own filter (FAISS's
                            # contract is top-k then filter). "auto": (a) when the estimated pairs >= t per row are
                            # below THR_TOPK_MIN * k (k/2); otherwise both are timed once on THR_PROBE_ROWS rows and the
                            # faster is kept for this (k, t, batch size); True: always (b); False: always (a)
THR_TOPK_MIN = 0.5
THR64_TOPK_DIRECT = 8.0     # TIE_ORDER = "fp64", THR_TOPK = "auto": estimated pairs >= t per row >= this * k -> the fp64
                            # top-k path + fp64 filter s64 >= t without a timing probe (identical output: the fp64
                            # threshold answer is the first k pairs of the fp64 order with s64 >= t, i.e. the fp64
                            # top-k answer filtered by s64 >= t); the threshold path's candidates grow with the
                            # density, the top-k path's stay ~k per row
THR_PROBE_ROWS = 2048
CALIBRATE = True
COMPACT = "auto"            # hit compaction in the fused threshold filter (_triton._gemm_rowthr): "released" (TILE_ATOMIC
                            # decides, as before), "hit" (relaxed atomic per hit), "rows" (row rounds), "warp" (warp
                            # ballot + popc, one relaxed atomic per warp and register slot); "auto" = COMPACT_DEFAULT
COMPACT_DEFAULT = "warp"
TILE_ATOMIC = "auto"        # "auto": per-tile atomics only when the fused filter is used at high density; fused threshold filter: one atomic per output tile + in-tile prefix sum (instead of one
                            # atomic per candidate; matters when many pairs pass the cut)
WARM_KERNELS = None         # autotune / compile the Triton kernels on every GPU, one GPU at a time, at build time
                            # (None: only with more than one GPU, where searches run in one thread per GPU)
RESCORE = "auto"            # exact re-score: "sgemm" (one SGEMM per QB query rows against the union of their
                            # candidates padded to >= WC columns), "fma" (Triton kernel: per pair the sequential fp32
                            # FMA chain over k -- what FAISS's full-tile SGEMM computes), "auto" (fma when calibrate()
                            # confirms it reproduces FAISS's bits on this GPU, else sgemm)
FALLBACK = "auto"           # delegated rows: "index" (a FAISS GpuIndexFlatIP replica, as FAISS itself answers),
                            # "bfknn" (FAISS's bfKnn on TwinFlat's fp32 copy: no extra memory, ~2-3 ms more per call),
                            # "auto" (index when it fits next to the copies, else bfknn)
CALIB_ROWS = 512
CALIB_KERNELS = False       # also record the GEMM kernel names (torch.profiler) during calibration
CALIB_SUBNORMAL = "enforce"  # subnormal probe in calibrate() (tiny-norm query rows whose FMA chains run through
                            # fp32 subnormals; tests the non-FTZ assumption of the re-score): "enforce" (a re-score
                            # mode that fails it is not used: fma -> sgemm, sgemm -> ok=False), "record" (fingerprint
                            # only), "off". TODO(GPU, after maintenance): run calibrate() on the H200 build and confirm
                            # sgemm_ok / fma_ok of fp["subnormal_probe"] (CPU tests cover only the probe logic)
ZERO_SIGN = "auto"          # sign of a zero re-score: "plus" (-0 -> +0, what cuBLAS's GEMM epilogue fma(acc, 1, +0) writes
                            # for FAISS), "keep" (the raw FMA chain's -0), "auto" (calibrate() picks the rule FAISS's
                            # own output shows on the sign-of-zero probe rows: any -0 there -> keep, else plus)
CALIB_PROBE_ONE_TILE = True  # run the arithmetic probe's FAISS call on one full column tile (tile_rows x tile_cols x d:
                            # the GEMM shape, hence the kernel, of every full tile) instead of the whole index
CALIB_TILE_LOCAL = True     # partial-height and ragged-tile probes (calibrate(), height_ok()) call FAISS on the one column
                            # tile whose GEMM they test -- the first full tile (m x tile_cols) or the ragged last tile
                            # (m x w), same operand pointers and shapes as inside FAISS's call over the whole index --
                            # instead of the whole index (that GEMM shape fixes the kernel; the other tiles add nothing)
CALIB_PROBE_CACHE = True    # reuse the probe verdict within this process for the same GPU, d, tile shape, libraries
_PROBE_CACHE = {}
ERR_STATS = True            # record max |low-precision - exact| / bound over the candidates (torch paths)
MIN_COLS = 16384
MAX_K = 1024
QB, WC = 256, 16384         # exact re-score block: rows, minimum columns
FAISS_TILE_ROWS = 512       # FAISS bfKnn query tile (1024 when d <= 32); see faiss_tiles()
FAISS_MIN_PAGED = 256 << 20  # GpuIndex::search pages host queries of >= this many bytes ...
FAISS_PAGE_BYTES = 128 << 20  # ... in pages of (pinned memory / 2) bytes (default pinned memory: 256 MiB)
TAIL_PROBES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320, 384, 448, 511)
CH_MAX = 4096               # low-precision copy padded to a multiple of this
MEM_FRACTION = 0.40         # of free memory for one score chunk
MAX_CAND_PER_BATCH = 1 << 29  # candidate pairs per batch before the batch is split (low-precision blow-up guard)
EXACT16_COPY = os.environ.get("TWINFLAT_EXACT16_COPY", "auto")
                            # "auto" | "off". Data whose fp32 elements are all exactly
                            # representable in fp16 (DataComp, LAION) lost lowp_exact when the snap (fp16_normal)
                            # changed the scan copy, so the exact FMA chains (tdtr.chain) and TieEmu's exact chains
                            # read the fp32 rows instead of fp16 rows (twice the bytes per candidate): +8-14 % at
                            # DataComp 512 x 100 / 200. "auto" keeps a second, UNSNAPPED fp16 copy (Xex16, verified
                            # element by element equal to the fp32 rows) for those exact chains only; every tensor-core
                            # operand is still the snapped copy Xlp. Built only when the snap changed an element, the
                            # unsnapped rounding is exact, and it fits beside RESERVE + FAISS_HEADROOM.
FAISS_HEADROOM = 8 << 30    # extra free memory required to keep the fp16 copy (LOWP_COPY="auto")
RESERVE = 6 << 30           # bytes kept free beside the copies

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

RAGGED_TRUST_MIN = 64       # a ragged last column tile narrower than this is never trusted (rows with candidates
                            # there are delegated): FAISS scores a 1-column tile with position-dependent bits
PAIRS_TAIL_K_MAX = 2048     # pairs on an unverified ragged tile: FAISS's scores of the tile by bfKnn up to this k
                            # (FAISS GPU's largest k); rows with more candidates there keep the chain's bits (counted)
EMU_VERIFY_ROWS = 64        # rows bit-compared with FAISS at the first use of each k bucket (any EMULATE mode)
PHASES = ("h2d", "quantize", "score", "blockmax", "select", "rescore", "assemble", "fallback", "emulate", "tdtr", "d2h")
# score = low-precision GEMM; blockmax = block maxima + tau (top-k path); select = candidate re-scan / filter;
# rescore = exact fp32 re-score; assemble = sort + tie check; fallback = delegated rows (includes emulate = TieEmu)
_LOWP_BYTES = {"fp16": 2, "bf16": 2, "fp8": 1, "int8": 1}
_SCORE_BYTES = {"fp16": 2, "bf16": 2, "fp8": 2, "int8": 8}     # per score element in a chunk (int8: int32 + fp32)
_DT = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn, "int8": torch.int8}


GRAPH_REF = True            # reference-byte pass 1 of batches <= graphcanon.ROWS_MAX rows, k <= graphcanon.K_MAX on a
                            # fused fp16 shard (not in whole-batch TDTR mode) as one captured CUDA graph per (rows, k)
GRAPH_NOTES = {}            # (device, rows, k) -> "captured" | why not
D2H_PINNED_MIN = 1 << 18    # device -> host copies of result tensors of >= this many bytes go through page-locked
                            # (pinned) staging memory (torch's caching host allocator): DMA at PCIe speed instead of the
                            # driver's pageable bounce path (v8: ~2 GB/s, 59 ms of a 10,000 x 1,000 call). Same bytes.


def _d2h(t):
    """t (CUDA tensor) -> numpy array holding the same bytes (owns its memory: safe to keep)"""
    if not t.is_cuda or t.numel() * t.element_size() < D2H_PINNED_MIN:
        return t.cpu().numpy()
    h = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
    h.copy_(t)
    return h.numpy()


FREE_CACHE = os.environ.get("ANCHORK_FREE_CACHE", "1") != "0"   # (merge: env switch; ANCHORK_FREE_CACHE=0 = v9)
                            # no cudaMemGetInfo per call. torch.cuda.mem_get_info is a driver control call
                            # that waited 30-600 ms at random on one node. The sizing
                            # sites of the search path read free_avail(): one cudaMemGetInfo per device and snapshot,
                            # then tracked from torch's allocator counters. FAISS allocates outside torch, so the
                            # snapshot is retaken after every FAISS / TieEmu / il2 build step, after the first use of
                            # FAISS resources, and on every out-of-memory handler. A stale value only sizes chunks: an
                            # overestimate ends in an out-of-memory error, which every sizing site already handles by
                            # splitting (same outputs), and the snapshot is then retaken.
FREE_SLACK = 256 << 20      # subtracted from the tracked value (allocations outside torch since the snapshot)
_FREE_SNAP = {}             # device index -> cudaMemGetInfo free + torch reserved at the snapshot
FREE_QUERIES = [0]          # cudaMemGetInfo calls made by free_avail (statistics)

IL2 = os.environ.get("ANCHORK_IL2", "auto")   # integer-L2 tile lists (il2.py) for tied L2 rows:
                            # "auto" (first use bit-compared with FAISS and timed against the incumbent tie path, per
                            # k bucket), "on" (after the same bit check), "off" (v9). Only for an index and rows whose
                            # values are all integers in [0, 255] with 2 d 255^2 < 2^24, k >= 2, reference-byte mode.
IL2_ALL = os.environ.get("ANCHORK_IL2_ALL", "auto")   # env switch auto | on | off (unknown value: import stops)
if IL2_ALL not in ("auto", "on", "off"):
    raise ValueError(f"ANCHORK_IL2_ALL={IL2_ALL!r}: must be auto, on or off")
#                           # whole batches through il2 (no pass 1) once il2 is chosen and the last call's tie
IL2_ALL_FRAC = 0.9          # fraction is >= IL2_ALL_FRAC; back to rows mode when a whole batch's tie fraction falls
IL2_ALL_OFF_FRAC = 0.7      # below IL2_ALL_OFF_FRAC. "off": never; "on": always once chosen
IL2_ROWS = 2048             # rows per il2 sub-batch (fewer when the free memory is short; halved on out-of-memory)
IL2_BW = 16                 # il2 block width
IL2_MEM_FRACTION = 0.4      # of the free memory for one il2 sub-batch
# ── r2: checks added in . Each fails closed to an exact path that existed
# before, changes no output byte, and has its own environment switch (read here, at import; upper-case simple
# attributes, so _mp.settings_snapshot forwards them to worker processes).
IL2_SELFTEST = os.environ.get("ANCHORK_IL2_SELFTEST", "1") != "0"
                            # at the first il2 probe of a product row count, torch._int_mm at the call's
                            # shapes (full and last tile width) on adversarial + real operands, bit-compared with int64
                            # elementwise arithmetic (il2.gemm_selftest). Fail: il2 off on the shard (v9 tie path).
IL2_PROBE_MIN_ROWS = int(os.environ.get("ANCHORK_IL2_PROBE_MIN", "64"))
                            # the first-use probe sets a k bucket to "il2" only when il2 answered, and
                            # FAISS confirmed, >= min(probe rows, this) rows. 0: the 991a4d33 rule (zero rows pass).
IL2_XCHECK = os.environ.get("ANCHORK_IL2_XCHECK", "1") != "0"
                            # per il2 sub-batch, a sample of the call's own int8 products (1 tile-list
                            # product, rotating over the tiles, and 1 flagged-pair product: 4 rows x 256 columns each) and the returned distances
                            # of <= 4 rows, against int64 arithmetic (il2.XCheck). Fail: the sub-batch's rows go to the
                            # v9 tie path and il2 is off on the shard.
IL2_XCHECK_EVERY = int(os.environ.get("ANCHORK_IL2_XCHECK_EVERY", "16"))  # every n-th il2 sub-batch (1: every one; default 16 after cost test)
IL2_BUILD_GUARD = os.environ.get("ANCHORK_IL2_BUILD_GUARD", "1") != "0"
                            # R5-c: out of memory while building the int8 copy = il2 not used (was: an exception)
FP16_NORMAL_GUARD = os.environ.get("TWINFLAT_FP16_NORMAL_GUARD", "ready")
                            # "ready": every search call tests fp16_normal_ok of every shard in _ready()
                            # (the whole index goes to FAISS when a shard without an fp16 copy has subnormal fp16
                            # operands); "calibrate": only calibrate() tests it (991a4d33)
APRIORI_FLOOR = os.environ.get("TWINFLAT_APRIORI_FLOOR", "abs")
                            # BOUND = "apriori" only: "abs": dq = u ||q|| + sqrt(d) floor (sound for every
                            # ||q||); "scaled": the 991a4d33 formula (u + sqrt(d) floor) ||q||, UNSOUND for ||q|| < 1,
                            # kept only to attribute a difference
PINS = os.environ.get("ANCHORK_PINS", "enforce")
                            # twinflat/_pins.py (inside the engine hash) holds the md5 of the probe add-on, the
                            # probes, the props shim (source and binary) and the three CUDA libraries. "enforce": the
                            # shim is loaded only when it matches; calibrate() fails (index -> FAISS) and the emulator
                            # is not used when a pinned file differs or the installed probe hooks are not the pinned
                            # files; "record": verdict in the calibration record only; "off": not computed


def _devidx(dev):
    d = torch.device(dev) if not isinstance(dev, torch.device) else dev
    return d.index if d.index is not None else torch.cuda.current_device()


def free_reset(dev=None):
    """drop the snapshot of one device (all when dev is None): the next free_avail() queries the driver"""
    if dev is None:
        _FREE_SNAP.clear()
    else:
        _FREE_SNAP.pop(_devidx(dev), None)


def free_avail(dev):
    """bytes this process can still allocate on dev through torch: the driver's free memory plus the blocks torch's
    caching allocator holds unused. FREE_CACHE off: queried live (v9 behaviour)."""
    di = _devidx(dev)
    if not FREE_CACHE:
        return torch.cuda.mem_get_info(di)[0] + torch.cuda.memory_reserved(di) - torch.cuda.memory_allocated(di)
    a0 = _FREE_SNAP.get(di)
    if a0 is None:
        FREE_QUERIES[0] += 1
        a0 = _FREE_SNAP[di] = torch.cuda.mem_get_info(di)[0] + torch.cuda.memory_reserved(di)
    return max(0, a0 - torch.cuda.memory_allocated(di) - FREE_SLACK)


def _alloc_failure(e):
    """an allocation failure of FAISS (StandardGpuResources: alloc fail / cudaMalloc out of memory) or of torch"""
    if isinstance(e, getattr(torch, "OutOfMemoryError", ())):
        return True
    s = str(e)
    return ("alloc fail" in s or "out of memory" in s.lower() or "cudaErrorMemoryAllocation" in s
            or "TemporaryMemoryOverflow" in s)


def _log(*a):
    if LOG:
        print("[twinflat]", *a, file=sys.stderr, flush=True)


try:
    from . import _triton as _tk
    from ._triton import CandidateOverflow as _CO
    _HAVE_TRITON = True
    from . import _fused as _fk
except Exception as _e:  # noqa: BLE001
    _HAVE_TRITON = False
    _CO = type("_NoTritonOverflow", (Exception,), {})
    _log(f"Triton unavailable ({_e}); using the torch paths")


def _load_tieemu():
    """code/tieemu (FAISS's selection on certified scores); None when its library cannot be loaded"""
    try:
        import importlib.util
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tieemu", "tieemu.py")
        spec = importlib.util.spec_from_file_location("twinflat_tieemu_mod", path)
        mod = importlib.util.module_from_spec(spec)
        mod.TWINFLAT_PKG = __package__              # its _triton is this package's
        spec.loader.exec_module(mod)
        from ._tlock import serialise as _serialise
        _serialise(vars(mod))                       # its autotuned kernel under the launch lock
        mod.lib()
        return mod
    except Exception as e:  # noqa: BLE001
        _log(f"TieEmu unavailable ({e}); delegated rows use FAISS")
        return None


def _load_tieemu_for_tdtr():
    """the TieEmu module (its library holds FAISS's BlockSelectPair / incrementIndex used by TDTR)"""
    global _TIEEMU
    if _TIEEMU is None:
        _TIEEMU = _load_tieemu()
    if _TIEEMU is None:
        raise RuntimeError("libtieemu unavailable")
    return _TIEEMU


_PINS_FILES_OK = None       # the file part of the pins verdict (computed once per process, at the first use)


def pins_verdict():
    """twinflat/_pins.py against the files on disk (each read once per process) and the installed probe
    hooks. None when PINS = "off"."""
    if PINS == "off":
        return None
    from . import _pins
    return _pins.verdict(sys.modules[__name__])


def pins_ok():
    """False only when PINS = "enforce" and a pinned file or an installed probe hook is not the pinned one. After
    the first call: one cached flag and the hook identity test of _pins.hooks (dictionary lookups, no file access)."""
    global _PINS_FILES_OK
    if PINS != "enforce":
        return True
    from . import _pins
    if _PINS_FILES_OK is None:
        _PINS_FILES_OK = bool(_pins.check()["ok"])
    return _PINS_FILES_OK and bool(_pins.hooks(sys.modules[__name__])["ok"])


def emu_gemm_ok(shard):
    """GAPS G1: TieEmu's score GEMM may run on this shard only after its Assumption-1 probe passed (EMU_GEMM_GUARD)
    (r2, and only when the probe that gave the verdict is the pinned one)"""
    if EMU_GEMM_GUARD == "off":
        return True
    return bool((getattr(shard, "emu_gemm_probe", None) or {}).get("PASS") is True) and pins_ok()


def fp16_gate(index, shards, prec):
    """the fp16 operands of every tensor-core kernel must be normal or zero. A shard
    without an fp16 copy converts fp32 rows inside the kernels (XF32) and in _xchunk, unsnapped, so it may run only
    when no index element rounds to an fp16 subnormal (fp16_normal_ok). 991a4d33 tested that in calibrate() only;
    here every search call tests it, after the build_lowp() the shard's own search would run first (a no-op unless
    LOWP_COPY / PRECISION changed since the last call), so a later rebuild cannot pass unseen and CALIBRATE = False
    cannot skip it. Fail: the whole index is answered by FAISS (delegating rows would not be enough: the delegated
    paths read the same unsnapped rows). Cost per call: one tuple comparison and one attribute read per shard."""
    if shards is None or FP16_NORMAL_GUARD != "ready":
        return shards
    for s in shards:
        s.build_lowp(prec)
        if not getattr(s, "fp16_normal_ok", True):
            _log(f"GPU {s.devno}: {getattr(s, 'fp16_subnormal_elements', '?')} index elements round to fp16 "
                 f"subnormals and there is no fp16 copy to snap them in: searching with FAISS itself")
            index._shards = None; index.mode = "faiss"
            index.fp16_gate_fail = True
            torch.cuda.empty_cache()
            return None
    return shards


def _emu_bucket(k):
    """FAISS's BlockSelect bucket of k (BlockSelectFloat.cu)"""
    return 1 if k == 1 else next(b for b in (32, 64, 128, 256, 512, 1024, 2048) if k <= b)


def _theory_eps(d, Q, X, thr, triton):
    """per-side margin from the worst-case budget of the theory section (code/theory/bounds.py), floored by the
    fixed margins of the original implementation (3e-3 top-k, 1e-2 threshold, times max(1, Q X))"""
    import importlib.util
    global _THEORY
    if _THEORY is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "theory", "bounds.py")
        spec = importlib.util.spec_from_file_location("twinflat_theory_bounds", path)
        _THEORY = importlib.util.module_from_spec(spec); spec.loader.exec_module(_THEORY)
        _THEORY.ETA = max(_THEORY.ETA, _core.FP16_IN_FLOOR[_core.FP16_NORMAL])   # G3: the budget's absolute input floor
    b = _THEORY.budget(d, Q=max(Q, 1e-30), X=max(X, 1e-30))
    scale = max(1.0, Q * X)
    if thr is None:
        return max(_THEORY.min_eps_topk(b, 1.0), _THEORY.EPS_TOPK * scale)
    return max(_THEORY.min_eps_thr(b, 1.0, t=thr, triton=triton), _THEORY.EPS_THR * scale)


_THEORY = None
_EMU_LOCK = threading.Lock()   # TieEmu calls are serialised across replica threads
_TIEEMU = None                 # loaded on first use (_ready) when EMULATE != "off"


def _pad_dim(d):
    return -(-d // 32) * 32


def faiss_tiles(d, N, dev=0):
    """FAISS's bfKnn tiling (DistanceUtils.cuh chooseTileSize): query tile rows and index tile columns"""
    rows = 1024 if d <= 32 else 512
    mem = torch.cuda.get_device_properties(dev).total_memory
    target = (512 << 20) if mem <= (4 << 30) else (768 << 20) if mem <= (8 << 30) else (1 << 30)
    return rows, min(target // (2 * 4) // rows, N)


def faiss_segments(n, d):
    """row ranges inside which FAISS's query tiles restart: GpuIndex::search pages host queries of >= 256 MiB"""
    if n * d * 4 < FAISS_MIN_PAGED:
        return [(0, n)]
    page = FAISS_PAGE_BYTES // (4 * d)
    return [(a, min(page, n - a)) for a in range(0, n, page)]


def replica_parts(n, count):
    """IndexReplicas::search: contiguous chunks of ceil(n / count) rows"""
    per = -(-n // count) if n else 0
    return [np.arange(i * per, min((i + 1) * per, n)) if i * per < n else np.zeros(0, np.int64)
            for i in range(count)]


def quantize(v, prec, DP, scale=None):
    """v: (M x d) fp32 on GPU. Returns (low-precision M x DP, scale, ||deq - v|| per row).
    fp8: per-tensor scale (absmax / 448, or the given one); int8: per-row scale absmax / 127."""
    M, d = v.shape
    out = torch.zeros((M, DP), dtype=_DT[prec], device=v.device)
    # ||deq - v|| in fp64, rounded up (F4): exact differences, no underflow of tiny components
    if prec in ("fp16", "bf16"):
        out[:, :d] = fp16_normal(v.to(_DT[prec]))        # G3: fp16 operands normal or zero; dn is measured after it
        dn = norm64_up(out[:, :d].double() - v.double())
        return out, None, dn
    if prec == "fp8":
        s = scale if scale is not None else torch.clamp(v.abs().max().float() / _bounds.FP8_MAX, min=1e-30)
        out[:, :d] = (v / s).to(torch.float8_e4m3fn)
        dn = norm64_up(out[:, :d].double() * s.double() - v.double())
        return out, s.reshape(()).float(), dn
    if prec == "int8":
        s = torch.clamp(v.abs().amax(dim=1) / _bounds.INT8_MAX, min=1e-30)
        out[:, :d] = torch.round(v / s[:, None]).clamp_(-127, 127).to(torch.int8)
        dn = norm64_up(out[:, :d].double() * s.double()[:, None] - v.double())
        return out, s.float(), dn
    raise ValueError(prec)


PATHS = ("pass1", "tdtr", "tdtr_all", "emu", "fp64", "faiss", "il2", "il2_all")   # il2 = integer-L2 tile
# lists on tied rows (l2.py), il2_all = whole batches through them
# R6 counters, per call (last_stats) and accumulated (stats): rows_by_path[p] = rows answered by path p (sums to the
# queries of the call): pass1 = TwinFlat's pass 1 (rows fixed by their scores; fp64 mode: the fp64 fast path), tdtr =
# TDTR on delegated rows, tdtr_all = whole-batch TDTR, emu = TieEmu, fp64 = fp64 brute force, faiss = FAISS.
# faiss_rows_by_reason[r] (sums to rows_by_path["faiss"]): partial_tile, tdtr_probe, emu_probe, tdtr_left (rows TDTR
# did not answer), ties_other (tie rows FAISS answered without TDTR: TDTR off / unusable, emulator not chosen),
# emu_failure, nonfinite (non-finite / beyond-fp16 rows), overflow (candidate overflow / out of memory batches),
# fp64_oom, dispatch (hand-over), k_above_max, no_shards.
FAISS_REASONS = ("partial_tile", "tdtr_probe", "emu_probe", "tdtr_left", "ties_other", "emu_failure", "nonfinite",
                 "overflow", "fp64_oom", "dispatch", "k_above_max", "no_shards", "ragged_tile")
# ragged_tile = rows with a candidate in a ragged last column tile that calibrate() did not verify, answered by
# FAISS in the score-exact mode (in the byte-identical mode they are tie rows and keep the reasons above)


def _path(st, name, n):
    if st is not None and n:
        rb = st.setdefault("rows_by_path", {})
        rb[name] = rb.get(name, 0) + int(n)


class CandidateOverflow(RuntimeError):
    """too many candidates for one batch (e.g. an fp8 prefilter on data whose scores all lie inside the margin)"""


class FusedUnavailable(CandidateOverflow):
    """the fused top-k kernels failed to launch on this GPU (not an allocation failure); the shard switched to
    FUSED_FALLBACK and the batch is recomputed (handled like a candidate overflow: split, then the fallback kernel)"""


def _fused_failure(e):
    """an exception of the fused kernels that means "cannot run here" (e.g. Triton's TMA descriptor fill on a GPU
    without TMA: "Triton Error [CUDA]: operation not supported"), not an allocation failure"""
    return isinstance(e, Exception) and not _alloc_failure(e) and not isinstance(e, (KeyboardInterrupt, CandidateOverflow))


class UnprobedShape(CandidateOverflow):
    """a low-precision score GEMM descriptor failed (or, SHAPE_GUARD = "probed", never passed) the
    Assumption-1 probe; the batch is answered by FAISS (handled like a candidate overflow)"""


def _rows_class(m):
    """canonical row count of a guarded score GEMM: powers of two up to 256, then multiples of 512 up to 16384, then
    multiples of 4096 (padded rows are zero; each output element depends only on its own query row)"""
    if m <= 256:
        return max(16, 1 << (max(m, 1) - 1).bit_length())
    if m <= 16384:
        return -(-m // 512) * 512
    return -(-m // 4096) * 4096


def _pow2_floor(x):
    return 1 << (max(int(x), 1).bit_length() - 1)


class _Clock:
    def __init__(self, dev, st):
        self.dev, self.st, self.t = dev, st, time.perf_counter()

    def __call__(self, name):
        if PROFILE:
            torch.cuda.synchronize(self.dev)
        t = time.perf_counter()
        self.st[name] = self.st.get(name, 0.0) + t - self.t
        self.t = t


class _Shard:
    """one full copy of the index on one GPU (FAISS IndexReplicas style)"""

    def __init__(self, dev, X):
        self.dev = torch.device(f"cuda:{dev}")
        self.devno = dev
        self._gpu_name = torch.cuda.get_device_name(dev)
        self.N, self.d = X.shape
        self.DP = _pad_dim(self.d)
        self.NP = -(-self.N // CH_MAX) * CH_MAX
        with torch.cuda.device(self.dev):
            self.res = _faiss.StandardGpuResources()
            self.X32 = torch.empty((self.N, self.d), dtype=torch.float32, device=self.dev)
            step = 1 << 21
            for a in range(0, self.N, step):
                self.X32[a:a + step] = torch.from_numpy(np.ascontiguousarray(X[a:a + step]))
            xn = torch.cat([norm64_up(self.X32[a:a + step]) for a in range(0, self.N, step)])   # fp64, rounded up
            self.finite = bool(torch.isfinite(xn).all())
            self.absmax = max(float(self.X32[a:a + step].abs().max()) for a in range(0, self.N, step)) if self.N else 0.0
            self.xmax = float(xn.max()) if self.N else 0.0
            del xn
            self.tile_rows, self.tile_cols = faiss_tiles(self.d, self.N, dev)
            rem = self.N % self.tile_cols
            self.col_tail = self.N - rem if (self.N > self.tile_cols and rem) else self.N   # first column of a ragged tile
            self.col_tail_ok = True                  # set by calibrate()
            self.tail_min = 256                      # reported only; decisions use height_ok()
            self.heights = {}                        # partial-tile height m -> FAISS's m-row call has full-tile bits
            self._probe_q = None
            self.prec = None
            self.thr_buf = _tk.RowThreshold(self.dev) if _HAVE_TRITON else None
            self.calibration = None
            self.fidx = None
            self.fma_ok = False
            self.zero_canon = ZERO_SIGN != "keep"    # set by calibrate() (ZERO_SIGN = "auto")
            self.emu = None                          # TieEmu on this shard (built on first use)
            self.emu_ok = False                      # set by calibrate()
            self.emu_choice = {}                     # k bucket -> "emu" | "faiss" (EMULATE = "auto")
            self.emu_verified = {}                   # k bucket -> TieEmu bit-identical to FAISS on a sample (F6)
            self.tdtr_ok = False                     # set by calibrate() (TDTR self-check)
            self.tdtr_emu_tiles_ok = False           # TieEmu's tile pass gave FAISS's lists in that check
            self.tdtr_choice = {}                    # k bucket -> "tdtr" | "off" (TDTR = "auto")
            self.tdtr_verified = {}                  # k bucket -> TDTR bit-identical to FAISS on a sample
            self.tie_frac = {}                       # k bucket -> tie-row fraction of the last top-k batch
            self.pass1_rate = {}                     # k bucket -> seconds per row of the last pass-1 batch
            self.tdtr_rate = {}                      # k bucket -> seconds per row of TDTR at the probe
            self.rows_cost = {}                      # k bucket -> seconds per row of the last rows-mode call
            self.all_cost = {}                       # k bucket -> seconds per row of the last whole-batch TDTR batch
            self.all_state = {}                      # k bucket -> None | "warm" | "trial" | "on" | "off"
            self.all_losses = {}                     # k bucket -> consecutive whole batches slower than rows mode
            self.tdtr_last_rows = {}                 # k bucket -> rows handed to _fix_tdtr by the last call
            self._smp = {}                           # R6: this call's timing samples, read by GpuIndexFlatIP._decide
            # tdtr_choice, all_state and all_losses are shared by all replicas of an index (GpuIndexFlatIP._share):
            # decisions are taken once per call from every replica's samples (_decide) and hold for all of them
            self._call_rows = 0                      # rows of the current call on this shard

    # ── low-precision copy ──
    def build_lowp(self, prec):
        want_copy = LOWP_COPY is True or (LOWP_COPY == "auto" and not getattr(self, "force_nocopy", False))
        key = (prec, want_copy)
        if getattr(self, "lowp_key", None) == key:
            return
        self.i8f = prec == "int8f"
        prec = "int8" if prec == "int8f" else prec
        copy = want_copy or prec != "fp16"
        self.Xlp = None; self.xs = None; self.l1x = None; self._cbuf = None
        self.Xex16 = None
        torch.cuda.empty_cache()
        with torch.cuda.device(self.dev):
            self.Xlp = torch.zeros((self.NP, self.DP), dtype=_DT[prec], device=self.dev) if copy else None
            step = max(4096, min(1 << 21, (1 << 30) // (8 * max(self.DP, 1))))   # R4 PATCH: ~1 GiB fp64 temporaries per chunk
            scale = None
            if prec == "fp8":
                amax = max(float(self.X32[a:a + step].abs().max()) for a in range(0, self.N, step))
                scale = torch.tensor(max(amax / _bounds.FP8_MAX, 1e-30), dtype=torch.float32, device=self.dev)
            xs = torch.zeros(self.NP, dtype=torch.float32, device=self.dev) if prec == "int8" else None
            dmax = 0.0
            exact = prec in ("fp16", "bf16")
            l1x = torch.zeros(self.NP, dtype=torch.float32, device=self.dev) if self.i8f else None
            nsub = 0                                         # G3: index elements whose fp16 rounding is subnormal
            raw_exact = prec == "fp16"                       # fl16(x) == x for every element BEFORE the snap
            self.Xex16 = None
            for a in range(0, self.N, step):
                if prec == "fp16":
                    nsub += fp16_subnormal_count(self.X32[a:a + step])
                    if raw_exact:
                        raw_exact = bool(torch.equal(self.X32[a:a + step].to(torch.float16).float(), self.X32[a:a + step]))
                lp, s, dn = quantize(self.X32[a:a + step], prec, self.DP, scale)
                if copy:
                    self.Xlp[a:a + len(lp)] = lp
                if prec == "int8":
                    xs[a:a + len(lp)] = s
                    if self.i8f:                             # ||x^||_1 = s * sum |b_i|
                        l1x[a:a + len(lp)] = lp.float().abs().sum(1) * s
                dmax = max(dmax, float(dn.max()))
                if exact:                                    # exact elementwise test (F4): fl16(x) == x
                    exact = bool(torch.equal(lp[:, :self.d].float(), self.X32[a:a + step]))
                del lp, dn
            self.xs = scale if prec == "fp8" else xs
            self.l1x = l1x
            self.dxmax = dmax
            self.lowp_exact = exact                         # the low-precision copy equals the fp32 index exactly
            # G3: with a stored copy the subnormal elements were replaced (fp16_normal in quantize) and dxmax measures
            # it. Without a copy the kernels round fp32 rows in registers (XF32) and _xchunk converts plainly, so
            # subnormal operands would reach the tensor core: such a shard must not use the fast path (calibrate()).
            self.fp16_subnormal_elements = nsub
            self.fp16_normal_ok = bool(prec != "fp16" or nsub == 0 or copy or _core.FP16_NORMAL == "off")
            # an exact, unsnapped fp16 copy for the exact chains
            self.exact16_copy = {"built": False, "raw_exact": bool(raw_exact), "why": None}
            if prec == "fp16" and copy and not exact and raw_exact and self.N:
                need16 = self.NP * self.DP * 2
                torch.cuda.empty_cache()
                if EXACT16_COPY != "auto":
                    self.exact16_copy["why"] = "off"
                elif torch.cuda.mem_get_info(self.dev)[0] < need16 + RESERVE + FAISS_HEADROOM:
                    self.exact16_copy["why"] = "no room"
                else:
                    try:
                        xe = torch.zeros((self.NP, self.DP), dtype=torch.float16, device=self.dev)
                        ok16 = True
                        for a in range(0, self.N, step):
                            e = min(a + step, self.N)                # xe has NP >= N rows; slice to the real rows
                            xe[a:e, :self.d] = self.X32[a:e].to(torch.float16)
                            ok16 = ok16 and bool(torch.equal(xe[a:e, :self.d].float(), self.X32[a:e]))
                        if ok16:                            # every element: float(Xex16) == X32 (checked on the stored copy)
                            self.Xex16 = xe
                            self.exact16_copy.update(built=True, bytes=need16)
                        else:
                            self.exact16_copy["why"] = "not exact"
                        del xe
                    except RuntimeError as e16:
                        if not (isinstance(e16, torch.OutOfMemoryError) or _alloc_failure(e16)):
                            raise
                        self.Xex16 = None
                        self.exact16_copy["why"] = "out of memory"
                        torch.cuda.empty_cache()
            self.prec = prec
            self.lowp_key = key
            self.xsrc = self.Xlp if self.Xlp is not None else self.X32      # what the Triton kernels read
            torch.cuda.empty_cache()   # R4 PATCH: release the quantize() temporaries before FAISS / cuBLAS allocate
            self._free = torch.cuda.mem_get_info(self.dev)[0]
            free_reset(self.dev)

    def warm_kernels(self):
        """run the Triton kernels once on this GPU (autotuning, compilation) so that later multi-GPU searches never
        tune or compile concurrently from several threads; queries are zeros with an infinite threshold, at the
        batch size of real searches (the autotune key does not include the number of query rows)"""
        if not _HAVE_TRITON or self.prec not in ("fp16", "bf16"):
            return
        with torch.cuda.device(self.dev):
            q = torch.zeros((BATCH, self.DP), dtype=_DT[self.prec], device=self.dev)
            inf = torch.full((BATCH,), float("inf"), device=self.dev)
            try:
                self.thr_buf(q, self.xsrc, self.N, inf)
                for bn in (256, 128):
                    _tk.block_max(q, self.xsrc, self.N, bn)
            except Exception as e:  # noqa: BLE001
                if TOPK_KERNEL != "fused" or not _fused_failure(e):
                    raise
                self._triton_fail(e, "warm_kernels")           # the threshold path keeps its own rules
            if self._topk_kernel() == "fused":
                try:
                    for bn in sorted({effective_block(self.N, kk, FUSED_BN) for kk in (1, 10, 100, 1000) if kk <= self.N}):
                        if bn >= 16:
                            _fk.warm(q, self.xsrc, self.N, bn, plain=self._fa_plain_on())
                except Exception as e:  # noqa: BLE001
                    if not _fused_failure(e):
                        raise
                    self._fused_fail(e, "warm_kernels")
            torch.cuda.synchronize(self.dev)

    # ── v8: top-k kernel of this shard ──
    def _topk_kernel(self):
        """TOPK_KERNEL, or FUSED_FALLBACK once the fused kernels failed to run on this shard's GPU"""
        fb = getattr(self, "topk_fallback", None)
        return fb if (fb and TOPK_KERNEL == "fused") else TOPK_KERNEL

    def _fa_plain_on(self):
        """this shard's fused pass A is the plain one (TMA cannot run here; plain probe passed)"""
        return getattr(self, "fa_plain", None) is True

    def _fused_fail(self, e, where):
        plain = getattr(self, "fa_plain", None)
        if FUSED_PLAIN and plain is None and where in ("fused build probe", "warm_kernels"):
            # the TMA pass A cannot run; the plain pass A is next, once the add-on's probe passes
            self.fa_plain = "pending"
            self.fused_tma_error = {"where": where, "error": repr(e)[:400]}
            _log(f"fused TMA pass A cannot run on {self._gpu_name} ({where}: {repr(e)[:160]}): plain pass A next "
                 f"(after its probe)")
            return
        if plain is not None:
            self.fa_plain = False
        self.topk_fallback = FUSED_FALLBACK
        self.fused_error = {"where": where, "error": repr(e)[:400], "fallback": FUSED_FALLBACK}
        _log(f"fused top-k kernels cannot run on {self._gpu_name} ({where}: {repr(e)[:160]}): top-k kernel "
             f"{FUSED_FALLBACK} on this shard")

    def _triton_fail(self, e, where):
        """the Triton top-k kernels (fallback "triton") cannot run here either: cuBLAS top-k path ("torch")"""
        self.topk_fallback = "torch"
        self.triton_error = {"where": where, "error": repr(e)[:400], "fallback": "torch"}
        _log(f"Triton top-k kernels cannot run on {self._gpu_name} ({where}: {repr(e)[:160]}): top-k kernel torch "
             f"on this shard")

    def _triton_topk_check(self):
        """launch the kernels of the "triton" top-k path once (zero queries, infinite cut) at every block width it can
        use; True if they run"""
        bns = sorted({min(effective_block(self.N, kk, CH), 256) for kk in (1, 10, 100, 1000, MAX_K) if kk <= self.N})
        with torch.cuda.device(self.dev):
            q = torch.zeros((64, self.DP), dtype=_DT[self.prec], device=self.dev)
            inf = torch.full((64,), float("inf"), device=self.dev)
            for bn in bns:
                if bn >= 16:
                    _tk.block_max(q, self.xsrc, self.N, bn)
            self.thr_buf(q, self.xsrc, self.N, inf)
            torch.cuda.synchronize(self.dev)
        return [b for b in bns if b >= 16]

    def fused_check(self):
        """v8 calibrate() phase: launch the fused kernels once at every block width the top-k path can use (zero queries,
        infinite cut: no output). A failure that is not an allocation failure selects FUSED_FALLBACK."""
        out = {"requested": TOPK_KERNEL}
        if TOPK_KERNEL != "fused" or not _HAVE_TRITON or self.prec not in ("fp16", "bf16"):
            out["used"] = TOPK_KERNEL
            return out
        if getattr(self, "fa_plain", None) == "pending":    # no probe verdict for the plain pass A
            self._fused_fail(RuntimeError("plain pass A not probed (Assumption 1)"), "calibrate")
        if not getattr(self, "topk_fallback", None):
            bns = sorted({effective_block(self.N, kk, FUSED_BN) for kk in (1, 10, 100, 1000, MAX_K) if kk <= self.N})
            try:
                with torch.cuda.device(self.dev):
                    q = torch.zeros((64, self.DP), dtype=_DT[self.prec], device=self.dev)
                    for bn in bns:
                        if bn >= 16:
                            _fk.warm(q, self.xsrc, self.N, bn, plain=self._fa_plain_on())
                    torch.cuda.synchronize(self.dev)
                out.update(usable=True, used="fused", block_widths=[b for b in bns if b >= 16])
                if self._fa_plain_on():
                    out.update(pass_a="plain", tma_error=getattr(self, "fused_tma_error", None))
                return out
            except Exception as e:  # noqa: BLE001
                if not _fused_failure(e):
                    raise
                self._fused_fail(e, "calibrate")
        out.update(usable=False, **(getattr(self, "fused_error", None) or {}))
        if self.topk_fallback == "triton":
            try:
                out["triton_block_widths"] = self._triton_topk_check()
                out["triton_check"] = "ran"
            except Exception as e:  # noqa: BLE001
                if not _fused_failure(e):
                    raise
                self._triton_fail(e, "calibrate")
                out["triton_check"] = self.triton_error
        out["used"] = self._topk_kernel()
        return out

    # ── FAISS itself on our fp32 copy ──
    def height_ok(self, m):
        """does a FAISS call whose last query tile has m % tile_rows rows give that tile the full-tile bits?
        Verified per height on this index (lazily, cached): the cuBLAS kernel choice for small row counts is not
        monotone in m (e.g. m = 48, 64, 128 differ while m = 8 agrees at 16,384 columns)."""
        m = m % self.tile_rows
        if m == 0:
            return True
        if not self.col_tail_ok:
            return False
        if m not in self.heights:
            if self._probe_q is None:
                g = torch.Generator(device="cpu").manual_seed(54321)
                idx = torch.randperm(self.N, generator=g)[:min(self.tile_rows, self.N)].to(self.dev)
                self._probe_q = self.X32[idx].clone()
            q = self._probe_q
            if m > len(q):
                return False
            kk = min(64, self.N, MAX_K)
            try:
                Dm, Im = self.faiss_local(q[:m], kk)
                rm = torch.arange(m, device=self.dev).repeat_interleave(Im.shape[1]); cm = Im.flatten()
                om = torch.argsort(rm * self.N + cm)
                sm = self.exact_scores(q[:m], rm[om], cm[om])
                ok = bool(torch.equal(sm.view(torch.int32), Dm.flatten()[om].view(torch.int32)))
                if ok and self.col_tail < self.N and getattr(self, "_tail_q", None) is not None:
                    ok = self.tail_probe(self._tail_q[:m], kk)[0]          # the (m x w) corner (F5)
            except RuntimeError as e:        # no memory for the probe -> unverified, not cached
                if not _alloc_failure(e):    # (callers then pad to whole query tiles: FAISS's full-tile bits)
                    raise
                return False
            self.heights[m] = ok
        return self.heights[m]

    def tail_probe(self, q, kk):
        """FAISS with exactly these rows (one call, no padding) vs the full-tile re-score bits on every returned
        pair; returns (all equal, number of pairs in the ragged column tile). On the ragged tile only when
        CALIB_TILE_LOCAL (faiss_local(tail=True)): the GEMM under test is the (len(q) x w) one"""
        Dm, Im = self.faiss_local(q, kk, tail=True)
        m = len(q)
        rm = torch.arange(m, device=self.dev).repeat_interleave(Im.shape[1]); cm = Im.flatten()   # w < kk: w columns
        om = torch.argsort(rm * self.N + cm)
        sm = self.exact_scores(q, rm[om], cm[om])
        ok = bool(torch.equal(sm.view(torch.int32), Dm.flatten()[om].view(torch.int32)))
        return ok, int((cm >= self.col_tail).sum())

    def build_faiss_index(self, X):
        """a FAISS GpuIndexFlatIP replica on this GPU, used to answer delegated rows"""
        with torch.cuda.device(self.dev):
            cfg = _faiss.GpuIndexFlatConfig(); cfg.device = self.devno
            self.fidx = _faiss.GpuIndexFlatIP(self.res, self.d, cfg)
            self.fidx.add(X)
        free_reset(self.dev)

    def faiss_rows(self, q, k, pad=True):
        """FAISS on this shard (its GpuIndexFlatIP replica, or bfKnn -- the routine behind GpuIndexFlat.search -- on
        the fp32 copy), padded to whole query tiles (pad=True) or with exactly these rows (pad=False: reproduces a
        partial tile of FAISS's own call). an allocation failure of the call is handled by
        _faiss_rows_oom (FAISS_OOM), which returns FAISS's bytes or raises."""
        n = len(q)
        if n == 0:
            return (torch.zeros((0, k), dtype=torch.float32, device=self.dev),
                    torch.zeros((0, k), dtype=torch.int64, device=self.dev))
        tr = self.tile_rows
        if not pad:
            m = n
        elif DELEGATE_PAD == "tile":
            m = max(tr, -(-n // tr) * tr)
        else:                               # a verified partial-tile height is scored like a full tile
            m = n if self.height_ok(n) else max(tr, -(-n // tr) * tr)
        try:
            return self._faiss_rows_call(q, k, n, m)
        except RuntimeError as e:           # torch.OutOfMemoryError is a RuntimeError too
            if FAISS_OOM == "raise" or not _alloc_failure(e):
                raise
            return self._faiss_rows_oom(q, k, n, m, e)

    def _faiss_rows_call(self, q, k, n, m):
        """the FAISS call of faiss_rows: n real rows padded with zero rows to m"""
        if self.fidx is not None:
            qh = q.cpu().numpy() if torch.is_tensor(q) else np.ascontiguousarray(q, dtype=np.float32)
            if m > n:
                qh = np.concatenate([qh, np.zeros((m - n, self.d), np.float32)])
            try:
                Dh, Ih = self.fidx.search(qh, k)
            except RuntimeError:                     # FAISS temp memory held by torch's cache: release and retry
                torch.cuda.empty_cache()
                Dh, Ih = self.fidx.search(qh, k)
            return torch.from_numpy(Dh[:n]).to(self.dev), torch.from_numpy(Ih[:n]).to(self.dev)
        with torch.cuda.device(self.dev):
            qt = torch.zeros((m, self.d), dtype=torch.float32, device=self.dev)
            if n:
                qt[:n] = q if torch.is_tensor(q) else torch.from_numpy(np.ascontiguousarray(q, dtype=np.float32))
            Dt, It = self._bfknn(qt, k)
            return Dt[:n], It[:n]

    # ── FAISS out of memory on the delegation path ──
    def _oom_counters(self):
        if getattr(self, "faiss_oom", None) is None:
            self.faiss_oom = {"events": 0, "retry_ok": 0, "tiled_calls": 0, "tiled_rows": 0, "tiled_k": [],
                              "tiled_seconds": 0.0, "check": None, "raised": 0}
        return self.faiss_oom

    def _release_faiss_temp(self):
        """free the FAISS temporary memory TwinFlat holds beside the shard's own resources: TDTR's pooled resources
        (from now on TDTR's tile calls use the shard's own resources: same lists, Lemma 6), TieEmu's ragged-tile
        resources, torch's cache"""
        import gc
        pool = getattr(self, "_tdtr_pool", None)
        if pool and any(r is not self.res for r in pool):
            for r_ in pool:
                r_.syncDefaultStreamCurrentDevice()
            self._tdtr_pool = [self.res]
            del pool, r_
        if self.emu is not None and getattr(self.emu, "_fres", None) is not None:
            self.emu._fres = None
        gc.collect()
        torch.cuda.synchronize(self.dev)
        torch.cuda.empty_cache()
        free_reset(self.dev)

    def _faiss_tiles_why(self, k, m, host_paged=False):
        """None if the column-tile route reproduces FAISS's call of m rows at k on this shard, else the reason"""
        TC = self.tile_cols
        nT = -(-self.N // TC)
        if nT < 2:
            return "one column tile (FAISS's call is already one tile)"
        if not (self.fma_ok and self.col_tail_ok):
            return "calibration: fma_ok / col_tail_ok not established"
        if self.N % TC and self.N % TC < k:
            return "ragged last column tile narrower than k"
        if k > 2048:
            return "k > 2048"
        h = m % self.tile_rows
        if h and not (self.col_tail_ok and self.heights.get(h) is True):     # cached verdicts only: height_ok()
            return f"partial query tile of {h} rows at an unverified height"  # itself calls FAISS (re-entry)
        if host_paged:
            return "replica call would page host queries"
        if not self._tiles_lib_ok():
            return "FAISS pair pass library unavailable"
        return None

    def _tiles_lib_ok(self):
        try:
            _tdtr._tieemu_lib()
            return True
        except Exception:  # noqa: BLE001
            return False

    def _pair_tiles(self, OK, OV, k, nT, qb):
        """FAISS's incrementIndex + BlockSelectPair over per-tile lists (inner product: libtieemu, exact keys)"""
        return _tdtr.pair_pass(self, OK, OV, k, self.tile_cols, nT, qb)

    def _faiss_tiled(self, qt, k, n):
        """FAISS's answer for rows [0, n) of the call whose query matrix is qt (m >= n rows, zero padding at the end):
        for each of the call's query tiles (rows [a, a + tile_rows) of qt, so the same heights as FAISS's call), bfKnn
        on every column tile alone (tile-relative ids, the tile's BlockSelect list), then FAISS's pair pass over the
        lists of the real rows. Rows in flight are sized from the free memory (a smaller set recomputes the tile
        calls of its query tile: same GEMM shape, same lists)."""
        TR, TC = self.tile_rows, self.tile_cols
        nT = -(-self.N // TC)
        m = len(qt)
        D = torch.empty((n, k), dtype=torch.float32, device=self.dev)
        I = torch.empty((n, k), dtype=torch.int64, device=self.dev)
        per_row = nT * k * 12 * 2 + k * 12
        for a in range(0, n, TR):
            b = min(m, a + TR)
            qtile = qt[a:b].contiguous()
            r1 = min(n, b)
            free = free_avail(self.dev)
            sub = max(1, min(r1 - a, int(FAISS_OOM_FRACTION * free - (3 << 29)) // per_row))
            s0 = a
            while s0 < r1:
                s1 = min(r1, s0 + sub)
                try:
                    OK = torch.empty((s1 - s0, nT * k), dtype=torch.float32, device=self.dev)
                    OV = torch.empty((s1 - s0, nT * k), dtype=torch.int64, device=self.dev)
                    for t in range(nT):
                        c0 = t * TC
                        Dt, It = self._bfknn(qtile, k, ncols=min(self.N, c0 + TC) - c0, col0=c0)
                        OK[:, t * k:(t + 1) * k] = Dt[s0 - a:s1 - a]
                        OV[:, t * k:(t + 1) * k] = It[s0 - a:s1 - a]
                        del Dt, It
                    Db, Ib = self._pair_tiles(OK, OV, k, nT, qt[s0:s1].contiguous())
                    D[s0:s1], I[s0:s1] = Db, Ib
                    del OK, OV, Db, Ib
                except RuntimeError as e:
                    if not _alloc_failure(e) or sub == 1:
                        raise
                    OK = OV = None
                    torch.cuda.synchronize(self.dev); torch.cuda.empty_cache(); free_reset(self.dev)
                    sub = max(1, sub // 2)
                    continue
                s0 = s1
        torch.cuda.synchronize(self.dev)
        return D, I

    def _faiss_rows_oom(self, q, k, n, m, err):
        ev = self._oom_counters()
        ev["events"] += 1
        if getattr(self, "_in_oom", False):          # a FAISS call made while handling one (e.g. a height probe)
            ev["raised"] += 1
            raise RuntimeError("TwinFlat: FAISS out of memory inside the out-of-memory handling") from err
        self._in_oom = True
        try:
            return self._faiss_rows_oom_body(q, k, n, m, err, ev)
        finally:
            self._in_oom = False

    def _faiss_rows_oom_body(self, q, k, n, m, err, ev):
        _log(f"FAISS out of memory on the delegation path (gpu {self.devno}, {n} rows, k={k}): {str(err)[:160]}")
        self._release_faiss_temp()
        try:
            out = self._faiss_rows_call(q, k, n, m)
            ev["retry_ok"] += 1
            _log("  same FAISS call after releasing TwinFlat's FAISS temporary memory: ok")
            return out
        except RuntimeError as e2:
            if not _alloc_failure(e2):
                raise
            err = e2
        host_paged = self.fidx is not None and m * self.d * 4 >= FAISS_MIN_PAGED
        why = "FAISS_OOM = retry" if FAISS_OOM != "tiles" else self._faiss_tiles_why(k, m, host_paged)
        if why is None and ev["check"] is None:
            ev["check"] = self._faiss_tiles_check(q, k, m)
        if why is None and not ev["check"].get("ok"):
            why = f"first-use bit check of the column-tile route failed ({ev['check']})"
        if why is not None:
            ev["raised"] += 1
            raise RuntimeError(f"TwinFlat: FAISS out of memory on the delegation path and the column-tile route is "
                               f"not available ({why})") from err
        with torch.cuda.device(self.dev):
            qt = torch.zeros((m, self.d), dtype=torch.float32, device=self.dev)
            qt[:n] = q if torch.is_tensor(q) else torch.from_numpy(np.ascontiguousarray(q, dtype=np.float32))
            t0 = time.perf_counter()
            D, I = self._faiss_tiled(qt, k, n)
            ev["tiled_seconds"] += time.perf_counter() - t0
        ev["tiled_calls"] += 1
        ev["tiled_rows"] += n
        if k not in ev["tiled_k"]:
            ev["tiled_k"].append(k)
        _log(f"  column-tile route (FAISS per tile + FAISS's pair pass): {n} rows, k={k}, "
             f"{time.perf_counter() - t0:.2f} s")
        return D, I

    def _faiss_tiles_check(self, q, k, m):
        """first use on this shard: the column-tile route against FAISS's own call at k = min(k, FAISS_OOM_CHECK_K)
        on (up to one query tile of) the rows of the failing call (D bits and I)"""
        kc = min(k, FAISS_OOM_CHECK_K)
        n = min(len(q), self.tile_rows)
        mc = m if m <= self.tile_rows else self.tile_rows      # whole tile, or the call's own (verified) height
        qs = q[:n]
        try:
            D0, I0 = self._faiss_rows_call(qs, kc, n, mc)
        except RuntimeError as e:
            if not _alloc_failure(e):
                raise
            return {"ok": False, "k": kc, "rows": n, "why": "FAISS's own check call does not fit either"}
        qt = torch.zeros((mc, self.d), dtype=torch.float32, device=self.dev)
        qt[:n] = qs if torch.is_tensor(qs) else torch.from_numpy(np.ascontiguousarray(qs, dtype=np.float32))
        D1, I1 = self._faiss_tiled(qt, kc, n)
        same = bool(torch.equal(D0.view(torch.int32), D1.view(torch.int32)) and torch.equal(I0, I1))
        _log(f"  column-tile route first-use check (gpu {self.devno}, k={kc}, {n} rows): "
             f"{'identical to FAISS' if same else 'MISMATCH'}")
        return {"ok": same, "k": kc, "rows": n}

    def _bfknn(self, qt, k, ncols=None, col0=0):
        """FAISS bfKnn of qt against index rows [col0, col0 + ncols) (default: all); returned ids are tile-relative"""
        m = len(qt)
        nv = self.N - col0 if ncols is None else int(ncols)
        Dt = torch.empty((m, k), dtype=torch.float32, device=self.dev)
        It = torch.empty((m, k), dtype=torch.int64, device=self.dev)
        a = _faiss.GpuDistanceParams()
        a.metric = _faiss.METRIC_INNER_PRODUCT; a.k = k; a.dims = self.d
        a.vectors = _faiss.cast_integer_to_void_ptr(self.X32[col0:].data_ptr()); a.vectorsRowMajor = True
        a.vectorType = _faiss.DistanceDataType_F32; a.numVectors = nv
        a.queries = _faiss.cast_integer_to_void_ptr(qt.data_ptr()); a.queriesRowMajor = True
        a.queryType = _faiss.DistanceDataType_F32; a.numQueries = m
        a.outDistances = _faiss.cast_integer_to_float_ptr(Dt.data_ptr())
        a.outIndicesType = _faiss.IndicesDataType_I64
        a.outIndices = _faiss.cast_integer_to_void_ptr(It.data_ptr())
        a.device = self.devno
        torch.cuda.synchronize(self.dev)              # FAISS runs on its own stream
        try:
            _faiss.bfKnn(self.res, a)
        except RuntimeError:                          # FAISS temp memory held by torch's cache: release and retry
            torch.cuda.empty_cache()
            _faiss.bfKnn(self.res, a)
        torch.cuda.synchronize(self.dev)
        return Dt, It

    def _ip_bfknn(self):
        """this shard's FAISS calls are the inner-product bfKnn above (the L2 shard overrides _bfknn: its probes keep
        the whole-index calls)"""
        return type(self)._bfknn is _Shard._bfknn

    def faiss_local(self, q, k, tail=False):
        """FAISS with exactly these rows (no padding: a call whose only, partial query tile has len(q) rows) on one
        column tile: the first full tile [0, tile_cols) (tail=False) or the ragged last tile [col_tail, N)
        (tail=True); global column ids. The whole index when CALIB_TILE_LOCAL is off or the index has a single
        column tile (that is then the tile FAISS's own call runs)."""
        if not CALIB_TILE_LOCAL or self.N <= self.tile_cols or not self._ip_bfknn():
            return self.faiss_rows(q, k, pad=False)
        c0, c1 = (self.col_tail, self.N) if tail else (0, self.tile_cols)
        if c1 <= c0:
            return self.faiss_rows(q, k, pad=False)
        with torch.cuda.device(self.dev):
            qt = q.contiguous() if torch.is_tensor(q) else torch.from_numpy(np.ascontiguousarray(q, dtype=np.float32)).to(self.dev)
            Dt, It = self._bfknn(qt, min(k, c1 - c0), ncols=c1 - c0, col0=c0)
            return Dt, torch.where(It >= 0, It + c0, It)

    def faiss_probe(self, q, k):
        """FAISS (bfKnn) on the first full column tile only (columns [0, tile_cols)), q padded to whole query tiles:
        the GEMM of a full (tile_rows x tile_cols) tile, i.e. the kernel of every full tile of the whole index, at
        1 / (number of column tiles) of the cost. Whole index when it has a single column tile."""
        if not CALIB_PROBE_ONE_TILE or self.N <= self.tile_cols or not self._ip_bfknn():
            return self.faiss_rows(q, k)
        n, tr = len(q), self.tile_rows
        m = max(tr, -(-n // tr) * tr)
        with torch.cuda.device(self.dev):
            qt = torch.zeros((m, self.d), dtype=torch.float32, device=self.dev)
            qt[:n] = q
            Dt, It = self._bfknn(qt, min(k, self.tile_cols), ncols=self.tile_cols)
            return Dt[:n], It[:n]

    # ── exact re-scoring ──
    def exact_scores(self, q32, r, c, mode=None):
        """fp32 scores of pairs (r, c), r sorted ascending, with FAISS's SGEMM bits (sign of zero by zero_canon)"""
        s = self._exact_scores(q32, r, c, mode)
        return canon_zero(s) if self.zero_canon else s

    def _exact_scores(self, q32, r, c, mode=None):
        mode = mode or RESCORE
        if mode == "fma" or (mode == "auto" and self.fma_ok):
            return _tk.rescore_fma(q32.contiguous(), self.X32, r, c)
        s = torch.empty(len(r), dtype=torch.float32, device=self.dev)
        if not len(r):
            return s
        rows = torch.unique(r)
        lo_all = torch.searchsorted(r, rows).tolist()
        hi_all = torch.searchsorted(r, rows, right=True).tolist()
        for b0 in range(0, len(rows), QB):
            rb = rows[b0:b0 + QB]
            lo, hi = lo_all[b0], hi_all[min(b0 + QB, len(rows)) - 1]
            cb, rr = c[lo:hi], r[lo:hi]
            u = torch.unique(cb)
            w = max(WC, -(-len(u) // 4096) * 4096)
            cols = torch.zeros(w, dtype=torch.long, device=self.dev); cols[:len(u)] = u
            qrows = torch.zeros(QB, dtype=torch.long, device=self.dev); qrows[:len(rb)] = rb
            S = q32[qrows] @ self.X32[cols].T
            s[lo:hi] = S[torch.searchsorted(rb, rr), torch.searchsorted(u, cb)]
        return s

    # ── low-precision scores of one column chunk ──
    def _xchunk(self, c0, c1):
        """low-precision index rows [c0, c1): the stored copy, or (no copy) fp32 rows rounded into a reused buffer"""
        if self.Xlp is not None:
            return self.Xlp[c0:c1]
        w = c1 - c0
        if self._cbuf is None or self._cbuf.shape[0] < w:
            self._cbuf = torch.zeros((w, self.DP), dtype=torch.float16, device=self.dev)
        buf = self._cbuf[:w]
        hi = min(c1, self.N)
        if hi > c0:
            buf[:hi - c0, :self.d] = self.X32[c0:hi]
        if hi - c0 < w:
            buf[max(0, hi - c0):] = 0
        return buf

    def _shape_check(self, key, run, A_shape, B_shape, out):
        """call-width probe: the Assumption-1 verdict of this GEMM descriptor (cached), probing it now when
        SHAPE_GUARD = "probe" and it is new; raises UnprobedShape unless it passed"""
        v = _SHAPE_CACHE.get(key)
        if v is None:
            if SHAPE_GUARD != "probe":
                raise UnprobedShape(f"score GEMM {key[1:5]} not probed (SHAPE_GUARD = {SHAPE_GUARD!r})")
            with _SHAPE_LOCK:
                v = _SHAPE_CACHE.get(key)
                if v is None:
                    t0 = time.perf_counter()
                    v = dict(SHAPE_PROBE(self, key, run, A_shape, B_shape, out))
                    torch.cuda.synchronize(self.dev)
                    v["seconds"] = time.perf_counter() - t0
                    _SHAPE_CACHE[key] = v
                    SHAPE_EVENTS.append({"key": [str(x) for x in key], "PASS": bool(v.get("PASS")),
                                         "seconds": v["seconds"]})
                    _log(f"score GEMM {key[1:5]}: Assumption-1 probe {'PASS' if v.get('PASS') else 'FAIL'} "
                         f"({v['seconds']*1e3:.0f} ms)")
        if not v.get("PASS"):
            raise UnprobedShape(f"score GEMM {key[1:5]} failed the Assumption-1 probe")

    def _guarded_gemm(self, qlp, Xc):
        """qlp @ Xc.T in canonical, probed shapes: rows padded to _rows_class, column sub-chunks of SHAPE_W0 written
        into one output (leading dimension = the chunk width); every descriptor checked by _shape_check"""
        M, DP = qlp.shape
        W = Xc.shape[0]
        Mp = _rows_class(M)
        if Mp > M:
            qp = torch.zeros((Mp, DP), dtype=qlp.dtype, device=qlp.device)
            qp[:M] = qlp
        else:
            qp = qlp.contiguous()
        S = torch.empty((Mp, W), dtype=qlp.dtype, device=qlp.device)
        run = lambda A, B, out: torch.matmul(A, B.T, out=out)          # noqa: E731  (the call probed and used)
        flags = (bool(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction),
                 bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
                 bool(torch.backends.cuda.matmul.allow_tf32))
        w0 = SHAPE_W0_SMALL if Mp <= SHAPE_SMALL_ROWS else SHAPE_W0
        for a in range(0, W, w0):
            b = min(W, a + w0)
            Xs = Xc[a:b]
            out = S[:, a:b]
            key = (self._gpu_name, Mp, b - a, DP, S.stride(0), Xs.stride(0), str(qlp.dtype), flags, torch.__version__,
                   torch.version.cuda)
            if key not in _SHAPE_CACHE or not _SHAPE_CACHE[key].get("PASS"):
                self._shape_check(key, run, (Mp, DP), (b - a, DP), out)
            run(qp, Xs, out)
        return S[:M] if Mp > M else S

    def _score(self, qlp, qs, c0, c1):
        Xc = self._xchunk(c0, c1)
        p = self.prec
        if p in ("fp16", "bf16") and SHAPE_GUARD != "off" and SHAPE_PROBE is not None:
            S = self._guarded_gemm(qlp, Xc)
        elif p in ("fp16", "bf16"):
            M = qlp.shape[0]
            if 0 < M < LOWP_ROWS_MIN:                       # never a one-row (or < 16-row) low-precision GEMM
                qp = torch.zeros((LOWP_ROWS_MIN, qlp.shape[1]), dtype=qlp.dtype, device=qlp.device)
                qp[:M] = qlp
                S = (qp @ Xc.T)[:M]
            else:
                S = qlp @ Xc.T
        elif p == "fp8":
            S = torch._scaled_mm(qlp, Xc.t(), scale_a=qs, scale_b=self.xs, out_dtype=torch.float16,
                                 use_fast_accum=False)
        else:
            S = torch._int_mm(qlp, Xc.t()).float()
            S.mul_(qs[:, None]); S.mul_(self.xs[c0:c1][None, :])
        if c1 > self.N:
            S[:, max(0, self.N - c0):] = float("-inf")
        return S

    def _colch(self, Bp):
        # live free memory (the FAISS fallback index and TieEmu allocate after build_lowp measured _free), plus
        # blocks the caching allocator holds but does not use
        free = free_avail(self.dev)
        w = int(free * MEM_FRACTION) // (max(Bp, 1) * _SCORE_BYTES[self.prec]) // CH_MAX * CH_MAX
        if SHAPE_GUARD != "off" and SHAPE_PROBE is not None:
            w = CH_MAX * _pow2_floor(max(w, CH_MAX) // CH_MAX)       # few distinct chunk widths
        return max(CH_MAX, min(self.NP, w))

    @staticmethod
    def _select(S, Bp, ch, thr_c, c0, mx=None):
        """pairs with score >= thr inside one chunk, scanning only blocks whose maximum reaches thr"""
        V = S.view(Bp, -1, ch)
        if mx is None:
            mx = V.amax(2)
        br, bb = torch.nonzero(mx >= thr_c[:, None], as_tuple=True)
        sub = V[br, bb]
        hr, hc = torch.nonzero(sub >= thr_c[br][:, None], as_tuple=True)
        return br[hr], c0 + bb[hr] * ch + hc, sub[hr, hc]

    def _cast_thr(self, thr, S_dtype):
        """the fp32 cut (already rounded down from fp64) in the score format, rounded DOWN (F3): with scores in that
        format, {s >= cut} is then a superset of {s >= the exact cut}. (Round-to-nearest would also be sound, since
        scores take only representable values; rounding down makes the code match Theorem 2 without that argument.)"""
        return lowp_down(thr, S_dtype) if S_dtype != torch.float32 else thr

    @staticmethod
    def _cut(tau, m2):
        """tau - m2 formed in fp64 rounded toward -inf (one nextafter after the round-to-nearest subtraction) and
        then rounded down to fp32 (F2): the result is <= the exact tau - m2 (tau: fp32/fp16 tensor, m2: fp64)"""
        return cut_down(tau, m2)

    def cand_topk_torch(self, qlp, qs, k, m2, clock):
        Bp = qlp.shape[0]
        ch = effective_block(self.N, k, CH)
        colch = self._colch(Bp)
        sdt = torch.float32 if self.prec == "int8" else torch.float16 if self.prec != "bf16" else torch.bfloat16
        if colch >= self.NP:
            S = self._score(qlp, qs, 0, self.NP); clock("score")
            mx = S.view(Bp, -1, ch).amax(2)
            tau = torch.topk(mx, k, dim=1).values[:, -1].float()
            clock("blockmax")
            r, c, v = self._select(S, Bp, ch, self._cast_thr(self._cut(tau, m2), sdt), 0, mx)
            del S, mx
            clock("select")
            return r, c, v, ch
        if TOPK_PASSES == 2:
            mxs = []
            for c0 in range(0, self.NP, colch):
                S = self._score(qlp, qs, c0, min(c0 + colch, self.NP))
                mxs.append(S.view(Bp, -1, ch).amax(2)); del S
            clock("score")
            mx = torch.cat(mxs, 1); del mxs
            thr = self._cast_thr(self._cut(torch.topk(mx, k, dim=1).values[:, -1].float(), m2), sdt)
            hit_blocks = (mx >= thr[:, None])
            nbc = colch // ch
            rs, cs, vs = [], [], []
            for ci, c0 in enumerate(range(0, self.NP, colch)):
                hb = hit_blocks[:, ci * nbc:(ci + 1) * nbc]
                if not bool(hb.any()):
                    continue
                S = self._score(qlp, qs, c0, min(c0 + colch, self.NP))
                r_, c_, v_ = self._select(S, Bp, ch, thr, c0, mx[:, ci * nbc:(ci + 1) * nbc])
                rs.append(r_); cs.append(c_); vs.append(v_); del S
            clock("select")
            return torch.cat(rs), torch.cat(cs), torch.cat(vs), ch
        # single pass. Soundness rests on Lemma 3 in its general form: if K distinct real columns have s^ >= tau',
        # then s_(K) >= tau' - E, so every column with s >= s_(K) has s^ >= tau' - 2E >= cut(tau'). Each running
        # tau_run below is attained by K distinct real columns of the chunks seen so far (the K-th largest block
        # maximum over distinct blocks, or, while fewer than K blocks have been seen, the K-th largest single score
        # of this chunk, which may EXCEED the final tau -- it is not a lower bound of it, and need not be). Hence
        # every chunk's cut is valid on its own: no true candidate of that chunk is dropped. The final filter
        # against the cut of the final tau (also attained by K distinct columns) only removes surplus pairs.
        top = None
        rs, cs, vs = [], [], []
        for c0 in range(0, self.NP, colch):
            S = self._score(qlp, qs, c0, min(c0 + colch, self.NP))
            clock("score")
            mx = S.view(Bp, -1, ch).amax(2)
            top = mx if top is None else torch.cat([top, mx], 1)
            if top.shape[1] >= k:
                top = torch.topk(top, k, dim=1).values
                tau_run = top[:, -1].float()
            else:                                    # fewer than k blocks so far: k-th largest single score
                tau_run = torch.topk(S, min(k, S.shape[1]), dim=1).values[:, -1].float()
            clock("blockmax")
            r_, c_, v_ = self._select(S, Bp, ch, self._cast_thr(self._cut(tau_run, m2), sdt), c0, mx)
            rs.append(r_); cs.append(c_); vs.append(v_)
            del S, mx
            clock("select")
        thr = self._cast_thr(self._cut(top[:, -1].float(), m2), sdt)
        r, c, v = torch.cat(rs), torch.cat(cs), torch.cat(vs)
        keep = v >= thr[r]
        clock("select")
        return r[keep], c[keep], v[keep], ch

    def _tscale(self, qs):
        return float(qs) * float(self.xs) if self.prec == "fp8" else 1.0

    def cand_topk_triton(self, qlp, qs, k, m2, clock):
        ch = effective_block(self.N, k, CH)
        BN = min(ch, 256)
        blk = _tk.block_max(qlp, self.xsrc, self.N, BN, self._tscale(qs))
        g = ch // BN
        if g > 1:
            nb = blk.shape[1]
            pad = (-nb) % g
            if pad:
                blk = torch.cat([blk, torch.full((len(blk), pad), float("-inf"), device=self.dev)], 1)
            blk = blk.view(len(blk), -1, g).amax(2)
        tau = torch.topk(blk, k, dim=1).values[:, -1]
        clock("score")
        _tk.TILE_ATOMIC = TILE_ATOMIC is True or (TILE_ATOMIC == "auto" and k >= 32)
        _tk.COMPACT = 0                          # top-k path: the earlier compaction (not part of the self-join change)
        r, c = self.thr_buf(qlp, self.xsrc, self.N, self._cut(tau, m2).contiguous(), self._tscale(qs))
        clock("select")
        return r, c, None, ch

    def cand_topk_fused(self, qlp, qs, k, m2, clock, st):
        """pass 1: _fused.fused_topk (block maxima in the GEMM epilogue, cut, sparse second pass). m2 is
        2 x the per-row margin, built from E_thr (fp32 accumulators; search() passes the fp32-output bound)"""
        BN = effective_block(self.N, k, FUSED_BN)
        if getattr(self, "fused_buf", None) is None:
            self.fused_buf = _fk.SparseBuf(self.dev)
        r, c, over = _fk.fused_topk(qlp, self.xsrc, self.N, k, m2, cut_down, self.fused_buf, BN, self._tscale(qs), st,
                                    plain=self._fa_plain_on())
        self._fused_over = over if bool(over.any()) else None
        clock("score")
        return r, c, None, BN

    def _density(self, qlp, qs, thr_rows):
        """estimated candidates per query row: low-precision scores of <= 256 rows against a 1/64 column sample"""
        with torch.no_grad():                    # every 64th index row, in chunks (small memory footprint)
            m = min(len(qlp), 256)
            step = 64
            qf = qlp[:m, :self.d].float() * (qs[:m, None] if self.prec == "int8" else
                                              (qs if self.prec == "fp8" else 1.0))
            thr_m = thr_rows[:m, None].float()
            cnt = 0.0
            for a in range(0, self.N, 1 << 22):
                xs = self.X32[a:min(a + (1 << 22), self.N):step]
                cnt += float((qf @ xs.T >= thr_m).sum())
            dens = cnt / max(m, 1) * step
        return dens

    def cand_thr(self, qlp, qs, thr_rows, clock, i8=None, col0=0):
        """pairs with low-precision score >= thr_rows[row] (i8: fused int8 filter with per-pair bounds), columns
        [col0, N) only (col0 > 0: upper-triangle self-join, see selfjoin.py)"""
        if i8 is not None:
            if col0:
                raise ValueError("col0 > 0 is not supported with int8f")
            if _HAVE_TRITON:
                _tk.TILE_ATOMIC = TILE_ATOMIC is True
                _tk.COMPACT = 0
            r, c = self.thr_buf(qlp, self.Xlp, self.N, thr_rows.contiguous(), i8=i8)
            clock("score")
            return r, c, None
        use_triton = THR_KERNEL == "triton"
        need_dens = THR_KERNEL == "auto" or (THR_KERNEL == "triton" and TILE_ATOMIC == "auto" and COMPACT == "released")
        if need_dens:
            # (C5 fix) the density was computed only under THR_KERNEL = "auto", so with the fused kernel forced,
            # TILE_ATOMIC = "auto" always resolved to False (one acq_rel atomic per hit)
            dens = self._density(qlp, qs, thr_rows)
            self.last_density = dens
            if THR_KERNEL == "auto":
                use_triton = dens < THR_DENSE
        self.last_thr_path = "fused" if (use_triton and _HAVE_TRITON and self.prec != "int8") else "cublas"
        if _HAVE_TRITON:
            _tk.TILE_ATOMIC = TILE_ATOMIC is True or (TILE_ATOMIC == "auto" and getattr(self, "last_density", 0) >= THR_DENSE)
            _tk.COMPACT = COMPACT_DEFAULT if COMPACT == "auto" else COMPACT
        if use_triton and _HAVE_TRITON and self.prec != "int8":
            r, c = self.thr_buf(qlp, self.xsrc[col0:], self.N - col0, thr_rows.contiguous(), self._tscale(qs))
            clock("score")
            return r, (c + col0 if col0 else c), None
        Bp = qlp.shape[0]
        colch = self._colch(Bp)
        sdt = torch.float32 if self.prec == "int8" else torch.float16 if self.prec != "bf16" else torch.bfloat16
        thr_c = self._cast_thr(thr_rows, sdt)
        rs, cs, vs = [], [], []
        for c0 in range(col0, self.NP, colch):
            S = self._score(qlp, qs, c0, min(c0 + colch, self.NP))
            r_, c_ = torch.nonzero(S >= thr_c[:, None], as_tuple=True)
            rs.append(r_); cs.append(c_ + c0); vs.append(S[r_, c_]); del S
        clock("score")
        return torch.cat(rs), torch.cat(cs), torch.cat(vs)

    # ── one batch ──
    def search(self, q, k, thr, st, want_pairs=False, col0=0, sort=True, topk_cut=False):
        """returns D, I (numpy), the rows to delegate (numpy), and (if want_pairs) the sorted exact pairs
        (col0 > 0, threshold pairs only: columns [col0, N); sort=False: pairs in candidate order).
        topk_cut (TIE_ORDER = "fp64" only): candidates from the top-k path (k = the cap), thr applied only as the
        final fp64 filter s64 >= thr"""
        if topk_cut and (TIE_ORDER != "fp64" or want_pairs):
            raise ValueError("topk_cut is the fp64-exact threshold path (TIE_ORDER = fp64, no pairs)")
        cthr = None if topk_cut else thr                     # the threshold the candidate stage filters on
        if col0 and (thr is None or not want_pairs or TIE_ORDER == "fp64"):
            raise ValueError("col0 > 0 needs a threshold, want_pairs and TIE_ORDER != fp64")
        self.build_lowp(PRECISION)
        clock = _Clock(self.dev, st)
        t_batch = time.perf_counter()
        self._t_batch = t_batch
        B = len(q)
        q32 = torch.from_numpy(q).to(self.dev, non_blocking=True)
        qn = norm64_up(q32)                                  # fp64, rounded up (F4)
        lim = 3.0e4 if _bounds.OUT_FORMAT[self.prec] == "fp16" else 1e30
        # NaN/Inf, entries outside the fp16 range, or scores that could overflow the fp16 output: FAISS
        bad = ~torch.isfinite(qn) | (qn * self.xmax > lim)
        if self.prec == "fp16":
            bad |= q32.abs().amax(dim=1) > 6.0e4
        if bool(bad.any()):
            q32 = q32.clone(); q32[bad] = 0; qn = torch.where(bad, torch.zeros_like(qn), qn)
        self._bad_np = torch.nonzero(bad).flatten().cpu().numpy() if bool(bad.any()) else None   # R6 counters
        clock("h2d")
        # pad rows for the scaled-GEMM shape rules (fp8 / int8 need multiples of 16 and > 16 rows)
        Bp = B if self.prec in ("fp16", "bf16") else max(32, -(-B // 16) * 16)
        qsrc = q32 if Bp == B else torch.cat([q32, torch.zeros((Bp - B, self.d), device=self.dev)])
        qlp, qs, dq = quantize(qsrc, self.prec, self.DP)
        qnp = torch.cat([qn, torch.zeros(Bp - B, dtype=qn.dtype, device=self.dev)]) if Bp > B else qn
        self._fused_over = None
        tk = self._topk_kernel()                             # FUSED_FALLBACK where the fused kernels cannot run
        fused_ok = (tk == "fused" and cthr is None and not want_pairs and TIE_ORDER == "faiss" and _HAVE_TRITON
                    and self.prec in ("fp16", "bf16") and k <= MAX_K and effective_block(self.N, k, FUSED_BN) >= 16)
        triton_out = ((tk == "triton" if cthr is None else THR_KERNEL == "triton") and _HAVE_TRITON
                      and self.prec != "int8") or fused_ok
        out_fmt = "fp32" if triton_out else None
        if BOUND == "apriori" and self.prec in ("fp16", "bf16"):
            # ||fl(q) - q|| <= u ||q|| + sqrt(d) floor. The 991a4d33 line scaled the
            # absolute floor by ||q|| as well, which is too small for ||q|| < 1 (APRIORI_FLOOR = "scaled" keeps it)
            dq = _bounds.apriori_dnorm(self.prec, self.d, 1.0) * qnp if APRIORI_FLOOR == "scaled" else \
                _bounds.apriori_dnorm(self.prec, self.d, qnp)
        # the bound in fp64 (all inputs fp64 / Python floats); cuts are formed in fp64 and rounded down (F2), so the
        # e_cut term of the fp32-cut variant is not needed
        bound = _bounds.combine(dq, qnp, self.dxmax, self.xmax, self.d, self.prec, out_fmt, cut="directed")
        if BOUND == "theory":
            if self.prec != "fp16":
                raise ValueError("BOUND='theory' is the fp16 budget")
            bound = torch.full_like(bound, _theory_eps(self.d, float(qn.max()) if B else 0.0, self.xmax,
                                                       cthr, out_fmt == "fp32"))
        margin = (MARGIN * qnp * self.xmax) if MARGIN is not None else MARGIN_MULT * bound
        if Bp > B:
            margin[B:] = float("-inf")                       # padded rows: threshold +inf, no candidates
        clock("quantize")
        self._last_mode = "pass1"
        if thr is None and not want_pairs and TIE_ORDER == "faiss" and k <= MAX_K and self.tdtr_all_mode(k):
            m2t = 2 * margin
            if out_fmt == "fp32":
                # whole-batch TDTR cuts cuBLAS fp16-output scores: its margin must cover E_topk (Lemma 3(b)), not
                # the fp32-accumulator bound E_thr used by the Triton / fused pass 1 (fix)
                b16 = _bounds.combine(dq, qnp, self.dxmax, self.xmax, self.d, self.prec, None, cut="directed")
                if BOUND == "theory":
                    b16 = torch.full_like(b16, _theory_eps(self.d, float(qn.max()) if B else 0.0, self.xmax, None,
                                                           False))
                m16 = (MARGIN * qnp * self.xmax) if MARGIN is not None else MARGIN_MULT * b16
                if Bp > B:
                    m16[B:] = float("-inf")
                m2t = 2 * m16
            return self._search_tdtr_all(q32, qlp, qs, m2t, bad, B, k, st, clock)
        if cthr is not None and self.i8f and _HAVE_TRITON:
            # per-pair bound inside the kernel; the row threshold only carries the reference's own rounding
            l1q = torch.cat([q32.abs().sum(1), torch.zeros(Bp - B, device=self.dev)]) if Bp > B else q32.abs().sum(1)
            extra = (_bounds.ref_term(self.d, qnp, self.xmax) + 2.0 ** -23 * (qnp * self.xmax + abs(thr))) \
                * 1.0001                                     # ref_term: Higham gamma_d + d * 2^-149 (underflow)
            thr_rows = cut_down(thr, extra.double())
            if Bp > B:
                thr_rows[B:] = float("inf")
            r, c, v = self.cand_thr(qlp, qs, thr_rows, clock, i8=(qs.contiguous(), l1q.float().contiguous(),
                                                                   self.xs, self.l1x))
            ch = None
        elif cthr is not None:
            r, c, v = self.cand_thr(qlp, qs, cut_down(float(thr), margin), clock, col0=col0)     # t - m in fp64 toward -inf, then down to fp32
            ch = None
        elif fused_ok:
            try:
                r, c, v, ch = self.cand_topk_fused(qlp, qs, k, 2 * margin, clock, st)
            except Exception as e:  # noqa: BLE001
                if not _fused_failure(e):
                    raise
                self._fused_fail(e, "search")
                self._fused_over = None
                raise FusedUnavailable(f"fused top-k kernels failed ({repr(e)[:120]}); batch recomputed with "
                                       f"{FUSED_FALLBACK}") from e
        elif tk == "triton" and _HAVE_TRITON and self.prec != "int8" and effective_block(self.N, k, CH) >= 16:
            try:
                r, c, v, ch = self.cand_topk_triton(qlp, qs, k, 2 * margin, clock)
            except Exception as e:  # noqa: BLE001
                if TOPK_KERNEL != "fused" or not _fused_failure(e):
                    raise                                    # only the fallback of a fused shard degrades further
                self._triton_fail(e, "search")
                raise FusedUnavailable(f"Triton top-k kernels failed ({repr(e)[:120]}); batch recomputed with torch")                     from e
        else:
            r, c, v, ch = self.cand_topk_torch(qlp, qs, k, 2 * margin, clock)
        if Bp > B:
            keep = r < B; r, c = r[keep], c[keep]; v = v[keep] if v is not None else None
        if len(r) > MAX_CAND_PER_BATCH:
            raise CandidateOverflow(f"{len(r)} candidate pairs for {B} rows")
        o = torch.argsort(r * self.NP + c)
        r, c = r[o], c[o]; v = v[o] if v is not None else None
        clock("select")
        if topk_cut:
            self.last_thr_path = "fp64 top-k + filter"
        if TIE_ORDER == "fp64":
            s64 = dot64(q32, self.X32, r, c)
            clock("rescore")
            if thr is not None:
                keep = s64 >= thr; r, c, s64 = r[keep], c[keep], s64[keep]
            if want_pairs:                                   # (row asc, fp64 score desc, id asc)
                o = torch.argsort(c, stable=True)
                o = o[torch.argsort(-s64[o], stable=True)]
                o = o[torch.argsort(r[o], stable=True)]
                clock("assemble")
                return r[o], c[o], s64[o].float(), bad
            D, I = assemble64(r, c, s64, B, k)
            clock("assemble")
            Dn, In = _d2h(D), _d2h(I)
            st["candidates"] = st.get("candidates", 0) + len(r)
            st["bad_rows"] = st.get("bad_rows", 0) + int(bad.sum())
            st["ch_eff"] = ch
            return Dn, In, torch.nonzero(bad).flatten().cpu().numpy()
        s = self.exact_scores(q32, r, c)
        clock("rescore")
        ncand = len(r)
        per_row = torch.bincount(r, minlength=B) if ncand else torch.zeros(B, dtype=torch.long, device=self.dev)
        if ERR_STATS and v is not None and ncand:
            err = (v.float() - s).abs()
            st["err_ratio_max"] = max(st.get("err_ratio_max", 0.0), float((err / bound[r].clamp(min=1e-30)).max()))
            st["err_abs_max"] = max(st.get("err_abs_max", 0.0), float(err.max()))
            if self.prec in ("fp16", "bf16"):
                ap = _bounds.combine(_bounds.apriori_dnorm(self.prec, self.d, 1.0) * qnp if APRIORI_FLOOR == "scaled"
                                     else _bounds.apriori_dnorm(self.prec, self.d, qnp),
                                     qnp, _bounds.apriori_dnorm(self.prec, self.d, self.xmax), self.xmax, self.d,
                                     self.prec, out_fmt)
                st["err_ratio_apriori_max"] = max(st.get("err_ratio_apriori_max", 0.0),
                                                  float((err / ap[r].clamp(min=1e-30)).max()))
        if want_pairs and not self.col_tail_ok and self.col_tail < self.N and len(r):
            r, c, s = self._tail_pairs_faiss(q32, r, c, s, B, st, col0)   # unverified ragged tile: FAISS's bits
        if thr is not None:                          # contract: float32 score >= t compared in float64
            keep = s.double() >= float(thr); r, c, s = r[keep], c[keep], s[keep]
        if want_pairs:
            from .core import order_pairs
            if not sort:
                clock("assemble")
                return r, c, s, bad
            o = order_pairs(r, c, s)
            clock("assemble")
            return r[o], c[o], s[o], bad
        D, I, amb, _ = assemble(r, c, s, B, k)
        amb |= bad
        if self._fused_over is not None:                 # fused pass: rows with too many hit blocks -> tie path
            amb |= self._fused_over[:B]
            st["fused_overflow_rows_delegated"] = st.get("fused_overflow_rows_delegated", 0) + int(self._fused_over[:B].sum())
        route = bad
        self._tail_np = None
        if not self.col_tail_ok and self.col_tail < self.N and len(r):
            tail = torch.zeros_like(amb)
            tail[r[c >= self.col_tail]] = True
            amb |= tail
            # v8 fix: the re-scored bits of an unverified ragged tile need not be FAISS's -> FAISS answers these rows in
            # the score-exact mode too (v7 delegated them only when TIE_ORDER = "faiss")
            route = bad | tail
            if bool(tail.any()):
                self._tail_np = torch.nonzero(tail & ~bad).flatten().cpu().numpy()
        clock("assemble")
        Dn, In = _d2h(D), _d2h(I)
        rows = torch.nonzero(amb if TIE_ORDER == "faiss" else route).flatten().cpu().numpy()
        clock("d2h")
        if thr is None and B and not PROFILE:
            self.pass1_rate[_emu_bucket(k)] = (time.perf_counter() - t_batch) / B   # synchronised by the copies
        st["candidates"] = st.get("candidates", 0) + ncand
        st["cand_row_max"] = max(st.get("cand_row_max", 0), int(per_row.max()) if B else 0)
        if PROFILE and B:                                  # per-row candidate counts (distribution, profile runs)
            st.setdefault("_cand_rows", []).append(per_row[:B].cpu().numpy())
        st["tie_rows"] = st.get("tie_rows", 0) + int(amb.sum())
        if thr is None and B:
            self.tie_frac[_emu_bucket(k)] = float(amb.sum()) / B
        st["bad_rows"] = st.get("bad_rows", 0) + int(bad.sum())
        st["bound_mean"] = float(bound[:B].mean()) if B else 0.0
        st["bound_max"] = float(bound[:B].max()) if B else 0.0
        st["margin_mean"] = float(margin[:B].mean()) if B else 0.0
        st["ch_eff"] = ch
        return Dn, In, rows

    def _tail_pairs_faiss(self, q32, r, c, s, B, st, col0=0):
        """pairs (range search / self-join) on a ragged last column tile that calibrate() did not verify
        (col_tail_ok False): the re-score bits there need not be FAISS's, so the candidates of every row with
        candidates in that tile are replaced by FAISS's own scores of the tile -- bfKnn on the ragged tile alone with
        the batch's FAISS query tiles that hold those rows (same rows, same positions inside their 512-row tiles; a
        partial last tile zero-padded to a full one: range-search scores are FAISS's full-tile bits everywhere),
        top-kk with kk = the row's largest candidate count there. Every pair with FAISS score >= the cut is a candidate (the low-precision cut is certified), so it is among those kk; the
        caller's threshold filter then applies to FAISS's bits. Rows with more than min(w, PAIRS_TAIL_K_MAX)
        candidates in the tile keep the chain's bits and are counted in pairs_unverified_rows (their score bits are
        not claimed to be FAISS's; pair_bits_claimed False in the stats)."""
        tm = c >= self.col_tail
        if not bool(tm.any()):
            return r, c, s
        w = self.N - self.col_tail
        cnt = torch.bincount(r[tm], minlength=B)
        rows = torch.nonzero(cnt).flatten()
        kmax = min(w, PAIRS_TAIL_K_MAX)
        big = cnt[rows] > kmax
        st["pairs_unverified_rows"] = st.get("pairs_unverified_rows", 0) + int(big.sum())
        if bool(big.any()):
            st["pair_bits_claimed"] = False
            _log(f"{int(big.sum())} rows have > {kmax} candidates in the unverified ragged tile: their pairs there "
                 f"keep the chain's bits (not claimed to be FAISS's)")
        rows = rows[~big]
        st["pairs_tail_faiss_rows"] = st.get("pairs_tail_faiss_rows", 0) + len(rows)
        if not len(rows):
            return r, c, s
        kk = int(cnt[rows].max())
        tr = self.tile_rows
        tiles = torch.unique(rows // tr)                       # ascending
        qt = torch.zeros((len(tiles) * tr, self.d), dtype=torch.float32, device=self.dev)
        for j, t in enumerate(tiles.tolist()):                 # whole query tiles; a partial last tile zero-padded
            blk = q32[t * tr:min((t + 1) * tr, B)]             # (full-tile bits, as every other pair of the call)
            qt[j * tr:j * tr + len(blk)] = blk
        Dt, It = self._bfknn(qt, kk, ncols=w, col0=self.col_tail)
        pos = torch.searchsorted(tiles, rows // tr) * tr + rows % tr
        Dr, Ir = Dt[pos], It[pos]                              # (len(rows), kk), tile-relative ids
        nr = rows[:, None].expand_as(Ir)
        okp = Ir >= 0
        nc = Ir + self.col_tail
        if col0:
            okp &= nc >= col0
        aff = torch.zeros(B, dtype=torch.bool, device=self.dev); aff[rows] = True
        keep = ~(tm & aff[r])
        st["pairs_tail_faiss_calls"] = st.get("pairs_tail_faiss_calls", 0) + 1
        return (torch.cat([r[keep], nr[okp]]), torch.cat([c[keep], nc[okp]]),
                torch.cat([s[keep], Dr[okp]]))

    # ── TDTR: FAISS's tie order from per-tile lists + FAISS's own pair pass (tdtr.py, docs/TDTR_PROOF.md) ──
    def tdtr_usable(self):
        return (TDTR != "off" and self.tdtr_ok and self.N > self.tile_cols and self.prec in ("fp16", "bf16")
                and self.fma_ok and self.col_tail_ok)

    def tdtr_all_mode(self, k):
        if not self.tdtr_usable() or TDTR_ALL in (False, "0", "off", "False", "false"):
            return False
        key = _emu_bucket(k)
        if not self.tdtr_verified.get(key, False) or (TDTR != "on" and self.tdtr_choice.get(key) != "tdtr"):
            return False
        if TDTR_ALL in (True, "1", "on", "True", "true"):
            return True
        stt = self.all_state.get(key)
        if stt in ("warm", "trial", "on"):
            return True
        return False

    def _search_tdtr_all(self, q32, qlp, qs, m2, bad, B, k, st, clock):
        """one batch entirely by TDTR (no pass 1): rows TDTR does not answer, and bad rows, are delegated"""
        t_all0 = getattr(self, "_t_batch", time.perf_counter())
        good = torch.nonzero(~bad[:B]).flatten()
        D = torch.full((B, k), -1.0, dtype=torch.float32, device=self.dev)
        I = torch.full((B, k), -1, dtype=torch.int64, device=self.dev)
        deleg = bad[:B].clone()
        stt = {"tie_rows": 0, "cand": 0}
        if len(good):
            Dg, Ig, okg, stt = _tdtr.search(self, q32[good].contiguous(), k, st, m2=m2[good], qlp=qlp[good], qs=qs)
            D[good], I[good] = Dg, Ig
            deleg[good[~okg]] = True
        clock("tdtr")
        Dn, In = _d2h(D), _d2h(I)
        rows = torch.nonzero(deleg).flatten().cpu().numpy()
        clock("d2h")
        st["candidates"] = st.get("candidates", 0) + stt.get("cand", 0)
        st["tie_rows"] = st.get("tie_rows", 0) + stt.get("tie_rows", 0)
        st["bad_rows"] = st.get("bad_rows", 0) + int(bad[:B].sum())
        st["tdtr_all_rows"] = st.get("tdtr_all_rows", 0) + len(good)
        st["tdtr_all_answered_rows"] = st.get("tdtr_all_answered_rows", 0) + B - len(rows)
        st["tdtr_all_delegated_rows"] = st.get("tdtr_all_delegated_rows", 0) + len(rows)
        self._last_mode = "all"
        key = _emu_bucket(k)
        if len(good):
            self.tie_frac[key] = stt.get("tie_rows", 0) / len(good)
        if B and not PROFILE:                     # PROFILE synchronises phases: its times do not feed the model
            # R6: one sample per call and replica (all whole batches of the call); _decide moves the shared state
            acc = self._smp.setdefault(("all", key), [0.0, 0])
            acc[0] += time.perf_counter() - t_all0; acc[1] += B             # synchronised by the copies
            self.all_cost[key] = acc[0] / acc[1]
        return Dn, In, rows

    def tdtr_rows(self, q32, k, st=None):
        """(D, I, ok) for these rows by TDTR; rows TDTR must not take (non-finite, beyond the fp16 range: the same
        rule as search()) get ok = False"""
        n = len(q32)
        qn = norm64_up(q32)
        lim = 3.0e4 if _bounds.OUT_FORMAT[self.prec] == "fp16" else 1e30
        bad = ~torch.isfinite(qn) | (qn * self.xmax > lim)
        if self.prec == "fp16":
            bad |= q32.abs().amax(dim=1) > 6.0e4
        good = torch.nonzero(~bad).flatten()
        D = torch.full((n, k), -1.0, dtype=torch.float32, device=self.dev)
        I = torch.full((n, k), -1, dtype=torch.int64, device=self.dev)
        ok = torch.zeros(n, dtype=torch.bool, device=self.dev)
        if len(good):
            Dg, Ig, okg, _ = _tdtr.search(self, q32[good].contiguous(), k, st)
            D[good], I[good] = Dg, Ig
            ok[good] = okg
        return D, I, ok

    def _tdtr_verify(self, q, rows, k):
        """bit-compare TDTR with FAISS (full-tile bits) on up to EMU_VERIFY_ROWS of these rows"""
        smp = rows[:EMU_VERIFY_ROWS]
        q32 = torch.from_numpy(np.ascontiguousarray(q[smp])).to(self.dev)
        try:
            Dt, It, okt = self.tdtr_rows(q32, k)
        except Exception as e:  # noqa: BLE001
            _log(f"TDTR failed ({type(e).__name__}: {e})")
            return False
        Df, If = self.faiss_rows(q[smp], k, pad=True)
        same = (Dt.view(torch.int32) == Df.view(torch.int32)).all(1) & (It == If).all(1)
        bad = int((okt & ~same).sum())
        if bad:
            _log(f"TDTR MISMATCH: {bad} of {int(okt.sum())} answered sample rows differ from FAISS (k={k})")
            return False
        if not bool(okt.any()):
            return None                      # inconclusive: TDTR answered none of the sample rows
        return True

    def _fix_tdtr(self, q, rows, k, thr, D, I, st):
        """TDTR for the delegated rows of a call (rows FAISS scores in full query tiles); returns the rows left for
        the TwinFlat 1.0 path"""
        key = _emu_bucket(k)
        self.tdtr_last_rows[key] = len(rows)
        choice = "tdtr" if TDTR == "on" else self.tdtr_choice.get(key)
        if choice == "off" or (choice is None and len(rows) < TDTR_PROBE_ROWS):
            return rows

        def put(sel, Dt, It):
            Dn, In = _d2h(Dt), _d2h(It)
            if thr is not None:
                Dn, In = faiss_contract_threshold(Dn, In, thr)
            D[sel], I[sel] = Dn, In

        if choice is None:
            # first call of this k bucket with enough rows: warm-up, then TDTR and FAISS timed on the same rows
            pr = rows[:TDTR_PROBE_MAX]
            q32 = torch.from_numpy(np.ascontiguousarray(q[pr])).to(self.dev)
            # PROBE_REPS timed runs of each path after the warm-up, minimum of each (the first timed run
            # after a warm-up was still cold in v4/v5 grids: one noisy probe could turn TDTR off for a k bucket)
            try:
                self.tdtr_rows(q32, k)
                t_tdtr = float("inf")
                for _ in range(PROBE_REPS):
                    torch.cuda.synchronize(self.dev); t0 = time.perf_counter()
                    Dt, It, okt = self.tdtr_rows(q32, k)
                    torch.cuda.synchronize(self.dev); t_tdtr = min(t_tdtr, time.perf_counter() - t0)
            except Exception as e:  # noqa: BLE001
                _log(f"TDTR failed ({type(e).__name__}: {e}): off for k bucket {key}")
                self.tdtr_choice[key] = "off"
                return rows
            self.faiss_rows(q[pr[:min(len(pr), 512)]], k, pad=True)      # warm-up of FAISS at this k
            t_faiss = float("inf")
            for _ in range(PROBE_REPS):
                torch.cuda.synchronize(self.dev); t0 = time.perf_counter()
                Df, If = self.faiss_rows(q[pr], k, pad=True)
                torch.cuda.synchronize(self.dev); t_faiss = min(t_faiss, time.perf_counter() - t0)
            same = (Dt.view(torch.int32) == Df.view(torch.int32)).all(1) & (It == If).all(1)
            if bool((okt & ~same).any()) or not bool(okt.any()):
                _log(f"TDTR {'MISMATCH' if bool((okt & ~same).any()) else 'answered no probe row'} (k={k}, "
                     f"{int((okt & ~same).sum())} of {int(okt.sum())} answered rows differ): off for k bucket {key}")
                self.tdtr_verified[key] = False
                self.tdtr_choice[key] = "off"             # correctness: off for every replica at once (shared)
                local = "off"
            else:
                self.tdtr_verified[key] = True
                self.tdtr_rate[key] = t_tdtr / len(pr)
                # R6: the persistent choice is taken by GpuIndexFlatIP._decide after the call from every replica's
                # probe; this replica's own sample only steers the rest of this call
                self._smp[("probe", key)] = (t_tdtr, t_faiss, len(pr))
                local = "tdtr" if t_tdtr < t_faiss else "off"
            _log(f"delegated rows, k bucket {key}: TDTR {t_tdtr*1e3:.1f} ms, FAISS {t_faiss*1e3:.1f} ms for "
                 f"{len(pr)} rows (this call: {local})")
            if st is not None:
                st["tdtr_probe"] = {"rows": len(pr), "tdtr_s": t_tdtr, "faiss_s": t_faiss, "choice": local}
            put(pr, Df, If)                                   # FAISS's own answer for the probe rows
            self._faiss_count(st, pr, "tdtr_probe")
            rest = rows[len(pr):]
            if not len(rest) or local != "tdtr":
                return rest
            rows, choice = rest, "tdtr"
        if not self.tdtr_verified.get(key, False):
            if key not in self.tdtr_verified:
                v = self._tdtr_verify(q, rows, k)
                if v is None:                    # no sample row answered: decide at a later call, FAISS path now
                    st and st.__setitem__("tdtr_verify_inconclusive", st.get("tdtr_verify_inconclusive", 0) + 1)
                    return rows
                self.tdtr_verified[key] = v
                if not v:
                    _log(f"TDTR disagrees with FAISS at first use of k bucket {key}: TDTR off for it")
            if not self.tdtr_verified[key]:
                self.tdtr_choice[key] = "off"
                return rows
        te = time.perf_counter()
        q32 = torch.from_numpy(np.ascontiguousarray(q[rows])).to(self.dev)
        try:
            Dt, It, okt = self.tdtr_rows(q32, k, st)
        except Exception as e:  # noqa: BLE001
            _log(f"TDTR failed ({type(e).__name__}: {e}); these rows go on to the TwinFlat 1.0 path")
            return rows
        okn = okt.cpu().numpy()
        put(rows[okn], Dt[okt], It[okt])
        n_call = max(self._call_rows, len(rows))
        if self.pass1_rate.get(key) is not None and not PROFILE:
            self.rows_cost[key] = self.pass1_rate[key] + (time.perf_counter() - te) / n_call
            self._smp[("rows", key)] = (self.rows_cost[key], len(rows), n_call)   # _decide: whole-batch try
        if st is not None:
            st["tdtr"] = st.get("tdtr", 0.0) + time.perf_counter() - te
            st["tdtr_answered_rows"] = st.get("tdtr_answered_rows", 0) + int(okn.sum())
            _path(st, "tdtr", int(okn.sum()))
        return rows[~okn]

    # ── TieEmu: FAISS's tie order without FAISS's brute force ──
    def emu_usable(self):
        # the chain must give FAISS's bits on full tiles (fma_ok); a ragged last column tile either gives them too
        # (col_tail_ok) or is narrow enough for TieEmu to take FAISS's own scores there (RAGGED_FAISS_MAX columns)
        tail_ok = self.col_tail_ok or (_TIEEMU is not None and 0 < self.N - self.col_tail <= _TIEEMU.RAGGED_FAISS_MAX)
        return (_TIEEMU is not None and self.fma_ok and tail_ok and self.prec == "fp16"
                and getattr(self, "Xlp", None) is not None and emu_gemm_ok(self))

    def _emu(self):
        if self.emu is None:
            self.emu = _TIEEMU.TieEmu(self.X32, X16=self.Xlp, dxmax=self.dxmax, xmax=self.xmax, dev=self.dev,
                                      exact16=getattr(self, "lowp_exact", False))
            self.emu.X16e = getattr(self, "Xex16", None)    # exact unsnapped fp16 rows for the exact chains (or None)
        return self.emu

    def emu_rows(self, q32, k):
        """FAISS's (D, I) for these rows (full-tile score bits) by TieEmu; rows the emulator must not take
        (non-finite, out of the fp16 range) are answered by FAISS"""
        n = len(q32)
        qn = q32.norm(dim=1)
        bad = ~torch.isfinite(qn) | (qn * self.xmax > 3.0e4) | (q32.abs().amax(dim=1) > 6.0e4)
        good = torch.nonzero(~bad).flatten()
        D = torch.empty((n, k), dtype=torch.float32, device=self.dev)
        I = torch.empty((n, k), dtype=torch.int64, device=self.dev)
        if len(good):
            De, Ie, st = self._emu().search(q32[good].contiguous(), k, rows_per_pass=EMU_ROWS_PER_PASS)
            D[good], I[good] = (canon_zero(De) if self.zero_canon else De), Ie   # TieEmu's keys are raw FMA chains
        if len(good) < n:
            badr = torch.nonzero(bad).flatten()
            Df, If = self.faiss_rows(q32[badr], k)
            D[badr], I[badr] = Df, If
            self._emu_last_bad = badr.cpu().numpy()          # R6 counters (emu_faiss_rows)
        return D, I

    def _emu_safe(self, q32, k):
        """TieEmu under a process-wide lock (its Triton autotuner is not thread-safe when replica threads call it for
        the first time concurrently); returns None on any failure so the caller falls back to FAISS"""
        try:
            with _EMU_LOCK:
                return self.emu_rows(q32, k)
        except Exception as e:  # noqa: BLE001
            _log(f"TieEmu failed ({type(e).__name__}: {e}); these rows go to FAISS")
            return None

    def _emu_verify(self, q, rows, k):
        """bit-compare TieEmu with FAISS (full-tile bits) on up to EMU_VERIFY_ROWS of these rows"""
        smp = rows[:EMU_VERIFY_ROWS]
        q32 = torch.from_numpy(np.ascontiguousarray(q[smp])).to(self.dev)
        got = self._emu_safe(q32, k)
        if got is None:
            return False
        Df, If = self.faiss_rows(q[smp], k, pad=True)
        return bool(torch.equal(got[0].view(torch.int32), Df.view(torch.int32)) and torch.equal(got[1], If))

    def _faiss_count(self, st, rows, reason):
        """R6 counters: rows answered by FAISS, by reason (non-finite / overflow membership overrides the reason)"""
        if st is None or not len(rows):
            return
        rows = np.asarray(rows, dtype=np.int64)
        fr = st.setdefault("faiss_rows_by_reason", {})
        bad = st.get("_badset"); ov = st.get("_ovset"); tl = st.get("_tailset")
        mb = np.isin(rows, bad) if bad is not None and len(bad) else np.zeros(len(rows), bool)
        mo = (np.isin(rows, ov) & ~mb) if ov is not None and len(ov) else np.zeros(len(rows), bool)
        mt = (np.isin(rows, tl) & ~mb & ~mo) if tl is not None and len(tl) else np.zeros(len(rows), bool)
        for name, n in (("nonfinite", int(mb.sum())), ("overflow", int(mo.sum())), ("ragged_tile", int(mt.sum())),
                        (reason, int(len(rows) - mb.sum() - mo.sum() - mt.sum()))):
            if n:
                fr[name] = fr.get(name, 0) + n
        _path(st, "faiss", len(rows))

    def fix_ties(self, q, rows, k, thr, D, I, pad=True, st=None):
        """answer the delegated rows of a whole search call: one FAISS call, or TieEmu (pad=True only: rows that
        FAISS scores in full query tiles)"""
        if not len(rows):
            return
        if TIE_ORDER == "fp64":
            self.fix_fp64(q, rows, k, thr, D, I, st)
            return
        tried = False                                       # TDTR saw these rows (R6 counters: "tdtr_left")
        if pad and TIE_ORDER == "faiss" and k <= MAX_K and self.tdtr_usable():
            tried = True
            rows = self._fix_tdtr(q, np.asarray(rows, dtype=np.int64), k, thr, D, I, st)
            if not len(rows):
                return
        rest_reason = "partial_tile" if not pad else ("tdtr_left" if tried else
                                                      ("nonfinite" if TIE_ORDER != "faiss" else "ties_other"))
        if st is not None and TIE_ORDER == "scores":
            st["nonexact_rows"] = st.get("nonexact_rows", 0) + len(rows)     # FAISS's tie order, not by id
        if pad and TIE_ORDER == "faiss" and EMULATE != "off" and self.emu_ok and k <= 2048:
            key = _emu_bucket(k)
            choice = "emu" if EMULATE == "on" else self.emu_choice.get(key)
            if choice == "emu" and not self.emu_verified.get(key, False):
                # first use of this k bucket (any EMULATE mode): bit-compare a sample with FAISS (F6)
                if key not in self.emu_verified:
                    self.emu_verified[key] = self._emu_verify(q, rows, k)
                    if not self.emu_verified[key]:
                        _log(f"TieEmu disagrees with FAISS at first use of k bucket {key}: emulation off for it")
                if not self.emu_verified[key]:
                    choice = "faiss"; self.emu_choice[key] = "faiss"
            pr_n = self.__dict__.setdefault("_emu_probe_rows", {}).get(key)
            if (choice is not None and EMULATE == "auto" and self.emu_verified.get(key) and pr_n is not None
                    and len(rows) >= max(64, EMU_REPROBE_FACTOR * pr_n)):
                choice = None                               # re-time both paths at the larger row count
            if choice is None and len(rows) >= EMU_PROBE_ROWS:
                self._emu_probe_rows[key] = len(rows)
                q32 = torch.from_numpy(np.ascontiguousarray(q[rows])).to(self.dev)
                warm = self._emu_safe(q32, k)               # warm-up (Triton autotuning / compilation for this
                self.faiss_rows(q[rows], k, pad=True)       # shape), not timed
                torch.cuda.synchronize(self.dev); t0 = time.perf_counter()
                got = self._emu_safe(q32, k) if warm is not None else None
                torch.cuda.synchronize(self.dev); t_emu = time.perf_counter() - t0
                De, Ie = got if got is not None else (None, None)
                t0 = time.perf_counter()
                Df, If = self.faiss_rows(q[rows], k, pad=True)
                torch.cuda.synchronize(self.dev); t_faiss = time.perf_counter() - t0
                if De is None or not (torch.equal(De.view(torch.int32), Df.view(torch.int32)) and torch.equal(Ie, If)):
                    _log(f"TieEmu disagrees with FAISS (k={k}, {len(rows)} rows): emulation off for k bucket {key}")
                    self.emu_verified[key] = False
                    choice = "faiss"
                else:
                    self.emu_verified[key] = True               # all probe rows bit-compared
                    choice = "emu" if t_emu < t_faiss else "faiss"
                self.emu_choice[key] = choice
                _log(f"delegated rows, k bucket {key}: TieEmu {t_emu*1e3:.1f} ms, FAISS {t_faiss*1e3:.1f} ms for "
                     f"{len(rows)} rows -> {choice}")
                Dt, It = Df, If
                self._faiss_count(st, rows, "emu_probe")
            elif choice == "emu":
                te = time.perf_counter()
                q32 = torch.from_numpy(np.ascontiguousarray(q[rows])).to(self.dev)
                self._emu_last_bad = None
                got = self._emu_safe(q32, k)
                if PROFILE:
                    torch.cuda.synchronize(self.dev)
                if st is not None:
                    st["emulate"] = st.get("emulate", 0.0) + time.perf_counter() - te
                if got is not None:
                    Dt, It = got
                    lb = self._emu_last_bad if self._emu_last_bad is not None else np.zeros(0, np.int64)
                    if st is not None:                  # R6: rows the emulator handed to FAISS are not emulated
                        st["emulated_rows"] = st.get("emulated_rows", 0) + len(rows) - len(lb)
                        st["emu_faiss_rows"] = st.get("emu_faiss_rows", 0) + len(lb)
                        _path(st, "emu", len(rows) - len(lb))
                    self._faiss_count(st, np.asarray(rows)[lb], "nonfinite")
                else:
                    Dt, It = self.faiss_rows(q[rows], k, pad=pad)
                    self._faiss_count(st, rows, "emu_failure")
            else:
                Dt, It = self.faiss_rows(q[rows], k, pad=pad)
                self._faiss_count(st, rows, rest_reason)
            Df, If = _d2h(Dt), _d2h(It)
            if thr is not None:
                Df, If = faiss_contract_threshold(Df, If, thr)
            D[rows], I[rows] = Df, If
            return
        Df, If = self.faiss_rows(q[rows], k, pad=pad)
        self._faiss_count(st, rows, rest_reason)
        Df, If = Df.cpu().numpy(), If.cpu().numpy()
        if thr is not None:
            Df, If = faiss_contract_threshold(Df, If, thr)
        D[rows], I[rows] = Df, If

def _fix_fp64(self, q, rows, k, thr, D, I, st=None):
    """fp64-exact contract for rows the fast path did not answer: an fp64 brute force (core.fp64_topk) for finite
    rows; rows with non-finite entries have no fp64-exact answer and go to FAISS, counted as nonexact_rows"""
    rows = np.asarray(rows, dtype=np.int64)
    q32 = torch.from_numpy(np.ascontiguousarray(q[rows])).to(self.dev)
    fin = torch.isfinite(q32).all(dim=1).cpu().numpy()
    good, badr = rows[fin], rows[~fin]
    if len(good):
        qg = q32[torch.from_numpy(fin).to(self.dev)]
        budget, out = 1 << 31, None
        for _ in range(4):                               # out of memory: smaller chunks
            try:
                out = fp64_topk(qg, self.X32, k, thr, budget_bytes=budget)
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache(); budget //= 4
        if out is None:
            _log(f"fp64 fallback out of memory for {len(good)} rows; FAISS answers them (not fp64-exact)")
            badr = rows
            if st is not None:
                fr = st.setdefault("faiss_rows_by_reason", {})
                fr["fp64_oom"] = fr.get("fp64_oom", 0) + len(good)
                fr["nonfinite"] = fr.get("nonfinite", 0) + len(rows) - len(good)
                _path(st, "faiss", len(rows))
        else:
            D[good], I[good] = out[0].cpu().numpy(), out[1].cpu().numpy()
            if st is not None:
                st["fp64_fallback_rows"] = st.get("fp64_fallback_rows", 0) + len(good)
                _path(st, "fp64", len(good))
                if len(badr):
                    fr = st.setdefault("faiss_rows_by_reason", {})
                    fr["nonfinite"] = fr.get("nonfinite", 0) + len(badr)
                    _path(st, "faiss", len(badr))
    if len(badr):
        Df, If = self.faiss_rows(q[badr], k, pad=False)
        Df, If = Df.cpu().numpy(), If.cpu().numpy()
        if thr is not None:
            Df, If = faiss_contract_threshold(Df, If, thr)
        D[badr], I[badr] = Df, If
        if st is not None:
            st["nonexact_rows"] = st.get("nonexact_rows", 0) + len(badr)


_Shard.fix_fp64 = _fix_fp64


def _arith_probe(shard, q, kk, r):
    """calibrate()'s arithmetic probe (non-FTZ re-score, sign of zero): probe_queries(q) -- the calibration rows
    scaled into the fp32 subnormal range plus sign-of-zero rows -- searched by FAISS on one full column tile
    (faiss_probe) and re-scored by both modes; every fp32 bit pattern must match. The zero-sign rule (ZERO_SIGN =
    "auto") is read from FAISS's output first: any -0 there -> keep the chain's sign, else -0 -> +0. Cached per
    process for the same GPU / d / tile shape / libraries / flags (CALIB_PROBE_CACHE): the probe tests properties of
    the kernels at that shape, not of the data."""
    t0 = time.perf_counter()
    dev = shard.dev
    key = (str(dev), torch.cuda.get_device_name(dev), shard.d, shard.tile_rows, min(shard.tile_cols, shard.N),
           _faiss.__version__, torch.__version__, RESCORE, ZERO_SIGN, CALIB_PROBE_ONE_TILE, _HAVE_TRITON)
    if CALIB_PROBE_CACHE and key in _PROBE_CACHE:
        sub = dict(_PROBE_CACHE[key], cached=True, seconds=time.perf_counter() - t0)
        shard.zero_canon = sub["zero_rule"] == "plus"
        return sub
    n = len(q)
    qz = probe_queries(q)
    probe = getattr(shard, "faiss_probe", None) or shard.faiss_rows
    Dz, Iz = probe(qz, kk)
    cz = Iz.flatten()
    oz = torch.argsort(r * shard.N + cz)
    refz = Dz.flatten()[oz]
    mz = (cz[oz] >= 0) & (cz[oz] < shard.col_tail)
    negz = count_negzero(refz[mz])
    if ZERO_SIGN == "auto":
        shard.zero_canon = negz == 0
    else:
        shard.zero_canon = ZERO_SIGN == "plus"
    sz = shard.exact_scores(qz, r[oz], cz[oz], mode="sgemm")
    sub = {"mode": CALIB_SUBNORMAL, "rows": int(n), "pairs": int(mz.sum()),
           "subnormal_query_entries": count_subnormal(qz), "subnormal_ref_scores": count_subnormal(refz[mz]),
           "zero_ref_scores": int((refz[mz] == 0).sum()), "faiss_negzero": negz,
           "zero_rule": "plus" if shard.zero_canon else "keep",
           "sgemm_ok": bool(torch.equal(sz.view(torch.int32)[mz], refz.view(torch.int32)[mz])),
           "fma_ok": None, "one_tile": bool(CALIB_PROBE_ONE_TILE and shard.N > shard.tile_cols), "cached": False}
    if _HAVE_TRITON:
        szf = shard.exact_scores(qz, r[oz], cz[oz], mode="fma")
        sub["fma_ok"] = bool(torch.equal(szf.view(torch.int32)[mz], refz.view(torch.int32)[mz]))
        # evidence: how many probe pairs end in -0 on the raw chain (what the rule had to fix)
        szr = shard._exact_scores(qz, r[oz], cz[oz], mode="fma") if hasattr(shard, "_exact_scores") else szf
        sub["chain_negzero"] = count_negzero(szr[mz])
    sub["seconds"] = time.perf_counter() - t0
    if CALIB_PROBE_CACHE:
        _PROBE_CACHE[key] = {k_: v for k_, v in sub.items() if k_ not in ("seconds", "cached")}
    return sub


def _calibrate_nofaiss(shard):
    """calibrate() without FAISS. The checks of calibrate() that compare with FAISS's bytes serve compatibility
    order only. Those that canonical order relies on stay: normal fp16 operands, the pinned files and the fused
    kernels. The probe add-on runs its probes of the tensor-core margin before this and decides fp["ok"]."""
    t0 = time.perf_counter()
    shard.fma_ok = False; shard.emu_ok = False; shard.tdtr_ok = False; shard.tdtr_emu_tiles_ok = False
    shard.col_tail_ok = False; shard.heights = {}; shard.tail_min = shard.tile_rows
    with torch.cuda.device(shard.dev):
        fused = shard.fused_check()
    fp = {"ok": True, "faiss_order": False, "note": "no FAISS: canonical order only", "fused_check": fused,
          "gpu": torch.cuda.get_device_name(shard.dev), "torch": torch.__version__, "cuda": torch.version.cuda,
          "faiss": _faiss.__version__, "N": shard.N, "d": shard.d,
          "fp16_normal": {"mode": _core.FP16_NORMAL, "copy": getattr(shard, "Xlp", None) is not None,
                          "ok": getattr(shard, "fp16_normal_ok", True)}}
    if not fp["fp16_normal"]["ok"]:
        fp["ok"] = False; fp["fail"] = "fp16_subnormal_operands_without_copy"
    fp["pins"] = dict(pins_verdict() or {"ok": None}, mode=PINS)
    if PINS == "enforce" and not fp["pins"]["ok"]:
        fp["ok"] = False; fp["fail"] = "pins"
        _log(f"pinned files / probe hooks differ from twinflat/_pins.py: {fp['pins']}")
    fp["cublas_ws"] = cublas_determinism()
    fp["seconds"] = time.perf_counter() - t0
    return fp


def calibrate(shard, nrows=None, k=64, kernels=None):
    """Check, on this GPU / library build and this index, that the re-score SGEMM reproduces FAISS's score bits:
    random index rows (and perturbed copies) are searched with FAISS's bfKnn and the returned pairs re-scored with
    exact_scores(); every fp32 bit pattern must match. Returns a fingerprint dict; ok=False means do not use."""
    if NO_FAISS:
        return _calibrate_nofaiss(shard)
    nrows = nrows or CALIB_ROWS
    kernels = CALIB_KERNELS if kernels is None else kernels
    dev = shard.dev
    t_cal = time.perf_counter()
    with torch.cuda.device(dev):
        g = torch.Generator(device="cpu").manual_seed(12345)
        n = min(nrows, shard.N)
        idx = torch.randperm(shard.N, generator=g)[:n].to(dev)
        q = shard.X32[idx].clone()
        half = n // 2
        noise = torch.randn((n - half, shard.d), generator=g).to(dev) * (q[half:].norm(dim=1, keepdim=True) * 0.05
                                                                         / max(shard.d, 1) ** 0.5)
        q[half:] += noise
        kk = min(k, shard.N, MAX_K)
        r = torch.arange(n, device=dev).repeat_interleave(kk)
        phases, t_ph = {}, [time.perf_counter()]

        def mark(name):                                  # calibrate() time per phase (fp["phases"])
            if shard.dev != "cpu":
                torch.cuda.synchronize(dev)
            t = time.perf_counter(); phases[name] = phases.get(name, 0.0) + t - t_ph[0]; t_ph[0] = t
        mark("setup")
        sub = None
        if CALIB_SUBNORMAL != "off" and n:
            sub = _arith_probe(shard, q, kk, r)          # sets shard.zero_canon (ZERO_SIGN = "auto") before any check
        elif ZERO_SIGN != "auto":
            shard.zero_canon = ZERO_SIGN == "plus"
        mark("probe")
        Dt, It = shard.faiss_rows(q, kk)
        c = It.flatten()
        o = torch.argsort(r * shard.N + c)
        s = shard.exact_scores(q, r[o], c[o], mode="sgemm")
        ref = Dt.flatten()[o]
        # columns of a ragged last column tile are checked separately (col_tail_ok below; rows with candidates
        # there are delegated when that check fails), so they must not fail the main check
        main = c[o] < shard.col_tail
        same = (s.view(torch.int32) == ref.view(torch.int32))[main]
        if _HAVE_TRITON:
            sf = shard.exact_scores(q, r[o], c[o], mode="fma")
            shard.fma_ok = bool(torch.equal(sf.view(torch.int32)[main], ref.view(torch.int32)[main]))
        sgemm_ok = bool(same.all())
        if sub is not None and CALIB_SUBNORMAL == "enforce":
            if sub["fma_ok"] is False:
                shard.fma_ok = False
            sgemm_ok = sgemm_ok and sub["sgemm_ok"]
        if RESCORE == "sgemm":
            shard.fma_ok = False
        ok = shard.fma_ok if (RESCORE == "fma" or (RESCORE == "auto" and shard.fma_ok)) else sgemm_ok
        fp = {"ok": ok, "sgemm_ok": sgemm_ok, "fma_chain_ok": shard.fma_ok,
              "rescore": "fma" if (shard.fma_ok and RESCORE != "sgemm") else "sgemm", "pairs": int(len(s)),
              "mismatches": int((~same).sum()),
              "max_abs_diff": float((s - ref)[main].abs().max()) if bool(main.any()) else 0.0,
              "gpu": torch.cuda.get_device_name(dev), "torch": torch.__version__, "cuda": torch.version.cuda,
              "blas": _blas_name(),
              "faiss": _faiss.__version__, "N": shard.N, "d": shard.d, "subnormal_probe": sub}
        mark("main_check")
        # partial query tiles: FAISS scores a last tile of m < tile_rows rows with an (m x cols) GEMM; find the
        # sizes for which that reproduces the re-score bits
        probes = {}
        for m in TAIL_PROBES:
            if m >= shard.tile_rows or m > shard.N:
                continue
            qm = q[:m] if m <= n else shard.X32[torch.randint(0, shard.N, (m,), generator=g).to(dev)]
            Dm, Im = (shard.faiss_local(qm, kk) if hasattr(shard, "faiss_local") else shard.faiss_rows(qm, kk, pad=False))
            rm = torch.arange(m, device=dev).repeat_interleave(Im.shape[1]); cm = Im.flatten()
            om = torch.argsort(rm * shard.N + cm)
            sm = shard.exact_scores(qm, rm[om], cm[om])
            probes[m] = bool(torch.equal(sm.view(torch.int32), Dm.flatten()[om].view(torch.int32)))
        bad_m = [m for m, ok in probes.items() if not ok]
        shard.tail_min = (max(bad_m) + 1) if bad_m else 1
        shard.heights.update(probes); shard._probe_q = q
        # a ragged last column tile (w = N mod tile_cols columns). F5: FAISS's full query tiles run a
        # (tile_rows x w) GEMM there, and a partial last query tile of height m an (m x w) GEMM. Both are probed with
        # queries taken from the ragged tile (so their top-k pairs fall there): one full tile_rows-row call (tail
        # rows repeated when w < tile_rows), then every partial height probed above on the same rows.
        mark("tail_heights")
        ct = None
        if shard.col_tail < shard.N:
            w = shard.N - shard.col_tail
            sel = shard.col_tail + (torch.randperm(w, generator=g)[:shard.tile_rows] if w >= shard.tile_rows
                                    else torch.randint(0, w, (shard.tile_rows,), generator=g)).to(dev)
            qt = shard.X32[sel].clone()
            # distinct query values in every row position: tail rows plus small noise (with w < tile_rows the rows
            # repeat; FAISS's narrow-tile kernels give position-dependent bits, which identical rows can miss)
            qn_ = qt.norm(dim=1, keepdim=True)
            qt[1:] += torch.randn((len(qt) - 1, shard.d), generator=g).to(dev) * qn_[1:] * (0.01 / max(shard.d, 1) ** 0.5)
            shard._tail_q = qt
            ok_full, n_tail = shard.tail_probe(qt, kk)
            ok_copy = shard.tail_probe(shard.X32[sel].clone(), kk)[0]       # exact copies of the tail rows too
            ok_full = ok_full and ok_copy and w >= RAGGED_TRUST_MIN
            corner = {}
            for m, okm in probes.items():
                if okm:
                    corner[m] = shard.tail_probe(qt[:m], kk)[0]
                    if not corner[m]:
                        shard.heights[m] = False             # that height is padded to a full tile instead
            ct = {"columns": int(w), "full_tile_rows": int(shard.tile_rows), "pairs_in_tail": int(n_tail),
                  "ok": bool(ok_full), "corner_heights": corner, "trust_min_width": RAGGED_TRUST_MIN}
            shard.col_tail_ok = ct["ok"]
            if not ct["ok"]:
                shard.tail_min = shard.tile_rows          # be conservative about partial tiles too
                shard.heights = {}
        fp.update(tile_rows=shard.tile_rows, tile_cols=shard.tile_cols, tail_probes=probes, tail_min=shard.tail_min,
                  col_tail=ct)
        mark("ragged_tile")
        # TieEmu self-check: FAISS's own answer (D bits and I, tie order included) on the calibration rows, at k and
        # at k = 1 (the k == 1 path of BlockSelect differs), and on queries near a ragged last column tile
        shard.emu_ok = False
        emu_fp = {"available": _TIEEMU is not None, "usable": False}
        if EMULATE != "off" and shard.prec is not None and shard.emu_usable():
            emu_fp["usable"] = True
            try:
                checks = {}
                for kc in sorted({kk, 1}):
                    Dr, Ir = (Dt, It) if kc == kk else shard.faiss_rows(q, kc)
                    De, Ie = shard.emu_rows(q, kc)
                    checks[kc] = bool(torch.equal(De.view(torch.int32), Dr.view(torch.int32)) and torch.equal(Ie, Ir))
                if shard.col_tail < shard.N:
                    nt = min(shard.tile_rows, shard.N - shard.col_tail)
                    sel = shard.col_tail + torch.randperm(shard.N - shard.col_tail, generator=g)[:nt].to(dev)
                    qt2 = shard.X32[sel].clone()
                    Dr, Ir = shard.faiss_rows(qt2, kk)
                    De, Ie = shard.emu_rows(qt2, kk)
                    checks["tail"] = bool(torch.equal(De.view(torch.int32), Dr.view(torch.int32)) and
                                          torch.equal(Ie, Ir))
                emu_fp["checks"] = checks
                shard.emu_ok = all(checks.values())
            except Exception as e:  # noqa: BLE001
                emu_fp["error"] = repr(e)
        emu_fp["ok"] = shard.emu_ok
        fp["tieemu"] = emu_fp
        mark("tieemu_check")
        # TDTR self-check: the chain kernel's bits on every calibration pair (the ragged tile included: TDTR needs
        # col_tail_ok) and on the subnormal probe, then TDTR == FAISS (D bits, I) on the calibration rows at k and 1
        shard.tdtr_ok = False
        td = {"available": _tdtr.available(), "usable": False}
        if (TDTR != "off" and shard.N > shard.tile_cols and shard.fma_ok and shard.col_tail_ok
                and shard.prec in ("fp16", "bf16") and _TIEEMU is not None):
            td["usable"] = True
            try:
                Xh = shard.Xlp if (getattr(shard, "lowp_exact", False) and shard.prec == "fp16"
                                   and shard.Xlp is not None) else getattr(shard, "Xex16", None)
                td["chain_src"] = "fp16" if Xh is not None else "fp32"
                cz_ = (lambda v: canon_zero(v) if shard.zero_canon else v)
                sc = cz_(_tdtr.chain(q, shard.X32, r[o], c[o], Xh))
                chain_ok = bool(torch.equal(sc.view(torch.int32), ref.view(torch.int32)))
                if Xh is not None:                        # the fp32-gather kernel too (used when the copy is absent)
                    chain_ok &= bool(torch.equal(cz_(_tdtr.chain(q, shard.X32, r[o], c[o], None)).view(torch.int32),
                                                 ref.view(torch.int32)))
                if sub is not None:                       # subnormal and sign-of-zero probe rows, as _arith_probe
                    qz = probe_queries(q)
                    Dz, Iz = shard.faiss_probe(qz, kk)
                    cz = Iz.flatten(); oz = torch.argsort(r * shard.N + cz)
                    refz = Dz.flatten()[oz]; mz = (cz[oz] >= 0) & (cz[oz] < shard.col_tail)
                    szc = _tdtr.chain(qz, shard.X32, r[oz], cz[oz], Xh)
                    szc = canon_zero(szc) if shard.zero_canon else szc
                    td["subnormal_chain_ok"] = bool(torch.equal(szc.view(torch.int32)[mz], refz.view(torch.int32)[mz]))
                    if CALIB_SUBNORMAL == "enforce":
                        chain_ok &= td["subnormal_chain_ok"]
                td["chain_ok"] = chain_ok
                if chain_ok:
                    checks, nok = {}, {}
                    meths = ["faiss"] + (["emu"] if (shard.emu_ok and shard.emu_usable()) else [])
                    saved = _tdtr.TILE_METHOD
                    try:
                        for meth in meths:                # both sources of FAISS's flagged tile lists
                            _tdtr.TILE_METHOD = meth
                            for kc in sorted({kk, 1}):
                                Dr, Ir = (Dt, It) if kc == kk else shard.faiss_rows(q, kc)
                                De, Ie, oke = shard.tdtr_rows(q, kc)
                                same = (De.view(torch.int32) == Dr.view(torch.int32)).all(1) & (Ie == Ir).all(1)
                                checks[f"{meth}_k{kc}"] = bool(oke.any()) and not bool((oke & ~same).any())
                                nok[f"{meth}_k{kc}"] = int((~oke).sum())
                    finally:
                        _tdtr.TILE_METHOD = saved
                    td["checks"] = checks
                    td["rows_not_answered"] = nok
                    td["tile_emu_ok"] = all(v for kx, v in checks.items() if kx.startswith("emu"))
                    shard.tdtr_ok = all(v for kx, v in checks.items() if kx.startswith("faiss"))
                    shard.tdtr_emu_tiles_ok = "emu" in meths and td["tile_emu_ok"]
            except Exception as e:  # noqa: BLE001
                td["error"] = repr(e)
        td["ok"] = shard.tdtr_ok
        fp["tdtr"] = td
        mark("tdtr_check")
        fp["fused_check"] = shard.fused_check()          # fused kernels runnable here, else FUSED_FALLBACK
        fp["lowp_rows_min"] = LOWP_ROWS_MIN
        mark("fused_check")
        if kernels:
            fp.update(_kernel_names(shard, q, kk))
            mark("kernel_names")
        fp["phases"] = phases
    # G3 (fp16 operands normal), G2 (documented cuBLAS determinism), G1 (emulator GEMM verdict)
    fp["fp16_normal"] = {"mode": _core.FP16_NORMAL, "index_subnormal_elements": getattr(shard, "fp16_subnormal_elements", None),
                         "copy": getattr(shard, "Xlp", None) is not None, "ok": getattr(shard, "fp16_normal_ok", True),
                         "lowp_exact": getattr(shard, "lowp_exact", None), "dxmax": getattr(shard, "dxmax", None)}
    if not fp["fp16_normal"]["ok"]:
        fp["ok"] = False
        fp["fail"] = "fp16_subnormal_operands_without_copy"
    # the files outside the hash rule that this calibration rests on must be the pinned ones
    fp["pins"] = dict(pins_verdict() or {"ok": None}, mode=PINS, props_shim=_PROPS_PIN)
    if PINS == "enforce" and not fp["pins"]["ok"]:
        fp["ok"] = False
        fp["fail"] = "pins"
        _log(f"pinned files / probe hooks differ from twinflat/_pins.py: {fp['pins']}")
    fp["exact16_copy"] = getattr(shard, "exact16_copy", None)
    fp["cublas_ws"] = cublas_determinism()
    fp["emu_gemm_guard"] = {"mode": EMU_GEMM_GUARD, "ok": emu_gemm_ok(shard)}
    fp["seconds"] = time.perf_counter() - t_cal
    return fp


def _blas_name():
    try:
        return str(torch.backends.cuda.preferred_blas_library())
    except Exception:  # noqa: BLE001
        return None


def _kernel_names(shard, q, kk):
    """GEMM kernel names used by FAISS's bfKnn and by the re-score SGEMM (CUDA activity trace)"""
    from torch.profiler import profile, ProfilerActivity

    def gemms(prof):
        names = set()
        for e in prof.events():
            nm = e.name
            if e.device_type == torch.autograd.DeviceType.CUDA and any(t in nm.lower() for t in ("gemm", "cutlass", "xmma", "sm90")):
                names.add(nm)
        return sorted(names)
    with profile(activities=[ProfilerActivity.CUDA]) as p1:
        shard.faiss_rows(q, kk); torch.cuda.synchronize(shard.dev)
    with profile(activities=[ProfilerActivity.CUDA]) as p2:
        cols = torch.arange(WC, device=shard.dev) % shard.N
        _ = q[:QB] @ shard.X32[cols].T; torch.cuda.synchronize(shard.dev)
    a, b = gemms(p1), gemms(p2)
    return {"faiss_gemm_kernels": a, "rescore_gemm_kernels": b, "same_kernel_name": bool(set(b) & set(a)),
            "note": "bit equality is checked separately (ok); kernels may differ in tile shape yet give the same bits"}


class IndexFlatIP:
    """Host-side flat IP index (same role as faiss.IndexFlatIP before index_cpu_to_*_gpu*)."""

    def __init__(self, d, *args):
        self.d = int(d)
        self.metric_type = _faiss.METRIC_INNER_PRODUCT
        self.is_trained = True
        self._parts = []
        self.ntotal = 0

    def add(self, x):
        x = np.ascontiguousarray(x, dtype="float32")
        assert x.ndim == 2 and x.shape[1] == self.d, x.shape
        self._parts.append(x)
        self.ntotal += len(x)

    def reset(self):
        self._parts, self.ntotal = [], 0

    def _array(self):
        if len(self._parts) > 1:
            self._parts = [np.concatenate(self._parts)]
        return self._parts[0] if self._parts else np.zeros((0, self.d), np.float32)

    def search(self, x, k, *a, **kw):
        cpu = _faiss.IndexFlatIP(self.d); cpu.add(self._array())
        return cpu.search(np.ascontiguousarray(x, dtype="float32"), k)


def _new_stats():
    return {"queries": 0, "searches": 0, "candidates": 0, "delegated_rows": 0, "tie_rows": 0, "bad_rows": 0,
            "fp64_fallback_rows": 0, "nonexact_rows": 0, "wall_s": 0.0, "verified_batches": 0, **{p: 0.0 for p in PHASES}}


class GpuIndexFlatIP(IndexFlatIP):
    """What index_cpu_to_all_gpus / index_cpu_to_gpu return for an IndexFlatIP."""

    def __init__(self, d, devices, parts=()):
        super().__init__(d)
        self.devices = list(devices)
        for p in parts:
            IndexFlatIP.add(self, p)
        self._shards = None
        self._faiss_only = None
        self._nbatch = 0
        self.stats = _new_stats()
        self.last_stats = {}
        self.calibration = None
        self.mode = None
        self._dispatch = {}; self._thr_dispatch = {}; self._dispatch_t = {}; self._onescan_t = {}; self._choice = {}

    def add(self, x):
        IndexFlatIP.add(self, x)
        self._drop()

    def reset(self):
        IndexFlatIP.reset(self)
        self._drop()

    def _drop(self):
        self._canon = None                                    # canonical-mode searcher (data changed)
        self._shards = None; self._faiss_only = None; self.mode = None; self._dispatch = {}; self._thr_dispatch = {}
        self._dispatch_t = {}; self._onescan_t = {}; self._choice = {}
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    def _faiss_index(self):
        if self._faiss_only is None:
            X = self._array()
            cpu = _faiss.IndexFlatIP(self.d); cpu.add(X)
            if len(self.devices) == 1:
                self._res = _faiss.StandardGpuResources()
                self._faiss_only = _faiss.index_cpu_to_gpu(self._res, self.devices[0], cpu)
            else:
                self._faiss_only = _faiss.index_cpu_to_all_gpus(cpu, ngpu=len(self.devices))
        return self._faiss_only

    def _ready(self, k):
        X = self._array()
        if (len(X) < MIN_COLS or not torch.cuda.is_available() or self.mode == "faiss"
                or not _bounds.acc_height_ok(self.d, _pad_dim(self.d))):      # Assumption 1: H <= 4d
            if self.mode != "faiss":
                _log(f"{len(X):,} vectors, d = {self.d}: outside the checked range, searching with FAISS itself")
            self.mode = "faiss"
            return None
        if self._shards is None:
            lb = 0 if (LOWP_COPY is False and PRECISION == "fp16") else _LOWP_BYTES["int8" if PRECISION == "int8f" else PRECISION]
            need = len(X) * self.d * 4 + (-(-len(X) // CH_MAX) * CH_MAX) * _pad_dim(self.d) * lb \
                + RESERVE
            free = min(torch.cuda.mem_get_info(dv)[0] for dv in self.devices)
            nocopy = False
            # the copy must also leave room for FAISS's own temporary memory (bfKnn in calibrate() and for delegated
            # rows): FAISS 1.8 bfKnn segfaults instead of raising when that allocation fails (LAION 44M, d = 512)
            if need + (FAISS_HEADROOM if (lb and not NO_FAISS) else 0) > free and LOWP_COPY == "auto" and PRECISION == "fp16":
                need = len(X) * self.d * 4 + RESERVE          # no fp16 copy: 4 B/element, like FAISS
                nocopy = True
                _log(f"{len(X):,} vectors: no room for the fp16 copy -> fp16 tiles converted on the fly")
            if need > free:
                _log(f"{len(X):,} vectors need ~{need/2**30:.0f} GiB per GPU, {free/2**30:.0f} GiB free: FAISS")
                self.mode = "faiss"
                return None
            t = time.time()
            self._shards = [_Shard(dv, X) for dv in self.devices]
            for s in self._shards:
                s.force_nocopy = nocopy
            lim = 6.0e4 if PRECISION == "fp16" else 3.0e38
            if not all(s.finite and s.absmax <= lim and s.xmax < 1e15 for s in self._shards):
                _log("index holds non-finite or out-of-range values: FAISS")
                self._shards = None; self.mode = "faiss"; torch.cuda.empty_cache(); return None
            for s in self._shards:
                s.build_lowp(PRECISION)
            if WARM_KERNELS or (WARM_KERNELS is None and len(self._shards) > 1):
                for s in self._shards:                   # serially, before any threaded search
                    s.warm_kernels()
            if FALLBACK in ("index", "auto") and not NO_FAISS:
                need_i = len(X) * self.d * 4 + RESERVE + (12 << 30)   # + FAISS's own temp memory at large k
                if FALLBACK == "index" or min(torch.cuda.mem_get_info(dv)[0] for dv in self.devices) > need_i:
                    for s in self._shards:
                        s.build_faiss_index(X)
            self.fallback = "index" if self._shards[0].fidx is not None else "bfknn"
            global _TIEEMU
            if (EMULATE != "off" or TDTR != "off") and _TIEEMU is None:
                _TIEEMU = _load_tieemu()
            if CALIBRATE:
                self.calibration = [calibrate(s) for s in self._shards]
                if not all(c["ok"] for c in self.calibration):
                    _log(f"calibration FAILED ({self.calibration}): searching with FAISS")
                    self._shards = None; self.mode = "faiss"; torch.cuda.empty_cache()
                    return None
            self.mode = "twinflat"
            self._share()
            for dv in self.devices:
                free_reset(dv)                           # FAISS / TieEmu allocated during the build and calibration
            _log(f"{len(X):,} x {self.d} on GPU {self.devices} in {time.time()-t:.1f}s"
                 f"{'; calibration ok' if CALIBRATE else ''}")
        return fp16_gate(self, self._shards, PRECISION)      # r2

    def _batch(self, sh, q, b0, b1, k, thr, st, D, I, rows, topk_cut=False):
        """one batch; on a candidate blow-up or out-of-memory, split it, and below 256 rows delegate it (fp64-exact
        mode: a threshold batch is first retried once on the fp64 top-k path, whose candidates stay ~k per row)"""
        try:
            g = self._ref_graph(sh, q, b0, b1, k, thr, topk_cut)
            if g is not None:                                 # pass 1 as one CUDA graph (graphcanon.GraphRefIP)
                t_b = time.perf_counter()
                d_, i_, r_ = g.run(np.ascontiguousarray(q[b0:b1]))
                sh._last_mode = "pass1"; sh._bad_np = None; sh._tail_np = None; sh._fused_over = None
                if not PROFILE:
                    sh.pass1_rate[_emu_bucket(k)] = (time.perf_counter() - t_b) / (b1 - b0)
                sh.tie_frac[_emu_bucket(k)] = len(r_) / (b1 - b0)
                st["tie_rows"] = st.get("tie_rows", 0) + len(r_)
                st["graph_rows"] = st.get("graph_rows", 0) + (b1 - b0)
                D[b0:b1], I[b0:b1] = d_, i_
                rows.append(r_.astype(np.int64) + b0)
                _path(st, "pass1", (b1 - b0) - len(r_))
                st["pass1_rows"] = st.get("pass1_rows", 0) + (b1 - b0)
                return
            # (topk_cut only when set: the L2 shards share _batch and have no such argument)
            d_, i_, r_ = sh.search(q[b0:b1], k, thr, st, topk_cut=True) if topk_cut else sh.search(q[b0:b1], k, thr, st)
            D[b0:b1], I[b0:b1] = d_, i_
            rows.append(r_ + b0)
            mode = getattr(sh, "_last_mode", "pass1")         # R6 counters
            _path(st, {"all": "tdtr_all", "il2_all": "il2_all"}.get(mode, "pass1"), (b1 - b0) - len(r_))
            if mode not in ("all", "il2_all"):
                st["pass1_rows"] = st.get("pass1_rows", 0) + (b1 - b0)
            bn = getattr(sh, "_bad_np", None)
            if bn is not None and len(bn):
                st.setdefault("_bad", []).append(bn + b0)
            tn = getattr(sh, "_tail_np", None)                 # ragged-tile rows (reason "ragged_tile")
            if tn is not None and len(tn) and TIE_ORDER != "faiss":
                st.setdefault("_tail", []).append(tn + b0)
            sh._tail_np = None
        except (CandidateOverflow, _CO, torch.OutOfMemoryError) as e:
            torch.cuda.empty_cache()
            if isinstance(e, torch.OutOfMemoryError):
                free_reset(sh.dev)
            if TIE_ORDER == "fp64" and thr is not None and not topk_cut and k <= MAX_K:
                st["thr64_topk_retries"] = st.get("thr64_topk_retries", 0) + 1
                _log(f"rows {b0}-{b1}: {type(e).__name__} on the threshold path; fp64 top-k path + filter")
                self._batch(sh, q, b0, b1, k, thr, st, D, I, rows, topk_cut=True)
                return
            st["splits"] = st.get("splits", 0) + 1
            if b1 - b0 <= 256:
                _log(f"rows {b0}-{b1}: {type(e).__name__}; " + ("answered by the fp64 brute force (core.fp64_topk)"
                     if TIE_ORDER == "fp64" else "delegated to FAISS"))
                rows.append(np.arange(b0, b1))
                st.setdefault("_ov", []).append(np.arange(b0, b1))
                return
            mid = (b0 + b1) // 2
            self._batch(sh, q, b0, mid, k, thr, st, D, I, rows, topk_cut)
            self._batch(sh, q, mid, b1, k, thr, st, D, I, rows, topk_cut)

    def _ref_graph(self, sh, q, b0, b1, k, thr, topk_cut):
        """the captured reference-byte pass 1 for this batch shape, or None (the non-graph pass 1 runs)"""
        if not (GRAPH_REF and TIE_ORDER == "faiss" and thr is None and not topk_cut and PRECISION == "fp16"
                and type(sh) is _Shard and sh._topk_kernel() == "fused" and getattr(sh, "Xlp", None) is not None
                and MARGIN is None and MARGIN_MULT >= 1.0 and BOUND == "aposteriori" and k <= MAX_K
                and len(self._shards or ()) == 1):            # one GPU (replica threads: not validated with graphs)
            return None
        from . import graphcanon as _gc
        M = b1 - b0
        if M > _gc.ROWS_MAX or k > _gc.K_MAX or sh.tdtr_all_mode(k):
            return None
        qb = q[b0:b1]
        qn = np.sqrt((qb.astype(np.float64) ** 2).sum(1)) * (1 + 2.0 ** -30)
        if not (np.isfinite(qb).all() and np.abs(qb).max(initial=0.0) <= 6.0e4 and (qn * sh.xmax <= 3.0e4).all()):
            return None
        cache = sh.__dict__.setdefault("_ref_graphs", {})
        if (M, k) not in cache:
            try:
                cache[(M, k)] = _gc.GraphRefIP(sys.modules[__name__], sh, M, k)
                GRAPH_NOTES[(sh.devno, M, k)] = "captured"
            except Exception as e:  # noqa: BLE001  (no graph: the non-graph pass 1 answers)
                if _alloc_failure(e):
                    torch.cuda.empty_cache()
                cache[(M, k)] = None
                GRAPH_NOTES[(sh.devno, M, k)] = f"not captured: {type(e).__name__}: {str(e)[:200]}"
        return cache[(M, k)]

    def _faiss_handover(self, q, k):
        """FAISS's answer for a call the dispatch floor hands over: with a FAISS GpuIndexFlatIP replica on every shard
        (FALLBACK index), each replica's own search() on its contiguous part of the host queries (IndexReplicas'
        split, one thread per GPU), the results written straight into the host arrays -- FAISS's own call, without
        TwinFlat's per-segment device round trip; else _faiss_on_shards (bfKnn on the fp32 copies)"""
        shards = self._shards
        if not HANDOVER_DIRECT or not shards or any(s.fidx is None for s in shards):
            D, I = self._faiss_on_shards(q, k)
            return D, I, "shards"
        n = len(q)
        D = np.empty((n, k), np.float32); I = np.empty((n, k), np.int64)
        parts = replica_parts(n, len(shards))

        def one(si):
            idx = parts[si]
            if len(idx):
                a, b = int(idx[0]), int(idx[-1]) + 1
                try:                                  # FAISS writes straight into the result rows (no copy)
                    shards[si].fidx.search(q[a:b], k, D=D[a:b], I=I[a:b])
                except RuntimeError:                  # FAISS temp memory held by torch's cache: release, retry
                    with torch.cuda.device(shards[si].dev):
                        torch.cuda.empty_cache()
                    shards[si].fidx.search(q[a:b], k, D=D[a:b], I=I[a:b])
        if len(shards) == 1:
            one(0)
        else:
            errs = []

            def guarded(si):
                try:
                    one(si)
                except BaseException as e:  # noqa: BLE001
                    errs.append(e)
            th = [threading.Thread(target=guarded, args=(si,)) for si in range(len(shards))]
            [t.start() for t in th]; [t.join() for t in th]
            if errs:
                raise errs[0]
        return D, I, "direct"

    def _faiss_on_shards(self, q, k):
        """FAISS (bfKnn) answers for all rows, split over the replicas like the TwinFlat path"""
        D = np.empty((len(q), k), np.float32); I = np.empty((len(q), k), np.int64)
        for si, idx in enumerate(replica_parts(len(q), len(self._shards))):
            for s0, sl in faiss_segments(len(idx), self.d):
                seg = idx[s0:s0 + sl]
                d_, i_ = self._shards[si].faiss_rows(q[seg], k, pad=False)     # exactly FAISS's own call
                D[seg], I[seg] = d_.cpu().numpy(), i_.cpu().numpy()
        return D, I

    def _canonical(self):
        """the canonical-mode searcher of this index (TIE_ORDER = "canonical"; twinflat/canonical.py)"""
        c = getattr(self, "_canon", None)
        if c is None:                                         # rebuilt after add() / reset() (_drop)
            from . import canonical as _cn
            cls = _cn.CanonicalL2 if self.metric_type == _faiss.METRIC_L2 else _cn.CanonicalIP
            self._canon = c = cls(sys.modules[__name__], self)
        return c

    def search(self, x, k, *a, **kw):
        if TIE_ORDER == "canonical":                          # RN32 score, identifier tie-break (canonical.py)
            if THRESHOLD is not None:
                raise ValueError("canonical mode is a top-k mode (THRESHOLD must be None)")
            self._array()
            return self._canonical().search(x, k)
        if NO_FAISS:
            raise _faiss.FaissUnavailable(f"only canonical order is available here: {_plat.REASON}")
        if not AUTO_DISPATCH or TIE_ORDER == "fp64":          # FAISS cannot serve the fp64 contract
            return self._search_twin(x, k)
        q = np.ascontiguousarray(x, dtype="float32")
        n = len(q)
        if n == 0 or self._ready(k) is None or k > MAX_K:
            return self._search_twin(q, k)
        key = self.dispatch_key(k, n, THRESHOLD)
        dec = self._dispatch.get(key)
        if dec is None:                      # first call: warm-up (Triton autotuning, allocations), not timed
            D, I = self._search_twin(q, k)
            self._dispatch_t[key] = ([], [])
            if self._twin_settled(k):        # R6: nothing left to settle (e.g. one-tile index): sample next call
                self._dispatch[key] = "probe"
            else:
                self._dispatch[key] = "settle"
            return D, I
        if dec == "settle":                  # TwinFlat's own per-bucket choices (TDTR probe / trials) still running
            t0 = time.perf_counter()
            D, I = self._search_twin(q, k)
            if THRESHOLD is None:            # these calls count as samples too
                self._dispatch_t[key][0].append(time.perf_counter() - t0)
            nset = self._dispatch_t.get(("settle",) + key, 0) + 1
            self._dispatch_t[("settle",) + key] = nset
            if self._twin_settled(k) or nset >= DISPATCH_SETTLE_MAX:
                self._dispatch[key] = "probe"
            return D, I
        if dec == "faiss":
            t0 = time.perf_counter()
            D, I, route = self._faiss_handover(q, k)
            if THRESHOLD is not None:
                D, I = faiss_contract_threshold(D, I, THRESHOLD)
            self.last_stats = {"queries": n, "k": k, "path": "faiss (dispatch)", "delegated_rows": n,
                               "dispatch_key": key, "handover_route": route, "wall_s": time.perf_counter() - t0,
                               **self._faiss_call_stats(n, "dispatch")}
            self.stats["queries"] += n; self.stats["searches"] += 1
            return D, I
        if dec == "onescan":                  # the one-scan list builder was the fastest candidate
            t0 = time.perf_counter()
            out = self._search_onescan(q, k)
            if out is not None:
                self.last_stats = {"queries": n, "k": k, "path": "onescan (dispatch)", "delegated_rows": 0,
                                   "dispatch_key": key, "wall_s": time.perf_counter() - t0, **out[2]}
                self.stats["queries"] += n; self.stats["searches"] += 1
                self._choice_drift(key, out[0])
                return out[0], out[1]
            self._dispatch[key] = "twinflat"  # it cannot serve this call: back to the other route for good
        t0 = time.perf_counter()
        D, I = self._search_twin(q, k)
        t_twin = time.perf_counter() - t0
        if dec == "probe":
            tw, tf = self._dispatch_t.setdefault(key, ([], []))
            tw.append(t_twin)
            if len(tf) < DISPATCH_SAMPLES:
                t0 = time.perf_counter()
                Df, If, _r = self._faiss_handover(q, k)   # timed exactly as a handed-over call would run
                tf.append(time.perf_counter() - t0)
                self._onescan_probe(key, q, k, Df, If)    # r16
                if len(tf) == DISPATCH_SAMPLES:
                    self._onescan_release()               # the trials below run with the memory of a normal call
            # FAISS and the one-scan builder have their samples. The decision waits until TwinFlat's own trial of whole
            # batches against rows mode is frozen, so TwinFlat is represented by the minimum of its warmed-up routes
            if len(tf) >= DISPATCH_SAMPLES and (THRESHOLD is not None or self._twin_settled(k) or len(tw) >= DISPATCH_HOLD_MAX):
                a, b = min(tw), min(tf)
                self._dispatch[key] = "faiss" if b * (1.0 + DISPATCH_MARGIN) < a else "twinflat"
                ts = self._onescan_t.get(key)
                if ts and min(ts) * (1.0 + ONESCAN_MARGIN) < (b if self._dispatch[key] == "faiss" else a):
                    self._dispatch[key] = "onescan"
                elif self._onescan_t.get(key) is not None:
                    self._onescan_release()
                _log(f"dispatch k={k} nq~2^{key[2]}: TwinFlat min {a*1e3:.1f} ms, FAISS min {b*1e3:.1f} ms, one scan "
                     f"{f'min {min(ts)*1e3:.1f} ms' if ts else 'not used'} over {len(tw)} / {len(tf)} calls -> {self._dispatch[key]}")
                if ts:
                    self._choice[key] = {"tie": self._tie_share(D), "drift": 0, "n": self._choice.get(key, {}).get("n", 0)}
        elif dec == "twinflat":
            self._choice_drift(key, D)
        return D, I

    # ── r16: the one-scan list builder (plists.py) on a one-GPU index ──
    def _search_onescan(self, q, k, again=True):
        """(D, I, stats) of plists.search on the whole index, or None when it cannot run"""
        from . import plists as _pl
        sh = self._shards[0]
        nT = -(-sh.N // sh.tile_cols)
        try:
            with torch.cuda.device(sh.dev):
                q32 = torch.from_numpy(q).to(sh.dev)
                be = _pl.L2Backend(sys.modules[__name__], self, sh, q32) if self.metric_type == _faiss.METRIC_L2 \
                    else _pl.IPBackend(sys.modules[__name__], sh, q32)
                free = max(1 << 30, (free_avail(sh.dev) - (2 << 30)) // (1 if again else 2))   # half the budget at the second try
                _, D, I, st = _pl.search(be, k, _pl.SoloComm(), [(0, nT)], nT, free)
                return _d2h(D), _d2h(I), {"onescan": {a: st.get(a) for a in ("batches", "flag", "flag_rows", "kept")}}
        except (_pl.Unavailable, torch.OutOfMemoryError) as e:
            if again and isinstance(e, torch.OutOfMemoryError):
                again = "retry"
            _log(f"one scan k={k}: {'out of memory, tried once more' if again == 'retry' else 'not used'} ({type(e).__name__}: {str(e)[:120]})")
            self._onescan_release()
            if again != "retry":
                return None
        # outside the handler, so the tensors of the failed call are free
        _pl.ws_release(); torch.cuda.empty_cache(); free_reset(sh.dev)
        return self._search_onescan(q, k, again=False)

    @staticmethod
    def _tie_share(D):
        """share of (at most 256, evenly spaced) rows with two equal keys in the answer; None below 64 rows. It is read
        from the output, so it is the same whichever route answered"""
        if len(D) < 64 or D.shape[1] < 2:
            return None
        d = D[::max(1, len(D) // 256)]
        return float((d[:, 1:] == d[:, :-1]).any(1).mean())

    def _choice_drift(self, key, D):
        """a frozen choice between the one-scan builder and the other route is timed again when the tie share of
        ROUTE_RETRIAL_CALLS calls in a row is ROUTE_RETRIAL_TIE away from the share at the decision (at most
        ROUTE_RETRIAL_MAX times per class). Speed only: every route returns the same bytes"""
        c = self._choice.get(key)
        if c is None or c["n"] >= ROUTE_RETRIAL_MAX:
            return
        t = self._tie_share(D)
        if t is None or c["tie"] is None:
            return
        c["drift"] = c["drift"] + 1 if abs(t - c["tie"]) >= ROUTE_RETRIAL_TIE else 0
        if c["drift"] >= ROUTE_RETRIAL_CALLS:
            _log(f"dispatch k={key[0]} nq~2^{key[2]}: tie share {t:.2f} (was {c['tie']:.2f}): timed again")
            c["n"] += 1; c["drift"] = 0
            self._dispatch[key] = "probe"; self._dispatch_t[key] = ([], []); self._onescan_t.pop(key, None)

    def _onescan_release(self):
        """its memory between calls goes back unless a call class of this index uses it"""
        if "onescan" not in self._dispatch.values():
            from . import plists as _pl
            _pl.ws_release()

    def _onescan_probe(self, key, q, k, Df, If):
        """time one call of the one-scan builder next to FAISS and the other route; its first call of a class is a warm-up.
        FAISS's answer is at hand, so the bytes are compared, and a difference turns the builder off for the class"""
        if (ONESCAN != "auto" or TIE_ORDER != "faiss" or THRESHOLD is not None or PROFILE or not self._shards
                or len(self._shards) != 1 or self._shards[0].N < 2 * self._shards[0].tile_cols):
            return
        ts = self._onescan_t.get(key, [])
        if ts is None:
            return
        for _ in range(1 if ts else 2):
            t0 = time.perf_counter()
            out = self._search_onescan(q, k)
            t1 = time.perf_counter() - t0
            if out is None or out[0].tobytes() != Df.tobytes() or out[1].tobytes() != If.tobytes():
                if out is not None:
                    _log(f"one scan k={k}: bytes differ from FAISS: off")
                self._onescan_t[key] = None
                return
        self._onescan_t[key] = ts + [t1]

    def _acc_paths(self, st):
        """R6: add a call's path counters to index.stats (rows_by_path, faiss_rows_by_reason and the row counts)"""
        S = self.stats
        for key in ("rows_by_path", "faiss_rows_by_reason"):
            d_ = S.setdefault(key, {})
            for kx, v in (st.get(key) or {}).items():
                d_[kx] = d_.get(kx, 0) + v
        for key in ("emulated_rows", "emu_faiss_rows", "pass1_rows", "tdtr_answered_rows", "tdtr_all_answered_rows",
                    "tdtr_all_delegated_rows", "tdtr_rowtiles_total"):
            v = st.get(key)
            if isinstance(v, (int, float)):
                S[key] = S.get(key, 0) + v
        if st.get("per_gpu"):
            pg = S.setdefault("per_gpu", {})
            for g in st["per_gpu"]:
                e = pg.setdefault(g["device"], {"queries": 0, "rows_by_path": {}, "faiss_rows_by_reason": {}})
                e["queries"] += g["queries"]
                for key in ("rows_by_path", "faiss_rows_by_reason"):
                    for kx, v in g[key].items():
                        e[key][kx] = e[key].get(kx, 0) + v

    def _faiss_call_stats(self, n, reason):
        """per-call and accumulated counters of a call FAISS answers as a whole"""
        st = {"rows_by_path": {"faiss": n} if n else {}, "faiss_rows_by_reason": {reason: n} if n else {}}
        self._acc_paths(st)
        return st

    def _share(self):
        """R6: one decision state for all replicas (TDTR choice, whole-batch state, loss counters)"""
        if not self._shards:
            return
        shared = ({}, {}, {})
        for sh in self._shards:
            sh.tdtr_choice, sh.all_state, sh.all_losses = shared
        self._dec = {"tdtr_losses": {}, "retakes": {}, "hist": {},
                     # r3 route trials: shape = k bucket -> size class the shared all_state entry belongs to;
                     # saved = (k bucket, size class) -> parked state; trial = (k bucket, size class) -> samples;
                     # route = (k bucket, size class) -> the frozen decision's record (index.route_state())
                     "shape": {}, "saved": {}, "trial": {}, "route": {}, "retrials": {}}

    @staticmethod
    def _inliers(vals, ref=None):
        """timing samples kept: <= OUTLIER_MULT x the median of the call's samples (3 or more), x the smaller one
        (2), x the last accepted value (1; kept when there is none)"""
        if not vals:
            return []
        if len(vals) >= 3:
            base = float(np.median(vals))
        elif len(vals) == 2:
            base = min(vals)
        else:
            base = ref if ref else vals[0]
        return [v <= OUTLIER_MULT * base for v in vals]

    def _retake(self, what, key, nbad):
        n = self._dec["retakes"].get((what, key), 0)
        if nbad and n < RETAKE_MAX:
            self._dec["retakes"][(what, key)] = n + 1
            _log(f"k bucket {key}: {nbad} outlier {what} sample(s) (> {OUTLIER_MULT:g}x their peers): re-taken")
            return True
        self._dec["retakes"][(what, key)] = 0
        return False

    def _route_shape(self, k, n):
        """before a top-k call of n rows: bring the whole-batch state of this call's size class
        (floor(log2 n)) into the shared all_state entry of the k bucket, parking the other class's state (frozen
        decision or trial in progress)"""
        if ROUTE_TRIALS != "on" or TDTR_ALL != "auto" or PROFILE or not self._shards or n <= 0:
            return
        if not hasattr(self, "_dec"):
            self._share()
        s0 = self._shards[0]
        if not hasattr(s0, "all_state"):
            return
        key = _emu_bucket(k)
        sb = int(np.floor(np.log2(n)))
        dec = self._dec
        cur = dec["shape"].get(key)
        if cur == sb:
            return
        if cur is not None:
            # the class left is parked as it is, an unfinished trial included (its samples stay in dec["trial"]):
            # it goes on with its next call, so calls of interleaved sizes still finish their trials
            dec["saved"][(key, cur)] = s0.all_state.get(key)
        new = dec["saved"].get((key, sb))
        if new is None:
            s0.all_state.pop(key, None)
        else:
            s0.all_state[key] = new
        s0.all_losses.pop(key, None)
        dec["shape"][key] = sb

    def route_state(self):
        """the frozen whole-batch / rows-mode decisions: {(k bucket, log2 rows): record}"""
        return {f"{a}:{b}": dict(v) for (a, b), v in getattr(self, "_dec", {}).get("route", {}).items()}

    def _decide_route(self, key, shs, wall, n):
        """the whole-batch decision of one k bucket and size class from A/B trials timed
        with one clock (wall seconds of the whole call per row); see the ROUTE_TRIALS comment. Called after every
        top-k call; in the frozen states it does two dictionary look-ups and one comparison."""
        s0 = shs[0]
        dec = self._dec
        sb = dec["shape"].get(key)
        stt = s0.all_state.get(key)
        tot = sum(max(s._call_rows, 0) for s in shs)
        if stt in ("on", "off"):
            rec = dec["route"].get((key, sb))
            if rec is None or not tot or dec["retrials"].get((key, sb), 0) >= ROUTE_RETRIAL_MAX:
                return
            # tie-row fraction of this call in the frozen route's own count (whole batches: TDTR's tied rows;
            # rows mode: the rows pass 1 delegated), against the same count at decision time
            tf_ = [s.tie_frac.get(key) for s in shs if s.tie_frac.get(key) is not None]
            if not tf_:
                return
            tie = float(np.mean(tf_))
            if abs(tie - rec["tie"]) >= ROUTE_RETRIAL_TIE:
                rec["drift"] = rec.get("drift", 0) + 1
                if rec["drift"] >= ROUTE_RETRIAL_CALLS:
                    _log(f"k bucket {key} (2^{sb} rows): tie-row fraction {tie:.2f} (was {rec['tie']:.2f} at the "
                         f"route decision): the decision is re-opened")
                    dec["retrials"][(key, sb)] = dec["retrials"].get((key, sb), 0) + 1
                    dec["route"].pop((key, sb), None)
                    dec["trial"].pop((key, sb), None)
                    s0.all_state.pop(key, None)              # rows mode next; the gate below decides about a trial
            else:
                rec["drift"] = 0
            return
        if stt is None:
            rs = [s._smp[("rows", key)] for s in shs if ("rows", key) in s._smp]
            tie = sum(r[1] for r in rs)
            if not (rs and tot and tie):
                return
            # any tied row answered by TDTR in rows mode starts the trial; "low" (below r2's fraction) marks
            # the trials that stop early (ROUTE_TRIAL_ABORT); r0 = this rows-mode call on the trial's clock
            dec["trial"][(key, sb)] = {"all": [], "rows": [], "low": tie < TDTR_ALL_TRY * tot, "tie_gate": tie / tot,
                                       "r0": (wall / n) if (n and wall is not None) else None}
            s0.all_state[key] = "warm"                       # next call: whole batches (warm-up), then the trials
            return
        if not n or wall is None:
            return
        tr = dec["trial"].setdefault((key, sb), {"all": [], "rows": []})
        if stt == "warm":
            if any(("all", key) in s._smp for s in shs):     # the warm-up whole batch ran
                s0.all_state[key] = "trial"
            return
        if stt == "trial":
            if not any(("all", key) in s._smp for s in shs):
                return                                       # no whole batch in this call (e.g. it was handed over)
            tr["all"].append(wall / n)
            tr["tie_all"] = float(np.mean([s.tie_frac.get(key, 0.0) for s in shs]))
            if self._route_abort(tr):                        # hopeless at few tied rows: rows mode at once
                self._route_freeze(dec, key, sb, tr, s0.all_state, "off", "", early=True)
                return
            s0.all_state[key] = "trial_rows"
            return
        if stt != "trial_rows":
            return
        if any(("all", key) in s._smp for s in shs):
            return
        tr["rows"].append(wall / n)
        tr["tie_rows"] = float(np.mean([s.tie_frac.get(key, 0.0) for s in shs]))
        if self._route_abort(tr):
            self._route_freeze(dec, key, sb, tr, s0.all_state, "off", "", early=True)
            return
        if self._route_more(tr):
            s0.all_state[key] = "trial"
            return
        self._route_freeze(dec, key, sb, tr, s0.all_state, "on" if min(tr["all"]) < min(tr["rows"]) else "off", "")

    @staticmethod
    def _route_abort(tr):
        """a trial that started below r2's tie-row fraction stops as soon as its first timed whole batch costs
        >= ROUTE_TRIAL_ABORT x rows mode (r0: the call that started the trial; else the first timed rows-mode call)"""
        if not tr.get("low") or len(tr["all"]) != 1 or ROUTE_TRIAL_ABORT <= 0:
            return False
        ref = tr["rows"][0] if tr["rows"] else tr.get("r0")
        return ref is not None and tr["all"][0] >= ROUTE_TRIAL_ABORT * ref

    @staticmethod
    def _route_more(tr):
        """another pair of trial calls: fewer than ROUTE_TRIAL_N each, or a route's two best samples disagree"""
        na = min(len(tr["all"]), len(tr["rows"]))

        def spread(v):
            b = sorted(v)[:2]
            return len(b) < 2 or b[1] > (1.0 + ROUTE_TRIAL_SPREAD) * b[0]
        return na < ROUTE_TRIAL_N or ((spread(tr["all"]) or spread(tr["rows"])) and na < ROUTE_TRIAL_N + ROUTE_TRIAL_EXTRA)

    @staticmethod
    def _route_freeze(dec, key, sb, tr, put, state, what, early=False):
        """freeze the decision of (k bucket, size class): put = the state dict (IP) or a setter (L2 il2)"""
        whole = state == "on"
        if callable(put):
            put(key, state)
        else:
            put[key] = state
        A = min(tr["all"]); R = min(tr["rows"]) if tr["rows"] else tr.get("r0")
        dec["route"][(key, sb)] = {"state": state, "all_us_row": A * 1e6, "rows_us_row": (R or 0.0) * 1e6,
                                   "samples": [len(tr["all"]), len(tr["rows"])], "early_stop": early,
                                   "tie": tr.get("tie_all" if whole else "tie_rows", tr.get("tie_gate", 0.0)),
                                   "retrials": dec["retrials"].get((key, sb), 0),
                                   "all": [x * 1e6 for x in tr["all"]], "rows": [x * 1e6 for x in tr["rows"]]}
        dec["trial"].pop((key, sb), None)
        _log(f"{what}k bucket {key} (2^{sb} rows): route trial, whole batches {A*1e6:.1f} us/row, rows mode "
             f"{(R or 0.0)*1e6:.1f} us/row (minimum of {len(tr['all'])} / {max(len(tr['rows']), 1)} calls, one clock"
             f"{'; stopped early' if early else ''}) -> {'whole batches' if whole else 'rows mode'} (frozen)")

    def _decide(self, k, probe_only=False, wall=None, n=0):
        """R6: per-k-bucket run-time decisions from every replica's samples of this call, applied to all replicas.
        TDTR probe: TDTR is kept unless it is >= TDTR_OFF_MARGIN slower than FAISS (rows aggregated over the
        replicas) on TDTR_OFF_LOSSES probing calls; whole batches: tried when the call's tie rows reach TDTR_ALL_TRY
        of its rows (all replicas), kept unless >= ALL_OFF_MARGIN slower than rows mode on ALL_OFF_LOSSES calls.
        Outlier samples are discarded and re-taken (_inliers, RETAKE_MAX)."""
        shs = [s for s in (self._shards or []) if hasattr(s, "_smp") and s.tdtr_usable()]
        # R6 fix (23 Oct): no THRESHOLD test here. A threshold call on the top-k path runs a plain top-K call
        # (_search_twin(q, k, _thr=None)), which must persist its TDTR / whole-batch decisions like any top-K call;
        # a call on the fused threshold path (thr set) persists its TDTR probe only (probe_only: whole batches are
        # a top-K path). With the old THRESHOLD test / top-K-only call site every threshold call re-ran the TDTR
        # first-use probe and never tried whole batches.
        if PROFILE or not shs or TIE_ORDER != "faiss":
            return
        if not hasattr(self, "_dec"):
            self._share()
        key = _emu_bucket(k)
        s0 = shs[0]
        hist = self._dec["hist"]
        # 1. TDTR probe
        pr = [s._smp[("probe", key)] for s in shs if ("probe", key) in s._smp]
        if pr and TDTR == "auto" and s0.tdtr_choice.get(key) is None:
            rt = [p[0] / p[2] for p in pr]; rf = [p[1] / p[2] for p in pr]
            ok = [a and b for a, b in zip(self._inliers(rt, hist.get(("tdtr", key))),
                                          self._inliers(rf, hist.get(("faiss", key))))]
            if not self._retake("probe", key, ok.count(False)):
                kp = [p for p, o in zip(pr, ok) if o] or pr
                n = sum(p[2] for p in kp)
                RT, RF = sum(p[0] for p in kp) / n, sum(p[1] for p in kp) / n
                hist[("tdtr", key)], hist[("faiss", key)] = RT, RF
                losses = self._dec["tdtr_losses"]
                if RT >= (1.0 + TDTR_OFF_MARGIN) * RF:
                    losses[key] = losses.get(key, 0) + 1
                    if losses[key] >= TDTR_OFF_LOSSES:
                        s0.tdtr_choice[key] = "off"
                else:
                    losses[key] = 0
                    s0.tdtr_choice[key] = "tdtr"
                _log(f"k bucket {key}: TDTR {RT*1e6:.1f} us/row, FAISS {RF*1e6:.1f} us/row over {len(kp)} "
                     f"replica(s) -> {s0.tdtr_choice.get(key, f're-probe (loss {losses[key]})')}")
        # 2. whole batches
        if probe_only:
            return
        if TDTR_ALL != "auto" or s0.tdtr_choice.get(key) != "tdtr" and TDTR != "on":
            return
        if ROUTE_TRIALS == "on":                             # A/B trials with one clock, then frozen
            self._decide_route(key, shs, wall, n)
            return
        stt = s0.all_state.get(key)
        if stt is None:
            rs = [s._smp[("rows", key)] for s in shs if ("rows", key) in s._smp]
            tie = sum(r[1] for r in rs); tot = sum(max(s._call_rows, 0) for s in shs)
            if rs and tot and tie >= TDTR_ALL_TRY * tot:
                s0.all_state[key] = "warm"                   # next call: whole batches (warm-up), then trials
            return
        al = [(s._smp[("all", key)], s.rows_cost.get(key)) for s in shs if ("all", key) in s._smp]
        if not al:
            return
        if stt == "warm":
            s0.all_state[key] = "trial"
            return
        if stt not in ("trial", "on"):
            return
        ra = [a[0] / max(a[1], 1) for a, _ in al]
        ok = self._inliers(ra, hist.get(("all", key)))
        if self._retake("whole", key, ok.count(False)):
            return
        kp = [x for x, o in zip(al, ok) if o] or al
        A = sum(a[0] for a, _ in kp) / max(1, sum(a[1] for a, _ in kp))
        rc = [r for _, r in kp if r is not None]
        R = float(np.mean(rc)) if rc else None
        hist[("all", key)] = A
        mg = ALL_OFF_MARGIN_FUSED if TOPK_KERNEL == "fused" else ALL_OFF_MARGIN
        if R is not None and A >= (1.0 + mg) * R:
            s0.all_losses[key] = s0.all_losses.get(key, 0) + 1
            if s0.all_losses[key] >= ALL_OFF_LOSSES:
                s0.all_state[key] = "off"
        else:
            s0.all_losses[key] = 0
            s0.all_state[key] = "on"
        if stt == "trial" or s0.all_state[key] != stt:
            _log(f"k bucket {key}: whole batches {A*1e6:.1f} us/row, rows mode {(R or 0)*1e6:.1f} us/row over "
                 f"{len(kp)} replica(s) -> {s0.all_state[key]} (losses {s0.all_losses.get(key, 0)})")

    def _twin_settled(self, k):
        """no per-bucket TDTR decision of this k pending on any shard (probe, verification, whole-batch trial) that a
        repeat of the last call would still make. A TDTR probe needs >= TDTR_PROBE_ROWS rows at _fix_tdtr: a call that
        hands it 1 .. TDTR_PROBE_ROWS - 1 rows never probes, so it counts as settled (the rows take the TwinFlat 1.0
        path, whose own emulator probe, if any, ran inside that call)"""
        if self._shards is None:
            return True
        key = _emu_bucket(k)
        for sh in self._shards:
            if not sh.tdtr_usable():
                continue
            last = sh.tdtr_last_rows.get(key, 0)
            if TDTR == "auto" and key not in sh.tdtr_choice and last >= TDTR_PROBE_ROWS:
                return False                         # e.g. a probe that raised before its choice (retried)
            choice = "tdtr" if TDTR == "on" else sh.tdtr_choice.get(key)
            if choice == "tdtr" and key not in sh.tdtr_verified and last > 0:
                return False                         # first-use verification inconclusive: retried next call
            if sh.all_state.get(key) in ("warm", "trial", "trial_rows"):
                return False
            # tied rows and no state yet. The call that probed TDTR (or re-opened the trial) leaves no rows-mode sample;
            # the next call starts the trial of whole batches against rows mode
            if (choice == "tdtr" and last > 0 and sh.all_state.get(key) is None and ROUTE_TRIALS == "on" and TDTR_ALL == "auto"
                    and THRESHOLD is None and TIE_ORDER == "faiss" and not PROFILE):
                return False
        return True

    @staticmethod
    def dispatch_key(k, n, threshold=None):
        """the dispatch floor's key of a call: (k, top-k (True) / threshold (False), floor(log2 n)) -- n = query
        rows of the call, rounded DOWN to a power of two (calls of 512..1023 rows share a key)"""
        return (int(k), threshold is None, int(np.floor(np.log2(n))) if n > 0 else -1)

    def dispatch_state(self):
        """the dispatch floor's state: {key: "settle" | "probe" | "faiss" | "twinflat"} (see dispatch_key)"""
        return dict(self._dispatch)

    def _pairs_per_row(self, q, thr, shards):
        """estimated pairs with score >= thr per query row: <= 256 rows against every 64th column (all replicas)"""
        tot = 0.0
        m = min(len(q), 256)
        for sh in shards:
            with torch.cuda.device(sh.dev):
                qq = torch.from_numpy(np.ascontiguousarray(q[:m])).to(sh.dev)
                cnt = 0
                for a in range(0, sh.N, 1 << 22):
                    xs = sh.X32[a:min(a + (1 << 22), sh.N):64]
                    cnt += int((qq @ xs.T >= thr).sum())
                tot += cnt * 64.0 / max(m, 1)
        return tot

    @staticmethod
    def _sync_all(shards):
        for sh in shards:
            torch.cuda.synchronize(sh.dev)

    def _search_twin(self, x, k, *a, _thr="module", _path=None, **kw):
        t0 = time.perf_counter()
        q = np.ascontiguousarray(x, dtype="float32")
        n = len(q)
        thr = THRESHOLD if _thr == "module" else _thr
        shards = self._ready(k)
        if _path is None and thr is not None and n and shards is not None and k <= MAX_K \
                and THR_TOPK in (True, "auto"):
            dens = self._pairs_per_row(q, thr, shards) if THR_TOPK == "auto" else None
            dec = "topk" if THR_TOPK is True else ("thr" if dens < THR_TOPK_MIN * k else None)
            if dec is None and TIE_ORDER == "fp64" and dens >= THR64_TOPK_DIRECT * k:
                dec = "topk"                             # dense: no probe (the threshold path would hold ~dens pairs/row)
            probe = None
            if dec is None:
                key = (k, float(thr), int(np.log2(n)))
                dec = self._thr_dispatch.get(key)
                if dec is None:                          # time both exact paths once (after a warm-up of each)
                    m = min(n, THR_PROBE_ROWS)
                    qp = q[:m]
                    res, tm = {}, {}
                    for path in ("thr", "topk", "thr", "topk"):
                        self._sync_all(shards); tp = time.perf_counter()
                        res[path] = self._search_twin(qp, k, _thr=thr, _path=path)
                        self._sync_all(shards); tm[path] = time.perf_counter() - tp
                    dec = "topk" if tm["topk"] < tm["thr"] else "thr"
                    for sh in shards:                    # release the losing path's cached blocks
                        with torch.cuda.device(sh.dev):
                            torch.cuda.empty_cache()
                    self._thr_dispatch[key] = dec
                    probe = {"rows": m, "thr_s": tm["thr"], "topk_s": tm["topk"]}
                    _log(f"threshold path k={k} t={thr} (~{dens:.0f} pairs/row): threshold {tm['thr']*1e3:.1f} ms, "
                         f"top-k {tm['topk']*1e3:.1f} ms on {m} rows -> {dec}")
                    if m == n:
                        D, I = res[dec]
                        self.last_stats = dict(self.last_stats, thr_path=dec, density_est=dens, thr_probe=probe,
                                               wall_s=time.perf_counter() - t0)
                        return D, I
            D, I = self._search_twin(q, k, _thr=thr, _path=dec)
            self.last_stats = dict(self.last_stats, thr_path=dec, density_est=dens, thr_probe=probe,
                                   wall_s=time.perf_counter() - t0)
            return D, I
        if _path == "topk" and TIE_ORDER != "fp64":      # byte-identical top-k, then FAISS's own filter
            D, I = self._search_twin(q, k, _thr=None)
            D, I = faiss_contract_threshold(D, I, thr)
            self.last_stats = dict(self.last_stats, threshold=thr, thr_path="topk", wall_s=time.perf_counter() - t0)
            return D, I
        topk_cut = _path == "topk" and thr is not None    # fp64-exact: top-k candidates, fp64 filter s64 >= thr
        st_all = {"queries": n, "k": k, "threshold": thr}
        if n == 0:
            self.last_stats = dict(st_all, path="empty", delegated_rows=0)
            return np.zeros((0, k), np.float32), np.zeros((0, k), np.int64)
        if TIE_ORDER == "fp64" and shards is not None and k > MAX_K:
            D = np.empty((n, k), np.float32); I = np.empty((n, k), np.int64)
            for si, idx in enumerate(replica_parts(n, len(shards))):
                if len(idx):
                    with torch.cuda.device(shards[si].dev):
                        shards[si].fix_fp64(q, idx, k, thr, D, I, st_all)
            st_all.update(path="fp64 brute force (k > MAX_K)", delegated_rows=n, tie_order="fp64",
                          wall_s=time.perf_counter() - t0)
            self._acc_paths(st_all)
            st_all.setdefault("nonexact_rows", 0)
            st_all["contract_met"] = st_all["nonexact_rows"] == 0
            self.last_stats = st_all
            return D, I
        if shards is None or k > MAX_K or n == 0:
            if shards is None:
                D, I = self._faiss_index().search(q, k)
            else:
                D, I = self._faiss_on_shards(q, k)
            if thr is not None:
                D, I = faiss_contract_threshold(D, I, thr)
            st_all.update(path="faiss", delegated_rows=n, wall_s=time.perf_counter() - t0, tie_order=TIE_ORDER,
                          nonexact_rows=0 if TIE_ORDER == "faiss" else n,
                          **self._faiss_call_stats(n, "no_shards" if shards is None else "k_above_max"))
            st_all["contract_met"] = st_all["nonexact_rows"] == 0
            if TIE_ORDER != "faiss":
                _log(f"{n} rows answered by FAISS: the {TIE_ORDER} contract is not met for this call")
            self.last_stats = st_all
            return D, I
        D = np.empty((n, k), np.float32); I = np.empty((n, k), np.int64)
        parts = replica_parts(n, len(shards))
        sts = [dict() for _ in shards]
        for sh in shards:
            sh._smp = {}; sh._call_rows = 0
        if thr is None:
            self._route_shape(k, n)                      # the whole-batch state of this call's size class

        def work(si):
            idx = parts[si]
            if not len(idx):
                return
            sh = shards[si]
            p0 = int(idx[0])
            with torch.cuda.device(sh.dev):
                sh._call_rows = len(idx)
                rows, tails = [], []
                for s0, sl in faiss_segments(len(idx), self.d):
                    tail = sl % sh.tile_rows
                    body = sl - tail if (TIE_ORDER != "fp64" and 0 < tail and not sh.height_ok(tail)) else sl
                    if body < sl:                      # FAISS's own partial tile, reproduced as it is
                        tails.append(np.arange(p0 + s0 + body, p0 + s0 + sl))
                    for b0 in range(p0 + s0, p0 + s0 + body, BATCH):
                        b1 = min(b0 + BATCH, p0 + s0 + body)
                        self._batch(sh, q, b0, b1, k, thr, sts[si], D, I, rows, topk_cut)
                tr = np.concatenate(rows) if rows else np.zeros(0, np.int64)
                t = time.perf_counter()
                for nm in ("_bad", "_ov", "_tail"):            # R6 counters: membership sets for the reasons
                    lst = sts[si].pop(nm, [])
                    sts[si][nm + "set"] = np.concatenate(lst) if lst else None
                sh.fix_ties(q, tr, k, thr, D, I, st=sts[si])
                for tl_ in tails:
                    sh.fix_ties(q, tl_, k, thr, D, I, pad=False, st=sts[si])
                sts[si]["fallback"] = sts[si].get("fallback", 0.0) + time.perf_counter() - t
                sts[si]["delegated_rows"] = len(tr) + sum(len(x) for x in tails)
                sts[si]["tail_rows"] = sum(len(x) for x in tails)
        if len(shards) == 1:
            work(0)
        else:
            errs = []

            def guarded(si):
                try:
                    work(si)
                except BaseException as e:  # noqa: BLE001  (re-raised below: never return partial results)
                    errs.append(e)
            th = [threading.Thread(target=guarded, args=(si,)) for si in range(len(shards))]
            [t.start() for t in th]; [t.join() for t in th]
            if errs:
                raise errs[0]
        self._decide(k, probe_only=thr is not None,     # threshold calls: TDTR probe only (no whole batches there)
                     wall=time.perf_counter() - t0, n=n)
        self._nbatch += 1
        wall = time.perf_counter() - t0
        st_all.update(path="twinflat", fallback_mode=self.fallback, precision=PRECISION, ch=CH, margin_mult=MARGIN_MULT, margin_abs=MARGIN,
                      bound_mode=BOUND, tie_order=TIE_ORDER, topk_kernel=TOPK_KERNEL, thr_kernel=THR_KERNEL,
                      status=_bounds.status(PRECISION, MARGIN_MULT if MARGIN is None else 1.0), wall_s=wall)
        for key in ("candidates", "delegated_rows", "tie_rows", "bad_rows", "tail_rows", "splits",
                    "emulated_rows", "fp64_fallback_rows", "nonexact_rows", "thr64_topk_retries", "emu_faiss_rows",
                    "pass1_rows", "tdtr_all_answered_rows", "tdtr_all_delegated_rows", "fused_hit_blocks",
                    "il2_rows", "il2_flag_pairs", "il2_flag_rows", "il2_left_rows", "il2_tie_rows",
                    "il2_mismatch_rows", "il2_all_rows", "il2_oom_retries", "il2_oom_rows_left", "il2_probe_rows",
                    "il2_probe_bad_rows",
                    "fused_overflow_rows", "fused_overflow_rows_delegated", "fused_subbatches", "graph_rows") + PHASES:
            st_all[key] = sum(s.get(key, 0) for s in sts)
        for key in ("rows_by_path", "faiss_rows_by_reason"):
            agg = {}
            for s_ in sts:
                for kx, v in s_.get(key, {}).items():
                    agg[kx] = agg.get(kx, 0) + v
            st_all[key] = agg
        st_all["per_gpu"] = [{"device": int(shards[i].devno), "queries": int(len(parts[i])),
                              **{kx: dict(sts[i].get(kx, {})) for kx in ("rows_by_path", "faiss_rows_by_reason")},
                              **{kx: sts[i].get(kx, 0) for kx in ("pass1_rows", "tdtr_answered_rows", "tdtr_all_answered_rows",
                                                                   "tdtr_all_delegated_rows", "emulated_rows",
                                                                   "emu_faiss_rows", "delegated_rows", "tie_rows",
                                                                   "tdtr_rowtiles_total")}}
                             for i in range(len(shards))]
        st_all["contract_met"] = st_all["nonexact_rows"] == 0   # every row meets the TIE_ORDER contract
        for key in sorted({kx for s_ in sts for kx in s_ if kx.startswith("tdtr_")}):
            vals = [s_[key] for s_ in sts if key in s_]
            st_all[key] = sum(vals) if all(isinstance(v, (int, float)) for v in vals) else vals
        for key in ("cand_row_max", "bound_max", "err_ratio_max", "err_abs_max", "err_ratio_apriori_max"):
            vals = [s[key] for s in sts if key in s]
            st_all[key] = max(vals) if vals else None
        for key in ("bound_mean", "margin_mean", "ch_eff"):
            vals = [s[key] for s in sts if key in s and s[key] is not None]
            st_all[key] = float(np.mean(vals)) if vals else None
        st_all["cand_per_row"] = st_all["candidates"] / max(n, 1)
        cr = [x for s_ in sts for x in s_.get("_cand_rows", [])]
        if cr:
            cr = np.concatenate(cr)
            st_all["cand_row_pct"] = {p: float(np.percentile(cr, p)) for p in (50, 90, 99)}
            st_all["cand_row_pct"]["max"] = int(cr.max())
        if thr is not None:
            st_all["thr_path"] = ",".join(sorted({getattr(s, "last_thr_path", "?") for s in shards}))
            st_all["density_est"] = max((getattr(s, "last_density", None) or 0) for s in shards)
        for s_ in sts:
            for nm in ("_badset", "_ovset", "_tailset"):
                s_.pop(nm, None)
        self.last_stats = st_all
        for key in ("candidates", "delegated_rows", "tie_rows", "bad_rows", "fp64_fallback_rows",
                    "nonexact_rows") + PHASES:
            self.stats[key] += st_all[key]
        self._acc_paths(st_all)
        self.stats["queries"] += n; self.stats["searches"] += 1; self.stats["wall_s"] += wall
        if VERIFY_EVERY and TIE_ORDER == "faiss" and self._nbatch % VERIFY_EVERY == 0:
            Df, If = self._faiss_on_shards(q, k)
            if thr is not None:
                Df, If = faiss_contract_threshold(Df, If, thr)
            self.stats["verified_batches"] += 1
            if not (np.array_equal(Df, D) and np.array_equal(If, I)):
                badr = np.nonzero(~((Df == D) & (If == I)).all(1))[0]
                _log(f"VERIFY MISMATCH in {len(badr)} rows (first {badr[:5].tolist()}); returning FAISS's answer and "
                     f"switching this index to FAISS")
                self._shards = None; self.mode = "faiss"
                return Df, If
        return D, I

    def self_join(self, thresholds, nq=None, symmetric=True, stats=None):
        """all pairs (i, j), i < nq, with score >= t over the index's own first nq rows, for every t in thresholds,
        in one pass: {t: (lims, D, I)}, each byte-identical to range_search(X[:nq], t). symmetric: score only the
        upper triangle (fma commutativity; needs the FMA-chain re-score, else off). See selfjoin.py."""
        from .selfjoin import self_join
        return self_join(self, thresholds, nq=nq, symmetric=symmetric, stats=stats)

    def range_search(self, x, thresh):
        """every pair with exact score >= thresh, scores with FAISS GPU's bits. Returns (lims, D, I) like FAISS's
        CPU range_search; inside a row, best first, equal scores by ascending id. On a ragged last column tile that
        calibration did not verify, the tile's pairs come from FAISS's own scores of that tile (_tail_pairs_faiss);
        rows with more than PAIRS_TAIL_K_MAX candidates there are counted in last_stats["pairs_unverified_rows"]."""
        q = np.ascontiguousarray(x, dtype="float32")
        n = len(q)
        shards = self._ready(1)
        if shards is None:
            raise RuntimeError("range_search needs the TwinFlat path (index too small or not enough memory)")
        sh = shards[0]
        st = {}
        Rs, Cs, Ss = [], [], []
        with torch.cuda.device(sh.dev):
            for b0 in range(0, n, BATCH):
                r, c, s, bad = sh.search(q[b0:b0 + BATCH], 1, float(thresh), st, want_pairs=True)
                if bool(bad.any()):
                    raise ValueError("non-finite or out-of-range query rows")
                Rs.append((r + b0).cpu().numpy()); Cs.append(c.cpu().numpy()); Ss.append(s.cpu().numpy())
        r = np.concatenate(Rs) if Rs else np.zeros(0, np.int64)
        lims = np.zeros(n + 1, np.int64)
        np.cumsum(np.bincount(r, minlength=n), out=lims[1:])
        self.last_stats = {"queries": n, "threshold": thresh, "results": int(lims[-1]), **st}
        return lims, np.concatenate(Ss) if Ss else np.zeros(0, np.float32), \
            np.concatenate(Cs) if Cs else np.zeros(0, np.int64)


def _devices(ngpu=-1):
    n = torch.cuda.device_count()
    return list(range(n if ngpu in (-1, None) else min(ngpu, n)))


def _l2_to_gpus(index, devices, co, faiss_call):
    """IndexFlatL2 (TwinFlat L2) -> GpuIndexFlatL2; with useFloat16 FAISS's own fp16 index is returned"""
    if co is not None and getattr(co, "useFloat16", False):
        cpu = _faiss.IndexFlatL2(index.d); cpu.add(index._array())
        return faiss_call(cpu)
    return GpuIndexFlatL2(index.d, devices, index._parts)


def index_cpu_to_all_gpus(index, co=None, ngpu=-1):
    if isinstance(index, IndexFlatL2):
        return _l2_to_gpus(index, _devices(ngpu), co, lambda cpu: _faiss.index_cpu_to_all_gpus(cpu, co=co, ngpu=ngpu))
    if not isinstance(index, IndexFlatIP) or (co is not None and getattr(co, "useFloat16", False)):
        if isinstance(index, IndexFlatIP):
            cpu = _faiss.IndexFlatIP(index.d); cpu.add(index._array()); index = cpu
        return _faiss.index_cpu_to_all_gpus(index, co=co, ngpu=ngpu)
    devs = _devices(ngpu)
    if len(devs) > 1 and REPLICA_MODE == "process":          # one worker process per GPU (_mp.py)
        return _mp_class()(index.d, devs, index._parts)
    return GpuIndexFlatIP(index.d, devs, index._parts)


_MP_CLASS = None


def _mp_class():
    global _MP_CLASS
    if _MP_CLASS is None:
        from . import _mp
        _MP_CLASS = _mp.make_class(sys.modules[__name__])
    return _MP_CLASS


def index_cpu_to_gpu(res, device, index, co=None):
    if isinstance(index, IndexFlatL2):
        return _l2_to_gpus(index, [device], co, lambda cpu: _faiss.index_cpu_to_gpu(res, device, cpu, co))
    if not isinstance(index, IndexFlatIP) or (co is not None and getattr(co, "useFloat16", False)):
        if isinstance(index, IndexFlatIP):
            cpu = _faiss.IndexFlatIP(index.d); cpu.add(index._array()); index = cpu
        return _faiss.index_cpu_to_gpu(res, device, index, co) if co is not None else \
            _faiss.index_cpu_to_gpu(res, device, index)
    return GpuIndexFlatIP(index.d, [device], index._parts)


from .l2 import IndexFlatL2, GpuIndexFlatL2  # noqa: E402,F811  (squared L2, see l2.py / NOTES_L2.md)

_tdtr._SETTINGS = sys.modules[__name__]   # TDTR reads this package's settings
