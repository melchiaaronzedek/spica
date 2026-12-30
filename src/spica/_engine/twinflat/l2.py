"""TwinFlat for squared L2: a drop-in for faiss.IndexFlatL2 + index_cpu_to_all_gpus that returns FAISS 1.8
GpuIndexFlatL2's (D, I) bit for bit, the order of equal distances included.

    import twinflat as faiss
    gpu = faiss.index_cpu_to_all_gpus(faiss.IndexFlatL2(d)); gpu.add(x); D, I = gpu.search(q, k)

FAISS's arithmetic (NOTES_L2.md, l2arith.py): Xn, Qn = FAISS's fp32 squared norms (l2NormRowMajor), s = the sequential
fp32 FMA chain (full-tile SGEMM bits), g = fl(Xn + fl(-2 s)) is what the k-select compares (smallest first), and
D = max(0, fl(g + Qn)) is returned; with several 262,144-column tiles the D of each tile's k best are merged.

Method (one batch of query rows)
  1. fp16 tensor-core dots v (fp32 accumulation) and g^ = fl(Xn + (-2) v), per row bounds E_g >= |g^ - g| and
     E_D >= |D - max(0, g^ + Qn)| (bounds.l2_terms).
  2. Block-MIN certificate: tau = the k-th smallest block minimum of g^, T = max(0, tau + Qn). k distinct items have
     max(0, g^ + Qn) <= T, so D_k <= T + E_D, and every item with D <= D_k (all of FAISS's answer and every item
     tied with its k-th) has g^ <= T + 2 E_D - Qn. Those are kept (fused Triton GEMM + filter).
  3. Exact re-scoring with FAISS's bits: s by the FMA chain, then g and D as FAISS forms them.
  4. Tie determinacy. One column tile: FAISS selects by g, so a row is fixed when the k + 1 smallest g are distinct
     (k = 1: l2SelectMin1 returns the lexicographic minimum (g, column): always fixed). Several tiles: FAISS merges
     by D, so a row is fixed when the k + 1 smallest D are distinct (k = 1: the winner among equal per-tile minima is
     computed from BlockSelectPair's rules, see _k1_multitile). Other rows: FAISS (a GpuIndexFlatL2 replica) or
     TieEmu-L2 (tieemu/tieemu_l2.*: FAISS's own BlockSelect, Dir = false, on certified keys).
  Outside the checked envelope (d % 4 != 0 is supported; index < MIN_COLS rows, k > MAX_K, |entries| > 6e4, non-finite
  values, failed calibration, not enough memory, THRESHOLD set) the search is done by FAISS.
"""
import os
import sys
import time

import numpy as np
import torch

_faiss = sys.modules[__package__]._faiss            # FAISS or its stand-in

from . import bounds as _bounds
from . import l2arith as _arith
from .core import effective_block, sortable_desc, fp16_normal
from . import il2 as _il2

_tf = sys.modules[__package__]          # the twinflat package: settings are read from it at call time
# L2-only setting (lives on the package like the others): candidate filter output. "rows" (default): a counter and
# slots per query row; True / False: one shared list with one atomic per output tile (+ in-tile prefix sum) / per hit
if not hasattr(_tf, "L2_TILE_ATOMIC"):
    _tf.L2_TILE_ATOMIC = "rows"
# second pass of the candidate filter: "sparse" (re-score only the (row, block) pairs whose block minimum passes the
# cut; work items of SPARSE_GR rows x BN columns) or "dense" (fused GEMM + filter over the whole index again)
if not hasattr(_tf, "L2_FILTER"):
    _tf.L2_FILTER = "sparse"


try:
    from .l2_triton import block_min, _RowThrL2, sparse_pairs
except Exception as _e:  # noqa: BLE001  (no GPU driver: L2 searches go to FAISS)
    block_min = _RowThrL2 = sparse_pairs = None


def f32_up(x64):
    """the smallest float32 >= x64 (float64 tensor)"""
    t = x64.float()
    return torch.where(t.double() < x64, torch.nextafter(t, torch.full_like(t, float("inf"))), t)


# ── ordering and FAISS's answer from exact candidates ───────────────────────────────────────────────────────────
def _order_asc(r, c, key):
    """permutation sorting pairs by (row asc, key asc, column asc); -0.0 == +0.0"""
    if len(r) == 0:
        return torch.zeros(0, dtype=torch.long, device=r.device)
    o = torch.argsort(c, stable=True)
    kk = (r[o].to(torch.int64) << 32) | sortable_desc(-(key[o] + 0.0))
    return o[torch.argsort(kk, stable=True)]


def _k1_multitile(r, c, g, D, B, TC):
    """FAISS's k = 1 answer with several column tiles: per tile l2SelectMin1 (lexicographic minimum of (g, column)),
    then blockSelectPair<1, 1, 128 threads> over the clamped D of the tiles: thread t % 128 keeps the first of its
    equal minima (tiles t, t + 128, ...), each warp the lexicographic (D, index) minimum of its lanes, and thread 0
    the first warp (0..3) holding the minimum. Exact when every tile whose minimum equals the row minimum has that
    minimum among the candidates (true for TwinFlat's candidate set). Returns (D, I) of shape (B,)."""
    dev = r.device
    t = c // TC
    # per (row, tile): lexicographic minimum of (g, column)
    o = torch.argsort(c, stable=True)
    o = o[torch.argsort(sortable_desc(-(g[o] + 0.0)), stable=True)]
    o = o[torch.argsort((r[o] << 20) | t[o], stable=True)]
    r, c, g, D, t = r[o], c[o], g[o], D[o], t[o]
    first = torch.ones(len(r), dtype=torch.bool, device=dev)
    first[1:] = (r[1:] != r[:-1]) | (t[1:] != t[:-1])
    r, c, D, t = r[first], c[first], D[first], t[first]
    Dmin = torch.full((B,), float("inf"), dtype=torch.float32, device=dev)
    Dmin.scatter_reduce_(0, r, D, reduce="amin")
    tied = D == Dmin[r]
    r, c, D, t = r[tied], c[tied], D[tied], t[tied]
    th = t % 128
    w = th // 32
    # per (row, thread): the first tile (smallest t)
    o = torch.argsort(t, stable=True)
    o = o[torch.argsort((r[o] << 8) | th[o], stable=True)]
    r, c, D, t, th, w = r[o], c[o], D[o], t[o], th[o], w[o]
    first = torch.ones(len(r), dtype=torch.bool, device=dev)
    first[1:] = (r[1:] != r[:-1]) | (th[1:] != th[:-1])
    r, c, D, w = r[first], c[first], D[first], w[first]
    # per row: the smallest warp holding the minimum, then the smallest index inside it
    o = torch.argsort(c, stable=True)
    o = o[torch.argsort((r[o] << 4) | w[o], stable=True)]
    r, c, D = r[o], c[o], D[o]
    first = torch.ones(len(r), dtype=torch.bool, device=dev)
    first[1:] = r[1:] != r[:-1]
    Do = torch.full((B,), float("inf"), dtype=torch.float32, device=dev)
    Io = torch.full((B,), -1, dtype=torch.int64, device=dev)
    Do[r[first]] = D[first]; Io[r[first]] = c[first]
    return Do, Io


def assemble_l2(r, c, g, D, B, k, n_tiles, TC):
    """FAISS's (D, I) from exact candidates (any order), and amb: rows whose answer depends on FAISS's internal tie
    order. One tile: selection by g; several tiles: merge by D."""
    dev = r.device
    Do = torch.full((B, k), float("inf"), dtype=torch.float32, device=dev)
    Io = torch.full((B, k), -1, dtype=torch.long, device=dev)
    amb = torch.zeros(B, dtype=torch.bool, device=dev)
    if len(r) == 0:
        return Do, Io, amb
    key = g if n_tiles == 1 else D
    o = _order_asc(r, c, key)
    r, c, g, D, key = r[o], c[o], g[o], D[o], key[o]
    first = torch.searchsorted(r, torch.arange(B, device=dev, dtype=r.dtype))
    rank = torch.arange(len(r), device=dev) - first[r]
    kk = rank < k
    Do[r[kk], rank[kk]] = D[kk]
    Io[r[kk], rank[kk]] = c[kk]
    if k == 1 and n_tiles > 1:
        tie = torch.zeros(B, dtype=torch.bool, device=dev)
        if len(r) > 1:
            e = (r[1:] == r[:-1]) & (key[1:] == key[:-1]) & (rank[1:] == 1)
            tie[r[1:][e]] = True
        rows = torch.nonzero(tie).flatten()
        if len(rows):
            sel = tie[r]
            Dk, Ik = _k1_multitile(r[sel], c[sel], g[sel], D[sel], B, TC)
            Do[rows, 0] = Dk[rows]; Io[rows, 0] = Ik[rows]
        return Do, Io, amb
    if k > 1 and len(r) > 1:
        eq = (r[1:] == r[:-1]) & (key[1:] == key[:-1]) & (rank[1:] <= k)
        amb[r[1:][eq]] = True
    return Do, Io, amb


# ── shard ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _load_tieemu_l2():
    try:
        import importlib.util
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tieemu", "tieemu_l2.py")
        spec = importlib.util.spec_from_file_location("twinflat_tieemu_l2_mod", path)
        mod = importlib.util.module_from_spec(spec)
        mod.TWINFLAT_PKG = __package__              # its _triton is this package's
        spec.loader.exec_module(mod)
        from ._tlock import serialise as _serialise
        _serialise(vars(mod))                       # its autotuned kernel under the launch lock
        mod.lib()
        return mod
    except Exception as e:  # noqa: BLE001
        _tf._log(f"TieEmu-L2 unavailable ({e}); delegated rows use FAISS")
        return None


_TIEEMU_L2 = None


_TIEEMU_L2_PAIR = []


def _load_tieemu_l2_cached():
    """TieEmu-L2's module for its library (the L2 pair pass), loaded once"""
    if not _TIEEMU_L2_PAIR:
        _TIEEMU_L2_PAIR.append(_load_tieemu_l2())
    return _TIEEMU_L2_PAIR[0]


def _il2_make_room(dev):
    """the workspace that the one-scan builder keeps between calls, and the blocks torch holds unused, go back to
    the driver. Memory only: no route and no byte depends on it"""
    from . import plists as _pl
    _pl.ws_release()
    torch.cuda.empty_cache()
    _tf.free_reset(dev)


class _ShardL2(_tf._Shard):
    """one full copy of the index on one GPU, squared L2"""

    def __init__(self, dev, X):
        super().__init__(dev, X)
        with torch.cuda.device(self.dev):
            self.xnF = _arith.faiss_sqnorms(self.X32) if self.N else torch.zeros(0, device=self.dev)
            self.finite = self.finite and bool(torch.isfinite(self.xnF).all())
            self.thr_l2 = _RowThrL2(self.dev) if _RowThrL2 is not None else None
            self.n_tiles = -(-self.N // self.tile_cols) if self.N else 0
        self._il2 = None                    # il2.IntL2Tiles (built at first use), False: not usable
        self._il2_why = None
        self.il2_choice = {}                # k bucket -> "il2" | "off" | "bad" (bit check failed: never again)
        self._il2_probe_rows = {}
        self._il2_warm = set()
        self._il2_pending = {}              # k bucket -> a call deferred the il2 decision (dispatch settle)
        self.il2_all_state = {}             # k bucket -> "pending_on" | "on" | "rows"
        self._il2_last_tie = {}             # k bucket -> tie fraction of the last batch
        self._il2_selftest = {}             # padded row count -> il2.gemm_selftest verdict (X8 first-use probe)
        self._il2_xseq = 0                  # il2 sub-batches seen (rotates the per-call X8 sample)
        self.il2_xcheck = {"checked": 0, "entries": 0, "bad_calls": 0, "selftests": 0}

    def build_faiss_index(self, X):
        with torch.cuda.device(self.dev):
            cfg = _faiss.GpuIndexFlatConfig(); cfg.device = self.devno
            self.fidx = _faiss.GpuIndexFlatL2(self.res, self.d, cfg)
            self.fidx.add(X)
        _tf.free_reset(self.dev)

    def _bfknn(self, qt, k, ncols=None, col0=0):
        """FAISS L2 bfKnn of qt against index rows [col0, col0 + ncols) (default: the whole index, as before v7);
        returned ids are relative to col0"""
        m = len(qt)
        nv = self.N - col0 if ncols is None else int(ncols)
        Dt = torch.empty((m, k), dtype=torch.float32, device=self.dev)
        It = torch.empty((m, k), dtype=torch.int64, device=self.dev)
        a = _faiss.GpuDistanceParams()
        a.metric = _faiss.METRIC_L2; a.k = k; a.dims = self.d
        a.vectors = _faiss.cast_integer_to_void_ptr(self.X32[col0:].data_ptr()); a.vectorsRowMajor = True
        a.vectorType = _faiss.DistanceDataType_F32; a.numVectors = nv
        a.queries = _faiss.cast_integer_to_void_ptr(qt.data_ptr()); a.queriesRowMajor = True
        a.queryType = _faiss.DistanceDataType_F32; a.numQueries = m
        a.outDistances = _faiss.cast_integer_to_float_ptr(Dt.data_ptr())
        a.outIndicesType = _faiss.IndicesDataType_I64
        a.outIndices = _faiss.cast_integer_to_void_ptr(It.data_ptr())
        a.device = self.devno
        torch.cuda.synchronize(self.dev)
        try:
            _faiss.bfKnn(self.res, a)
        except RuntimeError:
            torch.cuda.empty_cache()
            _tf.free_reset(self.dev)
            _faiss.bfKnn(self.res, a)
        torch.cuda.synchronize(self.dev)
        return Dt, It

    # column-tile route of faiss_rows (FAISS out of memory), L2 pair pass
    def _tiles_lib_ok(self):
        return _TIEEMU_L2 is not None or _load_tieemu_l2_cached() is not None

    def _pair_tiles(self, OK, OV, k, nT, qb):
        """FAISS's incrementIndex + BlockSelectPair (Dir = false) over per-tile D lists (libtieemu_l2, verbatim FAISS
        1.8.0 headers; the same calls TieEmu-L2 makes after its tiles)"""
        import ctypes
        L = (_TIEEMU_L2 or _load_tieemu_l2_cached()).lib()
        m = len(OK)
        Db = torch.empty((m, k), dtype=torch.float32, device=self.dev)
        Ib = torch.empty((m, k), dtype=torch.int64, device=self.dev)
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.dev).cuda_stream)
        p = lambda t: ctypes.c_void_p(t.data_ptr())  # noqa: E731
        rc = L.tie2_increment(p(OV), m, nT * k, k, self.tile_cols, stream)
        if rc != 0:
            raise RuntimeError(f"tie2_increment: CUDA error {rc}")
        rc = L.tie2_pair(p(OK), p(OV), nT * k, nT * k, p(Db), p(Ib), k, k, m, stream)
        if rc != 0:
            raise RuntimeError(f"tie2_pair: CUDA error {rc}")
        return Db, Ib

    def ip_scores(self, q32, r, c, mode=None):
        return super().exact_scores(q32, r, c, mode)

    def exact_scores(self, q32, r, c, mode=None):
        """FAISS's D bits of pairs (r, c), r sorted ascending (used by calibrate / height_ok)"""
        s = self.ip_scores(q32, r, c, mode)
        qn = _arith.faiss_sqnorms(q32.contiguous())
        return _arith.combine(s, self.xnF[c], qn[r])[1]

    def warm_kernels(self):
        if not _tf._HAVE_TRITON:
            return
        with torch.cuda.device(self.dev):
            q = torch.zeros((_tf.BATCH, self.DP), dtype=torch.float16, device=self.dev)
            ninf = torch.full((_tf.BATCH,), float("-inf"), device=self.dev)
            self.thr_l2(q, self.xsrc, self.xnF, self.N, ninf)
            for bn in (256, 128):
                block_min(q, self.xsrc, self.xnF, self.N, bn)
            torch.cuda.synchronize(self.dev)

    def search(self, q, k, thr, st, want_pairs=False):
        if thr is not None or want_pairs:
            raise NotImplementedError("TwinFlat L2: threshold / range search is not implemented")
        T = _tf
        if self._il2_all_on(k):                                      # whole batch through il2
            return self._search_il2_all(q, k, st)
        self.build_lowp("fp16")
        clock = T._Clock(self.dev, st)
        B = len(q)
        q32 = torch.from_numpy(q).to(self.dev, non_blocking=True)
        qn = q32.double().norm(dim=1) * T.UP64                       # fp64, rounded up (F4)
        qnF = _arith.faiss_sqnorms(q32)
        bad = ~torch.isfinite(qn) | ~torch.isfinite(qnF) | (q32.abs().amax(dim=1) > 6.0e4) | \
            ((qn + self.xmax) ** 2 > 1e37)
        if bool(bad.any()):
            q32 = q32.clone(); q32[bad] = 0
            qn = torch.where(bad, torch.zeros_like(qn), qn); qnF = torch.where(bad, torch.zeros_like(qnF), qnF)
        self._bad_np = torch.nonzero(bad).flatten().cpu().numpy() if bool(bad.any()) else None   # R6 counters
        self._last_mode = "pass1"
        clock("h2d")
        q16 = torch.zeros((B, self.DP), dtype=torch.float16, device=self.dev)
        q16[:, :self.d] = fp16_normal(q32.half())                    # G3: operands normal or zero; dq measured after it
        dq = (q16[:, :self.d].double() - q32.double()).norm(dim=1) * T.UP64
        E_g, E_D = _bounds.l2_terms(dq, qn, self.dxmax, self.xmax, self.d)
        margin = (T.MARGIN * (qn + self.xmax) ** 2) if T.MARGIN is not None else T.MARGIN_MULT * E_D
        clock("quantize")
        ch = effective_block(self.N, k, T.CH)
        BN = min(ch, 256)
        blk = block_min(q16, self.xsrc, self.xnF, self.N, BN)
        blk_raw = blk
        gq = ch // BN
        if gq > 1:
            nb = blk.shape[1]
            pad = (-nb) % gq
            if pad:
                blk = torch.cat([blk, torch.full((B, pad), float("inf"), device=self.dev)], 1)
            blk = blk.view(B, -1, gq).amin(2)
        tau = torch.topk(blk, k, dim=1, largest=False).values[:, -1].double()
        # max(0, tau + Qn) + 2 m - Qn, every fp64 add/subtract directed toward +inf, then rounded up to fp32
        thr32 = T.l2_cut_up(tau, qnF, 2.0 * margin)
        thr32 = torch.where(bad | torch.isnan(thr32), torch.full_like(thr32, float("-inf")), thr32).contiguous()
        clock("score")
        if T.L2_FILTER == "sparse":
            r, c = sparse_pairs(self.thr_l2, q16, self.xsrc, self.xnF, self.N, thr32, blk_raw, BN)
        else:
            r, c = self.thr_l2(q16, self.xsrc, self.xnF, self.N, thr32)
        if len(r) > T.MAX_CAND_PER_BATCH:
            raise T.CandidateOverflow(f"{len(r)} candidate pairs for {B} rows")
        o = torch.argsort(r * self.NP + c)
        r, c = r[o], c[o]
        clock("select")
        s = self.ip_scores(q32, r, c)
        g, D = _arith.combine(s, self.xnF[c], qnF[r])
        clock("rescore")
        ncand = len(r)
        per_row = torch.bincount(r, minlength=B) if ncand else torch.zeros(B, dtype=torch.long, device=self.dev)
        Do, Io, amb = assemble_l2(r, c, g, D, B, k, self.n_tiles, self.tile_cols)
        amb |= bad
        route = bad
        self._tail_np = None
        if not self.col_tail_ok and self.col_tail < self.N and ncand:
            tail = torch.zeros_like(amb)
            tail[r[c >= self.col_tail]] = True
            amb |= tail
            route = bad | tail                       # v8 fix: score-exact mode delegates unverified ragged-tile rows too
            if bool(tail.any()):
                self._tail_np = torch.nonzero(tail & ~bad).flatten().cpu().numpy()
        clock("assemble")
        Dn, In = _tf._d2h(Do), _tf._d2h(Io)
        rows = torch.nonzero(amb if T.TIE_ORDER == "faiss" else route).flatten().cpu().numpy()
        clock("d2h")
        st["candidates"] = st.get("candidates", 0) + ncand
        st["cand_row_max"] = max(st.get("cand_row_max", 0), int(per_row.max()) if B else 0)
        st["tie_rows"] = st.get("tie_rows", 0) + int(amb.sum())
        st["bad_rows"] = st.get("bad_rows", 0) + int(bad.sum())
        st["bound_mean"] = float(E_D[:B].mean()) if B else 0.0
        st["bound_max"] = float(E_D[:B].max()) if B else 0.0
        st["margin_mean"] = float(margin[:B].mean()) if B else 0.0
        st["ch_eff"] = ch
        if B:
            self._il2_last_tie[T._emu_bucket(k)] = float(len(rows)) / B
        return Dn, In, rows

    # TieEmu-L2
    def emu_usable(self):
        tail_ok = self.col_tail_ok or (_TIEEMU_L2 is not None and
                                       0 < self.N - self.col_tail <= _TIEEMU_L2.RAGGED_FAISS_MAX)
        return (_TIEEMU_L2 is not None and self.fma_ok and tail_ok and getattr(self, "Xlp", None) is not None
                and _tf.emu_gemm_ok(self))                           # G1: its score GEMM passed the probe

    def _emu(self):
        if self.emu is None:
            self.emu = _TIEEMU_L2.TieEmuL2(self.X32, self.xnF, X16=self.Xlp, dxmax=self.dxmax, xmax=self.xmax,
                                           dev=self.dev, col_tail_chain=self.col_tail_ok,
                                           exact16=getattr(self, "lowp_exact", False))
        return self.emu

    def emu_rows(self, q32, k):
        n = len(q32)
        qn = q32.double().norm(dim=1)
        bad = ~torch.isfinite(qn) | (q32.abs().amax(dim=1) > 6.0e4) | ((qn + self.xmax) ** 2 > 1e37)
        good = torch.nonzero(~bad).flatten()
        D = torch.empty((n, k), dtype=torch.float32, device=self.dev)
        I = torch.empty((n, k), dtype=torch.int64, device=self.dev)
        if len(good):
            De, Ie, st = self._emu().search(q32[good].contiguous(), k, rows_per_pass=_tf.EMU_ROWS_PER_PASS)
            D[good], I[good] = De, Ie
        if len(good) < n:
            badr = torch.nonzero(bad).flatten()
            Df, If = self.faiss_rows(q32[badr], k)
            D[badr], I[badr] = Df, If
            self._emu_last_bad = badr.cpu().numpy()          # R6 counters (emu_faiss_rows)
        return D, I

    # ── integer-L2 tile lists (il2.py) for tied rows ──
    def il2_ready(self):
        """the shard's il2.IntL2Tiles (built at first use), or None when this shard cannot use them"""
        T = _tf
        if self._il2 is False:
            return None
        if self._il2 is None:
            why = None
            w_last = self.N - (self.n_tiles - 1) * self.tile_cols
            if T.IL2 == "off" or T.TIE_ORDER != "faiss":
                why = "off"
            elif self.n_tiles < 2:
                why = "one column tile"
            elif not _il2.eligible_data(self.d):
                why = f"d = {self.d} (needs d % 8 == 0 and 2 d 255^2 < 2^24)"
            elif w_last < _tf.MAX_K:
                why = f"ragged last column tile of {w_last} columns"
            elif not _il2.int_range_ok_chunked(self.X32):
                why = "index values are not all integers in [0, 255]"
            elif not self._tiles_lib_ok():
                why = "libtieemu_l2 unavailable"
            else:
                need = (-(-self.N // 8) * 8) * (self.d + 4)
                if T.free_avail(self.dev) < need + T.RESERVE:
                    _il2_make_room(self.dev)              # r20
                if T.free_avail(self.dev) < need + T.RESERVE:
                    why = f"no room for the int8 copy ({need / 2**30:.1f} GiB)"
            if why is not None:
                self._il2 = False
                self._il2_why = why
                if why != "off":
                    T._log(f"il2 not used on GPU {self.devno}: {why}")
                return None
            t0 = time.perf_counter()
            try:
                try:
                    self._il2 = _il2.IntL2Tiles(self.X32, self.tile_cols, T.IL2_BW)
                except torch.OutOfMemoryError:
                    self._il2 = None
                if self._il2 is None:                     # once more without the idle memory of the one-scan builder
                    _il2_make_room(self.dev)
                    self._il2 = _il2.IntL2Tiles(self.X32, self.tile_cols, T.IL2_BW)
            except Exception as e:  # noqa: BLE001
                # the room test above reads a cached value and does not count the int32
                # temporaries of the build (3 x 2^22 x d x 4 B per chunk); out of memory here means "no il2" (the v9
                # tie path answers), not an exception out of the search call
                if not T.IL2_BUILD_GUARD or not (isinstance(e, torch.OutOfMemoryError) or T._alloc_failure(e)):
                    raise
                self._il2 = False
                self._il2_why = "out of memory building the int8 copy"
                torch.cuda.empty_cache()
                T.free_reset(self.dev)
                T._log(f"il2 not used on GPU {self.devno}: {self._il2_why}")
                return None
            T.free_reset(self.dev)
            T._log(f"il2: int8 copy of {self.N:,} x {self.d} ({self._il2.nbytes() / 2**30:.2f} GiB) on GPU "
                   f"{self.devno} in {time.perf_counter() - t0:.2f} s")
        return self._il2

    def _il2_fail(self, why):
        """the exact-integer-GEMM axiom (X8) failed an independent check on this shard: il2 is never used on it
        again in this process (every caller then takes the v9 tie path, which does not use torch._int_mm)"""
        self._il2 = False
        self._il2_why = why
        for key in list(self.il2_choice):
            self.il2_choice[key] = "bad"
        self.il2_all_state.clear()
        self._il2_pending.clear()
        _tf._log(f"il2 OFF on GPU {self.devno}: {why}")

    def il2_rows(self, q32, k, st=None):
        """FAISS's (D, I) for the rows of q32 (device fp32) by integer-L2 tile lists; ok = False for rows il2 does
        not answer (values not integers in [0, 255], a list key that differs from the exact keys, out of memory at
        the smallest sub-batch): the caller answers those"""
        T = _tf
        IL = self.il2_ready()
        L = (_TIEEMU_L2 or _load_tieemu_l2_cached()).lib()
        dev = self.dev
        n = len(q32)
        D = torch.empty((n, k), dtype=torch.float32, device=dev)
        I = torch.empty((n, k), dtype=torch.int64, device=dev)
        ok = torch.isfinite(q32).all(1) & _il2.int_rows(q32) if n else torch.zeros(0, dtype=torch.bool, device=dev)
        good = torch.nonzero(ok).flatten()
        nT, TC = self.n_tiles, self.tile_cols
        per_row = (TC * 4 * 2 + (TC // IL.BW) * 4 + (k + 1) * IL.BW * 4 * 2 + nT * k * 15 + nT * 24 + k * 24)
        R = max(32, min(T.IL2_ROWS, int(T.free_avail(dev) * T.IL2_MEM_FRACTION) // max(per_row, 1)))
        cnt = {"flag_pairs": 0, "flag_rows": 0, "mismatch_rows": 0, "oom_left": 0, "tie_rows": 0, "oom": 0,
               "xcheck_bad_rows": 0}
        r0 = 0
        while r0 < len(good):
            r1 = min(len(good), r0 + R)
            if self._il2 is False:                      # an X8 check failed in an earlier sub-batch of this call
                ok[good[r0:]] = False
                cnt["xcheck_bad_rows"] += len(good) - r0
                break
            try:
                self._il2_sub(IL, L, q32, good[r0:r1], k, D, I, ok, cnt)
            except Exception as e:  # noqa: BLE001
                if not (isinstance(e, torch.OutOfMemoryError) or T._alloc_failure(e)):
                    raise
                cnt["oom"] += 1
                torch.cuda.empty_cache()
                T.free_reset(dev)
                if r1 - r0 > 32:
                    R = max(32, (r1 - r0) // 2)
                    continue
                ok[good[r0:r1]] = False
                cnt["oom_left"] += r1 - r0
            r0 = r1
        self._il2_cnt = cnt
        if st is not None:
            for kx, v in (("il2_rows", len(good)), ("il2_flag_pairs", cnt["flag_pairs"]),
                          ("il2_flag_rows", cnt["flag_rows"]), ("il2_mismatch_rows", cnt["mismatch_rows"]),
                          ("il2_oom_rows_left", cnt["oom_left"]), ("il2_oom_retries", cnt["oom"]),
                          ("il2_tie_rows", cnt["tie_rows"]), ("il2_xcheck_bad_rows", cnt["xcheck_bad_rows"])):
                st[kx] = st.get(kx, 0) + v
        return D, I, ok

    def _il2_sub(self, IL, L, q32, idx, k, D, I, ok, cnt):
        nT, TC, dev = self.n_tiles, self.tile_cols, self.dev
        qb = q32[idx].contiguous()
        m = len(qb)
        q8, rowc, qn = IL.prep(qb)
        # a sample of this call's own int8 products and outputs against int64 arithmetic
        self._il2_xseq += 1
        xc = None
        if _tf.IL2_XCHECK and (self._il2_xseq - 1) % max(1, _tf.IL2_XCHECK_EVERY) == 0:
            xc = _il2.XCheck(dev, nT, seq=(self._il2_xseq - 1) // max(1, _tf.IL2_XCHECK_EVERY))
        OK = torch.empty((m, nT * k), dtype=torch.float32, device=dev)
        OV = torch.empty((m, nT * k), dtype=torch.int64, device=dev)
        KP1 = torch.full((m, nT), float("inf"), dtype=torch.float32, device=dev)
        ref_t = []
        for t in range(nT):
            if IL.tile_ok(t, k):
                Dl, Il = IL.tile_lists(t, q8, m, rowc, qn, k, xc=xc if (xc is not None and xc.want_tile(t)) else None)
                OK[:, t * k:(t + 1) * k] = Dl[:, :k]
                OV[:, t * k:(t + 1) * k] = Il[:, :k]
                KP1[:, t] = Dl[:, k]
                del Dl, Il
            else:                                    # FAISS's own list of the tile for every row (exact keys)
                allr = torch.arange(m, device=dev)
                Dl, Il = IL.select_pairs(allr, torch.full_like(allr, t), qb, q8, rowc, qn, k, L)
                OK[:, t * k:(t + 1) * k] = Dl
                OV[:, t * k:(t + 1) * k] = Il
                ref_t.append(t)
                del Dl, Il
        eq, s = _il2.flags_l2(OK, KP1, k, nT)
        if ref_t:
            eq[:, ref_t] = False
        pr, pt = torch.nonzero(eq, as_tuple=True)
        bad = torch.zeros(m, dtype=torch.bool, device=dev)
        if len(pr):
            cnt["flag_pairs"] += len(pr)
            cnt["flag_rows"] += int(eq.any(1).sum())
            o = torch.argsort(pt * m + pr)
            pr, pt = pr[o], pt[o]
            Dt, It = IL.select_pairs(pr, pt, qb, q8, rowc, qn, k, L, xc=xc)
            OKv, OVv = OK.view(m, nT, k), OV.view(m, nT, k)
            same = (Dt == OKv[pr, pt]).all(1)           # FAISS's list must hold the keys of L'_t
            bad[pr[~same]] = True
            OKv[pr, pt] = Dt
            OVv[pr, pt] = It
            del Dt, It
        del eq
        nle = (OK <= s[:, None]).sum(1) + (KP1 <= s[:, None]).sum(1)
        Db, Ib = self._pair_tiles(OK, OV, k, nT, qb)
        tied = (Db[:, 1:] == Db[:, :-1]).any(1) | (nle > k) if k > 1 else (nle > k)
        cnt["tie_rows"] += int(tied.sum())
        if xc is None:
            cnt["mismatch_rows"] += int(bad.sum())
        else:
            # the returned keys of a few rows (first / last flagged row, first / last row) from the fp32 index rows
            ri = torch.arange(0, m, max(1, m - 1), device=dev)[:2]         # rows 0 and m - 1 (made on the device)
            if len(pr):
                ri = torch.cat([ri, pr[:1], pr[-1:]])
            xc.output(qb, self.X32, Db, Ib, ri)
            nb, xb = torch.stack([bad.sum(), xc.bad.to(torch.int64)]).tolist()    # one host sync (was bad.sum())
            cnt["mismatch_rows"] += int(nb)
            self.il2_xcheck["checked"] += xc.checked
            self.il2_xcheck["entries"] += xc.entries
            if xb:                                      # X8 violated: nothing of this sub-batch is used
                self.il2_xcheck["bad_calls"] += 1
                cnt["xcheck_bad_rows"] += m
                ok[idx] = False
                self._il2_fail(f"int8 GEMM sample differs from int64 arithmetic (k={k}, {m} rows)")
                del OK, OV, KP1
                return
        D[idx], I[idx] = Db, Ib
        if bool(bad.any()):
            ok[idx[bad]] = False
        del OK, OV, KP1

    def _il2_incumbent_settled(self, key):
        T = _tf
        emu_live = T.EMULATE != "off" and self.emu_ok and self.emu_usable()
        return not emu_live or self.emu_choice.get(key) is not None

    def fix_ties(self, q, rows, k, thr, D, I, pad=True, st=None):
        """tied rows: integer-L2 tile lists when this shard and k bucket chose them (first use: bit check against
        FAISS and timing against the incumbent path), else the v9 path (TieEmu-L2 / FAISS)"""
        T = _tf
        rows = np.asarray(rows, dtype=np.int64)
        if (not len(rows) or thr is not None or k < 2 or k > T.MAX_K or T.TIE_ORDER != "faiss" or T.IL2 == "off"
                or self.il2_ready() is None):
            return super().fix_ties(q, rows, k, thr, D, I, pad=pad, st=st)
        key = T._emu_bucket(k)
        choice = self.il2_choice.get(key)
        pr_n = self._il2_probe_rows.get(key)
        if (choice in ("il2", "off") and T.IL2 == "auto" and pr_n is not None
                and len(rows) >= max(64, T.EMU_REPROBE_FACTOR * pr_n)):
            choice = None                                   # re-time at the larger row count
        if choice is None:
            self._il2_pending[key] = True
            if not self._il2_incumbent_settled(key):        # the incumbent's own first-use probe runs first
                return super().fix_ties(q, rows, k, thr, D, I, pad=pad, st=st)
            return self._il2_probe(q, rows, k, D, I, pad, st)
        if choice != "il2":
            return super().fix_ties(q, rows, k, thr, D, I, pad=pad, st=st)
        te = time.perf_counter()
        q32 = torch.from_numpy(np.ascontiguousarray(q[rows])).to(self.dev)
        Dt, It, okt = self.il2_rows(q32, k, st)
        Dn, In, okn = T._d2h(Dt), T._d2h(It), okt.cpu().numpy()
        D[rows[okn]], I[rows[okn]] = Dn[okn], In[okn]
        T._path(st, "il2", int(okn.sum()))
        if st is not None:
            st["il2"] = st.get("il2", 0.0) + time.perf_counter() - te
        smp = getattr(self, "_smp", None)
        if smp is not None and not T.PROFILE:               # il2 seconds and rows of this call (trial gate)
            acc = smp.setdefault(("il2rows", key), [0.0, 0])
            acc[0] += time.perf_counter() - te; acc[1] += len(rows)
        if (T.ROUTE_TRIALS != "on" and T.IL2_ALL == "auto" and self._il2_last_tie.get(key, 0.0) >= T.IL2_ALL_FRAC
                and self.il2_all_state.get(key) not in ("pending_on", "on")):
            self.il2_all_state[key] = "pending_on"          # next batch of this bucket: whole batch through il2
        left = rows[~okn]
        if len(left):
            if st is not None:
                st["il2_left_rows"] = st.get("il2_left_rows", 0) + len(left)
            super().fix_ties(q, left, k, thr, D, I, pad=pad, st=st)

    def _il2_probe(self, q, rows, k, D, I, pad, st):
        """first use of a k bucket (or a much larger row count): the incumbent path answers (timed), il2 runs on the
        same rows (timed after one untimed warm-up per bucket: Triton compilation), FAISS's own call on the rows is
        the bit reference. il2 is chosen only if every row it answered has FAISS's bytes and it was faster."""
        T = _tf
        key = T._emu_bucket(k)
        q32 = torch.from_numpy(np.ascontiguousarray(q[rows])).to(self.dev)
        # no decision without rows to compare. need = the rows il2 must answer AND FAISS must
        # confirm before the bucket may be set to "il2"
        need = min(len(rows), T.IL2_PROBE_MIN_ROWS) if T.IL2_PROBE_MIN_ROWS > 0 else 0
        elig = n_el = None
        if need or T.IL2_SELFTEST:
            elig = torch.isfinite(q32).all(1) & _il2.int_rows(q32)
            n_el = int(elig.sum())
        if need and n_el < need:                        # nothing il2 could answer: the incumbent answers, bucket open
            self._il2_pending.pop(key, None)
            if st is not None:
                st["il2_probe_skipped"] = st.get("il2_probe_skipped", 0) + 1
            return super().fix_ties(q, rows, k, None, D, I, pad=pad, st=st)
        # X8 against int64 arithmetic at this call's product shapes, before il2 is timed
        if T.IL2_SELFTEST and n_el:
            IL = self.il2_ready()
            for mp in sorted({32, max(32, -(-min(n_el, T.IL2_ROWS) // 8) * 8)}):
                if mp in self._il2_selftest:
                    continue
                try:
                    q8s = (q32[elig][:mp].to(torch.int32) - 128).to(torch.int8)
                    v = _il2.gemm_selftest(IL, q8s, rows=mp)
                except Exception as e:  # noqa: BLE001  (out of memory: not verified = not used)
                    if not (isinstance(e, torch.OutOfMemoryError) or T._alloc_failure(e)):
                        raise
                    torch.cuda.empty_cache(); T.free_reset(self.dev)
                    # no room for the probe at the call's own row count: that shape stays unprobed (the 32-row
                    # shape and the per-call sample still cover it); no room even at 32 rows: il2 is not used
                    v = {"ok": None if mp > 32 else False, "why": "out of memory", "entries": 0, "bad": 0}
                self._il2_selftest[mp] = v
                self.il2_xcheck["selftests"] += 1
                if v["ok"] is False:
                    self._il2_fail(f"int8 GEMM self-test failed at {mp} rows: {v.get('why') or v.get('shapes')}")
                    return super().fix_ties(q, rows, k, None, D, I, pad=pad, st=st)
        if key not in self._il2_warm:
            self.il2_rows(q32, k)
            self._il2_warm.add(key)
        if self._il2 is False:                          # the per-call sample failed during the warm-up
            return super().fix_ties(q, rows, k, None, D, I, pad=pad, st=st)
        torch.cuda.synchronize(self.dev); t0 = time.perf_counter()
        Dt, It, okt = self.il2_rows(q32, k)
        torch.cuda.synchronize(self.dev); t_il2 = time.perf_counter() - t0
        torch.cuda.synchronize(self.dev); t0 = time.perf_counter()
        super().fix_ties(q, rows, k, None, D, I, pad=pad, st=st)
        torch.cuda.synchronize(self.dev); t_inc = time.perf_counter() - t0
        Df, If = self.faiss_rows(q[rows], k, pad=pad)
        okm = okt
        same = (Dt.view(torch.int32) == Df.view(torch.int32)).all(1) & (It == If).all(1)
        nbad = int((okm & ~same).sum())
        nok = int(okm.sum())
        self._il2_probe_rows[key] = len(rows)
        self._il2_pending.pop(key, None)
        if nbad:
            self.il2_choice[key] = "bad"
            T._log(f"il2 DIFFERS from FAISS on {nbad} of {nok} rows (k={k}): il2 off for k bucket {key}")
        elif self._il2 is False:                        # the per-call sample failed in the timed run
            self.il2_choice[key] = "bad"
        elif nok < need:                                # too few rows compared with FAISS: not chosen
            self.il2_choice[key] = "off"
            T._log(f"tied rows, k bucket {key}: il2 answered {nok} of {len(rows)} rows (< {need}): il2 not chosen")
        else:
            self.il2_choice[key] = "il2" if (T.IL2 == "on" or t_il2 < t_inc) else "off"
            T._log(f"tied rows, k bucket {key}: il2 {t_il2*1e3:.1f} ms ({nok} of {len(rows)} rows answered, all "
                   f"equal to FAISS), incumbent {t_inc*1e3:.1f} ms -> {self.il2_choice[key]}")
            if self.il2_choice[key] == "il2" and T.IL2_ALL == "auto" and T.ROUTE_TRIALS == "on":
                # the whole-batch decision is a timed A/B trial (GpuIndexFlatL2._decide); it starts with the
                # next call (the probe had tied rows and il2 answered them)
                if self.il2_all_state.get(key) is None:
                    self.il2_all_state[key] = "warm"
            elif (self.il2_choice[key] == "il2" and T.IL2_ALL != "off"
                    and (T.IL2_ALL == "on" or self._il2_last_tie.get(key, 0.0) >= T.IL2_ALL_FRAC)):
                self.il2_all_state[key] = "pending_on"
        if st is not None:
            st["il2_probe_rows"] = st.get("il2_probe_rows", 0) + len(rows)
            st["il2_probe_bad_rows"] = st.get("il2_probe_bad_rows", 0) + nbad

    def _il2_all_on(self, k):
        T = _tf
        if T.IL2_ALL == "off" or T.IL2 == "off" or T.TIE_ORDER != "faiss" or k < 2 or k > T.MAX_K:
            return False
        key = T._emu_bucket(k)
        if self.il2_choice.get(key) != "il2" or self._il2 in (None, False):
            return False
        stt = self.il2_all_state.get(key)
        if stt in ("pending_on", "on", "warm", "trial"):     # "warm" / "trial" = whole-batch calls of a route trial
            return True                                      # ("trial_rows": the timed rows-mode call, not here)
        if stt is None and T.IL2_ALL == "on":
            return True
        return False

    def _search_il2_all(self, q, k, st):
        """one batch entirely through il2 (no pass 1); rows il2 does not answer are delegated (fix_ties)"""
        T = _tf
        key = T._emu_bucket(k)
        clock = T._Clock(self.dev, st)
        B = len(q)
        q32 = torch.from_numpy(np.ascontiguousarray(q)).to(self.dev, non_blocking=True)
        clock("h2d")
        Dt, It, okt = self.il2_rows(q32, k, st)
        clock("il2")
        Dn, In = T._d2h(Dt), T._d2h(It)
        rows = torch.nonzero(~okt).flatten().cpu().numpy()
        clock("d2h")
        self._last_mode = "il2_all"
        self._bad_np = None
        self._tail_np = None
        tie = self._il2_cnt.get("tie_rows", 0) / max(1, B - len(rows))
        st["tie_rows"] = st.get("tie_rows", 0) + self._il2_cnt.get("tie_rows", 0)
        st["il2_all_rows"] = st.get("il2_all_rows", 0) + B - len(rows)
        self._il2_last_tie[key] = tie
        smp = getattr(self, "_smp", None)
        if smp is not None:
            smp[("il2all", key)] = smp.get(("il2all", key), 0) + B          # a whole il2 batch ran in this call
        if T.ROUTE_TRIALS == "on" and T.IL2_ALL == "auto":
            pass                                         # GpuIndexFlatL2._decide moves the state (timed trial)
        elif T.IL2_ALL == "auto" and tie < T.IL2_ALL_OFF_FRAC:
            self.il2_all_state[key] = "rows"
            T._log(f"k bucket {key}: whole il2 batch tie fraction {tie:.2f} < {T.IL2_ALL_OFF_FRAC}: rows mode")
        elif self.il2_all_state.get(key) == "pending_on":
            self.il2_all_state[key] = "on"
        return Dn, In, rows


# ── index classes ────────────────────────────────────────────────────────────────────────────────────────────────
class IndexFlatL2(_tf.IndexFlatIP):
    """Host-side flat L2 index (same role as faiss.IndexFlatL2 before index_cpu_to_*_gpu*)."""

    def __init__(self, d, *args):
        super().__init__(d)
        self.metric_type = _faiss.METRIC_L2

    def search(self, x, k, *a, **kw):
        cpu = _faiss.IndexFlatL2(self.d); cpu.add(self._array())
        return cpu.search(np.ascontiguousarray(x, dtype="float32"), k)


class GpuIndexFlatL2(_tf.GpuIndexFlatIP):
    """What index_cpu_to_all_gpus / index_cpu_to_gpu return for an IndexFlatL2."""

    def __init__(self, d, devices, parts=()):
        super().__init__(d, devices, parts)
        self.metric_type = _faiss.METRIC_L2

    def _faiss_index(self):
        if self._faiss_only is None:
            X = self._array()
            cpu = _faiss.IndexFlatL2(self.d); cpu.add(X)
            if len(self.devices) == 1:
                self._res = _faiss.StandardGpuResources()
                self._faiss_only = _faiss.index_cpu_to_gpu(self._res, self.devices[0], cpu)
            else:
                self._faiss_only = _faiss.index_cpu_to_all_gpus(cpu, ngpu=len(self.devices))
        return self._faiss_only

    def _ready(self, k):
        T = _tf
        X = self._array()
        if (len(X) < T.MIN_COLS or not torch.cuda.is_available() or self.mode == "faiss" or not T._HAVE_TRITON
                or T.THRESHOLD is not None or T.TIE_ORDER == "fp64"
                or not T._bounds.acc_height_ok(self.d, T._pad_dim(self.d))):     # Assumption 1: H <= 4d
            if self.mode != "faiss":
                T._log(f"L2, {len(X):,} vectors: outside the checked range, searching with FAISS itself")
            self.mode = "faiss"
            return None
        if self._shards is None:
            NP = -(-len(X) // T.CH_MAX) * T.CH_MAX
            need = len(X) * self.d * 4 + NP * T._pad_dim(self.d) * 2 + len(X) * 4 + T.RESERVE
            free = min(torch.cuda.mem_get_info(dv)[0] for dv in self.devices)
            nocopy = False
            if need > free and T.LOWP_COPY == "auto":
                need = len(X) * self.d * 4 + len(X) * 4 + T.RESERVE
                nocopy = True
            if need > free:
                T._log(f"L2, {len(X):,} vectors need ~{need/2**30:.0f} GiB per GPU, {free/2**30:.0f} GiB free: FAISS")
                self.mode = "faiss"
                return None
            t = time.time()
            self._shards = [_ShardL2(dv, X) for dv in self.devices]
            for s in self._shards:
                s.force_nocopy = nocopy
            if not all(s.finite and s.absmax <= 6.0e4 and (2 * s.xmax) ** 2 < 1e37 for s in self._shards):
                T._log("L2: index holds non-finite or out-of-range values: FAISS")
                self._shards = None; self.mode = "faiss"; torch.cuda.empty_cache(); return None
            for s in self._shards:
                s.build_lowp("fp16")
            if T.WARM_KERNELS or (T.WARM_KERNELS is None and len(self._shards) > 1):
                for s in self._shards:
                    s.warm_kernels()
            if T.FALLBACK in ("index", "auto") and not T.NO_FAISS:
                need_i = len(X) * self.d * 4 + T.RESERVE + (12 << 30)
                if T.FALLBACK == "index" or min(torch.cuda.mem_get_info(dv)[0] for dv in self.devices) > need_i:
                    for s in self._shards:
                        s.build_faiss_index(X)
            self.fallback = "index" if self._shards[0].fidx is not None else "bfknn"
            global _TIEEMU_L2
            if T.EMULATE != "off" and _TIEEMU_L2 is None:
                _TIEEMU_L2 = _load_tieemu_l2()
            if T.CALIBRATE:
                self.calibration = [T.calibrate(s) for s in self._shards]
                for c in self.calibration:
                    c["metric"] = "L2"
                    c.setdefault("tieemu", {})["available"] = _TIEEMU_L2 is not None
                if not all(c["ok"] for c in self.calibration):
                    T._log(f"L2 calibration FAILED ({self.calibration}): searching with FAISS")
                    self._shards = None; self.mode = "faiss"; torch.cuda.empty_cache()
                    return None
            self.mode = "twinflat"
            for dv in self.devices:
                T.free_reset(dv)                          # FAISS / TieEmu allocated during the build and calibration
            T._log(f"L2: {len(X):,} x {self.d} on GPU {self.devices} in {time.time()-t:.1f}s"
                   f"{'; calibration ok' if T.CALIBRATE else ''}")
        return T.fp16_gate(self, self._shards, "fp16")       # r2

    def _twin_settled(self, k):
        """v9's rule plus 's il2 decisions: a k bucket whose il2 probe is pending, or whose whole-batch
        mode was just chosen and has not run yet, is not settled"""
        if not super()._twin_settled(k):
            return False
        key = _tf._emu_bucket(k)
        for sh in self._shards or []:
            if sh.il2_choice.get(key) is None and sh._il2_pending.get(key):
                return False
            if sh.il2_all_state.get(key) in ("pending_on", "warm", "trial", "trial_rows"):
                return False
        return True

    # ── r3: whole il2 batches against rows mode (pass 1 + il2 on the tied rows) by a timed A/B trial ──
    def _dec_l2(self):
        return self.__dict__.setdefault("_dec2", {"shape": {}, "saved": {}, "trial": {}, "route": {}, "retrials": {}})

    def _il2_trials(self):
        T = _tf
        return (T.ROUTE_TRIALS == "on" and T.IL2_ALL == "auto" and T.IL2 != "off" and T.TIE_ORDER == "faiss"
                and not T.PROFILE and bool(self._shards) and hasattr(self._shards[0], "il2_all_state"))

    def _il2_put(self, key, v):
        for sh in self._shards:
            if v is None:
                sh.il2_all_state.pop(key, None)
            else:
                sh.il2_all_state[key] = v

    def _route_shape(self, k, n):
        """the il2 whole-batch state of this call's size class (floor(log2 n)) goes into the shards' il2_all_state
        entry of the k bucket; the other class's state is parked (frozen decision or trial in progress)"""
        super()._route_shape(k, n)
        if n <= 0 or not self._il2_trials():
            return
        key = _tf._emu_bucket(k)
        sb = int(np.floor(np.log2(n)))
        d2 = self._dec_l2()
        cur = d2["shape"].get(key)
        if cur == sb:
            return
        if cur is not None:                              # parked as it is, an unfinished trial included
            d2["saved"][(key, cur)] = self._shards[0].il2_all_state.get(key)
            self._il2_put(key, d2["saved"].get((key, sb)))
        d2["shape"][key] = sb

    def route_state(self):
        r = super().route_state()
        r.update({f"il2:{a}:{b}": dict(v) for (a, b), v in self.__dict__.get("_dec2", {}).get("route", {}).items()})
        return r

    def _decide(self, k, probe_only=False, wall=None, n=0):
        """v9's decisions, then r3's il2 route trial: same rule as GpuIndexFlatIP._decide_route (one clock: wall
        seconds of the whole call per row; ROUTE_TRIAL_N alternating samples per route; minimum decides; frozen;
        per size class; re-opened when the tie-row fraction moves by ROUTE_RETRIAL_TIE). Replaces, for
        IL2_ALL = "auto", the untimed tie-fraction rule (whole batches from IL2_ALL_FRAC = 0.9 tied rows on), which
        kept rows mode on BIGANN 512 x 200 (0.82 tied rows; 40.2 ms against 31.8 ms for whole batches)."""
        super()._decide(k, probe_only=probe_only, wall=wall, n=n)
        T = _tf
        if probe_only or not n or wall is None or not self._il2_trials():
            return
        key = T._emu_bucket(k)
        shs = self._shards
        d2 = self._dec_l2()
        sb = d2["shape"].get(key)
        stt = shs[0].il2_all_state.get(key)
        ran_all = any(("il2all", key) in getattr(s, "_smp", {}) for s in shs)
        tl = [s._il2_last_tie[key] for s in shs if key in s._il2_last_tie]
        tie = float(np.mean(tl)) if tl else 0.0
        if stt in ("on", "rows"):
            rec = d2["route"].get((key, sb))
            if rec is None or d2["retrials"].get((key, sb), 0) >= T.ROUTE_RETRIAL_MAX:
                return
            if abs(tie - rec["tie"]) >= T.ROUTE_RETRIAL_TIE:
                rec["drift"] = rec.get("drift", 0) + 1
                if rec["drift"] >= T.ROUTE_RETRIAL_CALLS:
                    T._log(f"L2 k bucket {key} (2^{sb} rows): tie-row fraction {tie:.2f} (was {rec['tie']:.2f} at the "
                           f"il2 route decision): the decision is re-opened")
                    d2["retrials"][(key, sb)] = d2["retrials"].get((key, sb), 0) + 1
                    d2["route"].pop((key, sb), None); d2["trial"].pop((key, sb), None)
                    self._il2_put(key, None)
            else:
                rec["drift"] = 0
            return
        if stt is None:
            rr = [s._smp[("il2rows", key)] for s in shs if ("il2rows", key) in getattr(s, "_smp", {})]
            if not rr or ran_all or any(s.il2_choice.get(key) != "il2" for s in shs) or not sum(r[1] for r in rr):
                return
            d2["trial"][(key, sb)] = {"all": [], "rows": [], "low": tie < T.IL2_ALL_FRAC, "tie_gate": tie,
                                      "r0": wall / n}
            self._il2_put(key, "warm")
            return
        tr = d2["trial"].get((key, sb))
        if tr is None:                                   # started by the il2 probe: no rows-mode call on the clock yet
            tr = d2["trial"].setdefault((key, sb), {"all": [], "rows": [], "low": tie < T.IL2_ALL_FRAC,
                                                    "tie_gate": tie, "r0": None})
        if stt == "warm":
            if ran_all:
                self._il2_put(key, "trial")
            return
        if stt == "trial":
            if ran_all:
                tr["all"].append(wall / n); tr["tie_all"] = tie
                if self._route_abort(tr):
                    self._route_freeze(d2, key, sb, tr, self._il2_put, "rows", "L2 il2 ", early=True)
                else:
                    self._il2_put(key, "trial_rows")
            return
        if stt != "trial_rows" or ran_all:
            return
        tr["rows"].append(wall / n); tr["tie_rows"] = tie
        if self._route_abort(tr):
            self._route_freeze(d2, key, sb, tr, self._il2_put, "rows", "L2 il2 ", early=True)
        elif self._route_more(tr):
            self._il2_put(key, "trial")
        else:
            self._route_freeze(d2, key, sb, tr, self._il2_put, "on" if min(tr["all"]) < min(tr["rows"]) else "rows",
                               "L2 il2 ")

    def range_search(self, x, thresh):
        raise NotImplementedError("TwinFlat L2: range_search is not implemented")


def _search_guard(self, x, k, *a, **kw):
    if _tf.THRESHOLD is not None:
        raise NotImplementedError("TwinFlat L2: THRESHOLD (range-limited top-k) is not implemented")
    return _tf.GpuIndexFlatIP.search(self, x, k, *a, **kw)


GpuIndexFlatL2.search = _search_guard
