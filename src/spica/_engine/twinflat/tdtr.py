"""TDTR: tile-decomposed tie resolution (FAISS's own tie order at the cost of a few exact chains per tile).

FAISS 1.8 GpuIndexFlatIP / bfKnn on an index of N > tile_cols columns answers a query row r as
    PairSelect( inc(L_{r,0}) ++ inc(L_{r,1}) ++ ... ++ inc(L_{r,nT-1}) )
where L_{r,t} is BlockSelect's sorted top-k list (key, tile-relative id) of column tile t, inc() adds t * tile_cols
to the ids (incrementIndex) and PairSelect is BlockSelectPair. TDTR builds every L_{r,t} itself and runs FAISS's
own PairSelect (libtieemu tie_increment + tie_pair, compiled from the verbatim FAISS 1.8.0 headers):

  1. per-tile certified cut: the fp16 scores of the row against tile t, cut into blocks of `ch_t` columns;
     tau_{r,t} = the k-th largest block maximum (k distinct columns have fp16 score >= tau), so the tile's exact
     k-th score is >= tau - b_r and every column whose exact score is >= the tile's k-th has fp16 score
     >= tau - 2 b_r (Lemma 3 applied per tile). Those columns are the tile's candidates.
  2. every candidate is re-scored with the sequential fp32 FMA chain (FAISS's full-tile bits, calibrated), the
     candidates of (r, t) are sorted (score desc, column asc) and the first k form L'_{r,t}; the (k+1)-th score
     s'_{r,t} is kept too.
  3. T_r = the k-th largest key of the row (over all lists). (r, t) is FLAGGED when L'_{r,t} holds two equal keys
     >= T_r, or its k-th key equals s'_{r,t} and is >= T_r: only then can FAISS's list differ from L'_{r,t} at a
     slot that holds a key >= T_r (docs/TDTR_PROOF.md, Lemma 2).
  4. flagged (r, t): FAISS's own list -- bfKnn on tile t alone with the flagged rows (one call per tile, padded to
     a partial-tile height verified to give full-tile bits, else to whole query tiles); its keys must equal the
     keys of L'_{r,t} (else the row is not answered here).
  5. FAISS's pair pass over the lists -> (D, I) = FAISS's answer (docs/TDTR_PROOF.md, Theorem).

Everything that is not verified is left to the caller (ok = False): rows whose candidates overflow, tiles with
fewer columns than k that are flagged, keys of a FAISS tile call that differ from the chain keys, rows whose k-th
key is FAISS's sentinel, rows of a sub-batch that ran out of memory even at SUB_ROWS_MIN rows. Rows are processed in
sub-batches sized from the free memory (sub_rows); a sub-batch that runs out of memory is retried with half the rows
(every row is answered independently, so the split changes no output bit). The shard must have passed
calibrate()'s TDTR check (fma_ok, col_tail_ok, chain kernel bits, TDTR == FAISS on the calibration rows).
"""
import ctypes
import os
import time

import numpy as np
import torch

from . import bounds as _bounds
from .core import cut_down, lowp_down, norm64_up, sortable_desc

FLT_MAX = 3.4028234663852886e38
HERE = os.path.dirname(os.path.abspath(__file__))
BLOCK_MULT = 4            # per-tile blocks: the largest power of two ch_t <= CH_MAX with tile_cols / ch_t >= 4 k
CH_MAX = 64                # 64-column blocks: few columns re-read per candidate
BLOCKS_ROWTILE_MAX = 8    # a (row, tile) with more than max(8 k, 4096) blocks reaching its cut: row not answered here
LIST_BYTES_BUDGET = 8 << 30     # rows per sub-batch: lists (keys fp32 + ids int64) of at most this many bytes
SUB_MEM_FRACTION = 0.5    # rows per sub-batch: also at most this fraction of free memory / per-row working set
SUB_ROWS = None           # rows per sub-batch forced (tests); None: from memory (sub_rows())
SUB_ROWS_MIN = 32         # out of memory in a sub-batch: halve its rows and retry, down to this many; a sub-batch of
                          # this size that still fails is left to the caller (ok = False), the other rows go on
SUB_BYTES = 1 << 30       # candidate blocks gathered at a time (bytes of fp16 scores)
CHAIN_NC = 1              # chains per thread in the CUDA kernel (1 measured fastest)
CHAIN_IMPL = "auto"       # "cuda" (libtdtr.so) | "triton" (twinflat._triton.rescore_fma) | "auto" (cuda if it loads)
_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        L = ctypes.CDLL(os.environ.get("TDTR_LIB", os.path.join(HERE, "libtdtr.so")))
        vp, ll, i = ctypes.c_void_p, ctypes.c_longlong, ctypes.c_int
        L.tdtr_chain.argtypes = [vp, ll, vp, vp, ll, i, vp, vp, ll, vp, i, i, vp]
        L.tdtr_chain.restype = ctypes.c_int
        L.tdtr_abi.restype = ctypes.c_int
        assert L.tdtr_abi() == 1
        _LIB = L
    return _LIB


def available():
    try:
        lib()
        return True
    except OSError:
        return False


def _p(t):
    return ctypes.c_void_p(t.data_ptr()) if t is not None else ctypes.c_void_p(0)


def chain(q32, X32, r, c, Xh=None, mode=0, impl=None):
    """fp32 FMA-chain scores of pairs (r, c): q32 (B x d) fp32 contiguous, X32 (N x d) fp32 contiguous, r / c any
    integer tensors (converted to int32). Xh: fp16 copy (N' x DP, N' >= N) that holds X32 exactly, or None.
    mode 1: scalar fp32 kernel (diagnostic)."""
    impl = impl or CHAIN_IMPL
    P = len(r)
    out = torch.empty(P, dtype=torch.float32, device=q32.device)
    if P == 0:
        return out
    if impl == "triton" or (impl == "auto" and not available()):
        from . import _triton as _tk
        return _tk.rescore_fma(q32.contiguous(), X32, r, c)
    q32 = q32.contiguous()
    r32 = r.to(torch.int32).contiguous()
    c32 = c.to(torch.int32).contiguous()
    stream = ctypes.c_void_p(torch.cuda.current_stream(q32.device).cuda_stream)
    rc = lib().tdtr_chain(_p(q32), q32.stride(0), _p(X32), _p(Xh), Xh.stride(0) if Xh is not None else 0,
                          q32.shape[1], _p(r32), _p(c32), P, _p(out), int(mode), CHAIN_NC, stream)
    if rc != 0:
        raise RuntimeError(f"tdtr_chain: CUDA error {rc}")
    return out


def canon(sh, s):
    """the sign-of-zero rule of FAISS's scores on this shard (calibrate(): cuBLAS's epilogue writes -0 as +0):
    every score TDTR emits -- chain re-scores and TieEmu tile keys -- goes through it (FAISS's own tile lists already
    follow it). -0 and +0 compare equal, so the rule changes no comparison, only the output bits."""
    if getattr(sh, "zero_canon", False):
        from .core import canon_zero
        return canon_zero(s)
    return s


def tile_block(tile_cols, k):
    """block width of the per-tile cut: the largest power of two <= CH_MAX dividing tile_cols with
    tile_cols / ch >= BLOCK_MULT * k (at least 1)"""
    ch = CH_MAX
    while ch > 1 and (tile_cols % ch or tile_cols // ch < BLOCK_MULT * k):
        ch //= 2
    return ch


def heights_pad(sh, m):
    """rows of a FAISS call for m real rows: whole query tiles, plus the smallest partial-tile height >= m mod
    tile_rows that calibration verified (sh.heights[h] True: full-tile bits), else one more whole tile"""
    tr = sh.tile_rows
    rem = m % tr
    if rem == 0:
        return m
    ok = sorted(h for h, v in sh.heights.items() if v and h >= rem and h < tr)
    return m - rem + (ok[0] if ok else tr)


TILE_STREAMS = 4           # FAISS tile calls of one batch run overlapped on this many resources (streams)
TILE_TEMP_MEM = 3 << 29    # temporary memory of each pooled resource (1.5 GiB: two 512 x 262,144 fp32 buffers)
TILE_SEQ_ROWS = 64         # tile calls of >= this many rows on average run one after another


def _pool(sh):
    """FAISS resources for the overlapped tile calls of this shard (each has its own default stream). A single
    call through the shard's own resources when the memory for more is not free."""
    import faiss as _faiss
    if getattr(sh, "_tdtr_pool", None) is None:
        pool = []
        free = torch.cuda.mem_get_info(sh.dev)[0]
        nres = TILE_STREAMS if free > (TILE_STREAMS * TILE_TEMP_MEM + (8 << 30)) else 1
        for _ in range(nres if nres > 1 else 0):
            r = _faiss.StandardGpuResources()
            r.setTempMemory(TILE_TEMP_MEM)
            pool.append(r)
        sh._tdtr_pool = pool or [sh.res]
        sh._tdtr_pool_used = False
        _settings().free_reset(sh.dev)
    return sh._tdtr_pool


def _bfknn_async(res, sh, Xt, qt, k, Dt, It):
    import faiss as _faiss
    a = _faiss.GpuDistanceParams()
    a.metric = _faiss.METRIC_INNER_PRODUCT; a.k = k; a.dims = sh.d
    a.vectors = _faiss.cast_integer_to_void_ptr(Xt.data_ptr()); a.vectorsRowMajor = True
    a.vectorType = _faiss.DistanceDataType_F32; a.numVectors = len(Xt)
    a.queries = _faiss.cast_integer_to_void_ptr(qt.data_ptr()); a.queriesRowMajor = True
    a.queryType = _faiss.DistanceDataType_F32; a.numQueries = len(qt)
    a.outDistances = _faiss.cast_integer_to_float_ptr(Dt.data_ptr())
    a.outIndicesType = _faiss.IndicesDataType_I64
    a.outIndices = _faiss.cast_integer_to_void_ptr(It.data_ptr())
    a.device = sh.devno
    _faiss.bfKnn(res, a)


def faiss_tiles(sh, jobs, k):
    """FAISS's own BlockSelect lists: jobs = [(t, q32 rows)], for each the result of bfKnn on column tile t alone
    (tile-relative ids). Rows are padded (zeros) to a verified height, so the SGEMM of the tile has the shape of
    FAISS's full call. Calls are spread over the resource pool (one stream each) and overlap on the GPU."""
    if not jobs:
        return []
    TC = sh.tile_cols
    pool = _pool(sh)
    if sum(len(q) for _, q in jobs) >= TILE_SEQ_ROWS * len(jobs):
        pool = pool[:1]                     # calls of many rows fill the GPU alone; concurrent ones only contend
    bufs = []
    for t, q32 in jobs:
        m = len(q32)
        mp = heights_pad(sh, m)
        qt = torch.zeros((mp, sh.d), dtype=torch.float32, device=sh.dev)
        qt[:m] = q32
        bufs.append((t, m, qt, torch.empty((mp, k), dtype=torch.float32, device=sh.dev),
                     torch.empty((mp, k), dtype=torch.int64, device=sh.dev)))
    torch.cuda.synchronize(sh.dev)                        # inputs ready before FAISS's streams read them
    for i, (t, m, qt, Dt, It) in enumerate(bufs):
        Xt = sh.X32[t * TC:min(sh.N, (t + 1) * TC)]
        res = pool[i % len(pool)]
        try:
            _bfknn_async(res, sh, Xt, qt, k, Dt, It)
        except RuntimeError:                              # temp memory held by torch's cache: release, retry
            for r_ in pool:
                r_.syncDefaultStreamCurrentDevice()
            torch.cuda.empty_cache()
            _settings().free_reset(sh.dev)
            _bfknn_async(res, sh, Xt, qt, k, Dt, It)
    for r_ in pool:
        r_.syncDefaultStreamCurrentDevice()
    torch.cuda.synchronize(sh.dev)
    if not getattr(sh, "_tdtr_pool_used", True):      # the pooled resources allocated their temporary memory now
        sh._tdtr_pool_used = True
        _settings().free_reset(sh.dev)
    return [(Dt[:m], It[:m]) for (t, m, qt, Dt, It) in bufs]


TILE_METHOD = "auto"       # FAISS's list of a flagged (row, tile): "faiss" (bfKnn on that tile, overlapped calls) |
                           # "emu" (TieEmu's tile pass -- FAISS's BlockSelect on certified fp16 scores -- all pairs
                           # of a batch in one launch) | "auto": emu when k <= TILE_EMU_KMAX and TieEmu passed
                           # calibrate() on this shard, else faiss. The ragged last tile always uses faiss.
TILE_EMU_KMAX = 256
EMU_PAIR_BYTES = 4 << 30   # fp32 tile scores of the pairs of one TieEmu launch


TILE_EMU_ROWS = 64         # k > TILE_EMU_KMAX: TieEmu too when the flagged tiles hold < 64 rows each on average
                           # (FAISS's per-call latency dominates there: one CUDA block scans a whole tile)


def tile_method(sh, k, rows_per_tile=None):
    if TILE_METHOD != "auto":
        # a forced "emu" still needs the emulator GEMM's Assumption-1 verdict
        return TILE_METHOD if (TILE_METHOD != "emu" or _SETTINGS.emu_gemm_ok(sh)) else "faiss"
    if not (getattr(sh, "tdtr_emu_tiles_ok", False) and getattr(sh, "emu_ok", False) and sh.emu_usable()):
        return "faiss"
    if k <= TILE_EMU_KMAX or (rows_per_tile is not None and rows_per_tile < TILE_EMU_ROWS):
        return "emu"
    return "faiss"


def emu_tiles(sh, jobs, k):
    """FAISS's BlockSelect list of each (tile t, rows) job by TieEmu's tile pass (libtieemu: FAISS 1.8's BlockSelect
    from the verbatim headers, run on fp16 tensor-core scores with the certified bound, exact chain scores wherever
    a comparison is not decided by the bound): one CUDA block per (row, tile) pair, every pair of a group in one
    launch (per-block tile offsets). Full tiles only. Returns [(D, I)] per job and a per-job bool tensor `trusted`
    (False where the emulator reached an undecidable comparison: such a row must not use the result)."""
    if not jobs:
        return [], []
    mod = _SETTINGS._load_tieemu_for_tdtr()
    L = mod.lib()
    emu = sh._emu()
    TC, dev, d = sh.tile_cols, sh.dev, sh.d
    sizes = [len(q) for _, q in jobs]
    Qp = torch.cat([q for _, q in jobs]).contiguous()
    tl_ = torch.cat([torch.full((n,), t, dtype=torch.int64, device=dev) for (t, _), n in zip(jobs, sizes)])
    P = len(Qp)
    Dout = torch.empty((P, k), dtype=torch.float32, device=dev)
    Iout = torch.empty((P, k), dtype=torch.int64, device=dev)
    bad = torch.zeros(P, dtype=torch.bool, device=dev)
    Xe16 = emu.X16 if emu.exact16 else getattr(emu, "X16e", None)     # exact fp16 rows (scan copy or Xex16)
    use_half = Xe16 is not None and d % 8 == 0
    Xh = Xe16 if use_half else None
    free = _SETTINGS.free_avail(dev)
    per = TC * 4 + (-(-TC // 32)) * 4
    cap = max(1, min(P, min(EMU_PAIR_BYTES, int(free * 0.25)) // per))
    stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    for a0 in range(0, P, cap):
        a1 = min(P, a0 + cap)
        n = a1 - a0
        qb = Qp[a0:a1]
        q16, E = emu.bound(qb)
        S = torch.empty((n, TC), dtype=torch.float32, device=dev)
        CMX = torch.empty((n, -(-TC // 32)), dtype=torch.float32, device=dev)
        tb = tl_[a0:a1]
        # pairs are grouped by tile (jobs are per tile): one GEMM per tile segment
        seg = torch.unique_consecutive(tb, return_counts=True)
        o = 0
        for t, c in zip(seg[0].tolist(), seg[1].tolist()):
            mod.scores16(q16[o:o + c], emu.X16[t * TC:(t + 1) * TC], S[o:o + c], CMX[o:o + c])
            o += c
        offs = (tb * TC).to(torch.int32).contiguous()
        cnt = torch.zeros((n, mod.NCNT), dtype=torch.int32, device=dev)
        rc = L.tie_tile(1, _p(S), S.stride(0), TC, 0, _p(Dout[a0:a1]), None, _p(Iout[a0:a1]), k, k, n,
                        _p(qb), _p(sh.X32), _p(E), _p(CMX), CMX.stride(0), _p(cnt), d, emu.tol_mult, 1,
                        _p(Xh), emu.DP, _p(offs), 0, 2, 0, None, None, 0, None, 0, stream)
        if rc != 0:
            raise RuntimeError(f"tie_tile: CUDA error {rc}")
        bad[a0:a1] = cnt[:, 7] > 0
        del S, CMX
    Dout = canon(sh, Dout)                                 # TieEmu's keys are raw FMA chains
    out, trusted, o = [], [], 0
    for n in sizes:
        out.append((Dout[o:o + n], Iout[o:o + n])); trusted.append(~bad[o:o + n]); o += n
    return out, trusted


GATHER_CPU = True          # CPU (tests): the same gather + rank path as on CUDA (False: the older sort path)
USE_TRITON = True          # fused block maxima + candidate selection (tdtr_triton.py) on CUDA; False: torch ops
STABLE_SORT = False        # lists: equal scores in input order (True) or any order (False; same output, faster)
KTH = "topk"               # k-th largest block maximum: "topk" (fp16 radix select, fastest measured) | "sort"


def kth_largest(x, k):
    """k-th largest along the last dimension (x: fp16 / fp32), as fp32"""
    if KTH == "topk":
        return torch.topk(x, k, dim=-1).values[..., -1].float()
    return torch.sort(x, dim=-1, descending=True).values[..., k - 1].float()


def prep(sh, q32):
    """low-precision queries and the per-row margin 2 m_r of the top-k cut, exactly as _Shard.search forms them
    (BOUND / MARGIN / MARGIN_MULT honoured; fp64, directed cuts are formed later by cut_down)"""
    T = _settings()
    B = len(q32)
    qn = norm64_up(q32)
    qlp, qs, dq = T.quantize(q32, sh.prec, sh.DP)
    if T.BOUND == "apriori":                              # as _Shard.search (absolute floor not scaled)
        dq = _bounds.apriori_dnorm(sh.prec, sh.d, 1.0) * qn if T.APRIORI_FLOOR == "scaled" else \
            _bounds.apriori_dnorm(sh.prec, sh.d, qn)
    bound = _bounds.combine(dq, qn, sh.dxmax, sh.xmax, sh.d, sh.prec, None, cut="directed")
    if T.BOUND == "theory":
        bound = torch.full_like(bound, T._theory_eps(sh.d, float(qn.max()) if B else 0.0, sh.xmax, None, False))
    margin = (T.MARGIN * qn * sh.xmax) if T.MARGIN is not None else T.MARGIN_MULT * bound
    return qlp, qs, 2 * margin


_SETTINGS = None


def _settings():
    """the twinflat package module whose settings TDTR reads (set by twinflat/__init__.py)"""
    return _SETTINGS


def _cuts(m2b, tau, sdt):
    """per (row, tile) cut tau - 2 m formed with directed roundings (<= the exact value), in the score format"""
    c = cut_down(tau, m2b if tau.dim() == 1 else m2b[:, None].expand_as(tau))
    return lowp_down(c, sdt) if sdt != torch.float32 else c


SLOT_CAP_MAX = 1 << 16     # candidates of one (row, tile) beyond this: the row is not answered by TDTR


def list_cap(k):
    """first padding per (row, tile) of the candidate lists: 1.5 k + 64 (rows beyond it get their own padding)"""
    return max(k + 1, -(-(3 * k // 2 + 64) // 64) * 64)


def _lists_ranked(sh, qb, Xh, k, nT, rr, tl_, cc, tiles, OK, OV, KP1, good, cnt_, tick, ts):
    """lists of full tiles from their candidates (rr, tl_ = tile index into `tiles`, cc = column inside the tile),
    given in (row, tile) order: chain scores, rank inside each (row, tile) by position, padded (row, tile, slot)
    scores, top k + 1 per (row, tile) by score (any order among equal scores), into OK / OV / KP1"""
    dev = qb.device
    TC = sh.tile_cols
    m, nf = len(OK), len(tiles)
    ti = torch.tensor(tiles, dtype=torch.long, device=dev)
    cnt_["cand"] += len(rr)
    s = canon(sh, chain(qb, sh.X32, rr, cc + ti[tl_] * TC, Xh))
    ts = tick("chain", ts)
    gid = rr * nf + tl_
    cnt = torch.bincount(gid, minlength=m * nf).view(m, nf)
    first = (torch.cumsum(cnt.flatten(), 0) - cnt.flatten())
    rank = torch.arange(len(gid), device=dev) - first[gid]
    good &= ~(cnt < k).any(1)                               # full tiles: >= k candidates (certified cut)
    cap = list_cap(k)
    big = (cnt > cap).any(1)
    groups = [(torch.nonzero(~big).flatten(), cap)]
    if bool(big.any()):                                     # rows with a crowded (row, tile): their own padding
        huge = (cnt > SLOT_CAP_MAX).any(1)                  # only these rows are not answered here
        if bool(huge.any()):
            good &= ~huge
        rb = torch.nonzero(big & ~huge).flatten()
        if len(rb):
            groups.append((rb, 1 << (int(cnt[rb].max()) - 1).bit_length()))
    OKv, OVv = OK.view(m, nT, k), OV.view(m, nT, k)
    sel_row = torch.full((m,), -1, dtype=torch.long, device=dev)
    for rows_g, cap_g in groups:
        if not len(rows_g):
            continue
        sel_row.fill_(-1)
        sel_row[rows_g] = torch.arange(len(rows_g), device=dev)
        keep = sel_row[rr] >= 0
        gr = sel_row[rr[keep]]
        SC = torch.full((len(rows_g), nf, cap_g), float("-inf"), dtype=torch.float32, device=dev)
        CI = torch.zeros((len(rows_g), nf, cap_g), dtype=torch.int32, device=dev)
        SC[gr, tl_[keep], rank[keep]] = s[keep]
        CI[gr, tl_[keep], rank[keep]] = cc[keep].to(torch.int32)
        kk1 = min(k + 1, cap_g)
        vals, idx = torch.topk(SC, kk1, dim=2)              # sorted, descending
        del SC
        ri = rows_g[:, None]
        OKv[ri, ti[None, :]] = vals[:, :, :k]
        OVv[ri, ti[None, :]] = torch.gather(CI, 2, idx[:, :, :k]).long()
        if kk1 > k:
            KP1[ri, ti[None, :]] = vals[:, :, k]
        del vals, idx, CI
    return tick("lists", ts)


def row_bytes(nT, TC, k, ch_t):
    """working set of one row in a TDTR sub-batch (bytes): the lists OK / OV / KP1 and the flag / T_r temporaries
    over all nT tiles, plus one tile of fp16 scores, its block maxima and its candidates (the score chunk holds at
    least one tile; more tiles per chunk only when the memory is free at that point)"""
    lists = nT * (k * 24 + 8)                       # keys fp32 + ids int64 + flag / top-k temporaries
    tile = TC * 2 + (TC // max(ch_t, 1)) * 4 + 2 * k * 48 + list_cap(k) * 8
    return lists + tile


def sub_rows(B, nT, TC, k, ch_t, free):
    """rows per TDTR sub-batch: the lists within LIST_BYTES_BUDGET and the per-row working set (row_bytes) within
    SUB_MEM_FRACTION of the free memory; SUB_ROWS forces it"""
    if SUB_ROWS:
        return max(1, min(B, int(SUB_ROWS)))
    by_lists = LIST_BYTES_BUDGET // max(1, nT * k * 12)
    by_mem = int(free * SUB_MEM_FRACTION) // max(1, row_bytes(nT, TC, k, ch_t))
    return max(1, min(B, max(SUB_ROWS_MIN, min(by_lists, by_mem))))


def _is_oom(e):
    """a CUDA out-of-memory error from torch, or a FAISS / CUDA allocation failure surfaced as a RuntimeError"""
    if isinstance(e, getattr(torch, "OutOfMemoryError", ())) or isinstance(e, MemoryError):
        return True
    msg = str(e).lower()
    return isinstance(e, RuntimeError) and ("out of memory" in msg or "cudamalloc" in msg or "alloc" in msg
                                            and "fail" in msg)


VEC_FLAGS = True           # the flagged (row, tile) pairs of a sub-batch are handled with whole-tensor operations
                           # (one nonzero, one TieEmu pass over all pairs, one key check) instead of a host loop over
                           # the flagged tiles (v8: ~15 small GPU operations and 2-3 host syncs per tile, which made
                           # TDTR host-bound at small batches). Same jobs, same kernels, same
                           # order of the pairs (tile ascending, row ascending); only the bookkeeping is batched.


def _flagged_vec(sh, qb, eq, OK, OV, good, k, TC, N, nT, nfull_tiles, cnt_, free=None):
    """the v8 loop of search() over the flagged tiles, on all flagged (row, tile) pairs at once. FAISS's own
    list of each flagged pair (bfKnn per tile, or TieEmu's tile pass on full tiles), its keys checked against the
    chain keys, then written into OK / OV; rows whose keys disagree (or TieEmu could not decide) -> good = False.
    Counters rej_keys / rej_emu count pairs against `good` before this sub-batch's updates (v8: in tile order)."""
    m = len(eq)
    dev = eq.device
    pr, pt = torch.nonzero(eq, as_tuple=True)            # row asc, tile asc
    P = len(pr)
    cnt_["flag"] += P
    if P == 0:
        return
    cnt_["flag_rows"] += int(eq.any(1).sum())
    o = torch.argsort(pt * m + pr)                       # tile asc, row asc inside a tile (the v8 job order)
    pr, pt = pr[o], pt[o]
    ut, uc = torch.unique_consecutive(pt, return_counts=True)
    ut_l, uc_l = ut.tolist(), uc.tolist()
    meth = tile_method(sh, k, P / max(1, len(ut_l)))
    narrow_t = [tt for tt in ut_l if min(TC, N - tt * TC) < k]   # FAISS's list of a tile narrower than k: not used
    if narrow_t:
        nm = torch.isin(pt, torch.tensor(narrow_t, dtype=pt.dtype, device=dev))
        rn = pr[nm]
        cnt_["rej_narrow"] += int(good[rn].sum())
        good[rn] = False
        keep = ~nm
        pr, pt = pr[keep], pt[keep]
        ut_l, uc_l = zip(*[(a, b) for a, b in zip(ut_l, uc_l) if a not in narrow_t]) if len(pr) else ((), ())
        ut_l, uc_l = list(ut_l), list(uc_l)
        if not len(pr):
            return
    if meth == "emu":
        ise_t = [tt < nfull_tiles for tt in ut_l]
    else:
        ise_t = [False] * len(ut_l)
    # FAISS tile calls (ragged last tile, or the "faiss" method): one bfKnn per tile as in v8
    fj, fsel = [], []
    o0 = 0
    emu_sel = []
    for tt, c, ise in zip(ut_l, uc_l, ise_t):
        if ise:
            emu_sel.append((o0, c, tt))
        else:
            fj.append((tt, qb[pr[o0:o0 + c]])); fsel.append((o0, c))
        o0 += c
    Dall = torch.empty((len(pr), k), dtype=torch.float32, device=dev)
    Iall = torch.empty((len(pr), k), dtype=torch.int64, device=dev)
    tru = torch.ones(len(pr), dtype=torch.bool, device=dev)
    if fj:
        res = faiss_tiles(sh, fj, k)
        for (a, c), (Dt, It) in zip(fsel, res):
            Dall[a:a + c], Iall[a:a + c] = Dt, It
    cnt_["calls"] += len(fj)
    if emu_sel:
        # emu pairs are contiguous runs of the sorted pair list; gather them (tile asc, row asc)
        idx = torch.cat([torch.arange(a, a + c, device=dev) for a, c, _ in emu_sel]) if len(emu_sel) > 1 else \
            torch.arange(emu_sel[0][0], emu_sel[0][0] + emu_sel[0][1], device=dev)
        with _SETTINGS._EMU_LOCK:
            De, Ie, te = emu_pairs(sh, qb[pr[idx]], pt[idx], [tt for _, _, tt in emu_sel],
                                   [c for _, c, _ in emu_sel], k, free)
        Dall[idx], Iall[idx], tru[idx] = De, Ie, te
        cnt_["emu_pairs"] += len(idx)
    OKv, OVv = OK.view(m, nT, k), OV.view(m, nT, k)
    same = (Dall == OKv[pr, pt]).all(1)                  # the keys (comparison-equal) must agree
    g0 = good[pr]
    cnt_["rej_keys"] += int((~same & g0).sum())
    cnt_["rej_emu"] += int((same & ~tru & g0).sum())
    same &= tru
    good[pr[~same]] = False
    OKv[pr, pt] = Dall
    OVv[pr, pt] = Iall


def emu_pairs(sh, Qp, tl_, seg_t, seg_c, k, free=None):
    """emu_tiles() on concatenated pairs: Qp (P x d fp32) rows, tl_ (P) tiles (ascending, runs given by seg_t /
    seg_c), all full tiles. Same kernels and arguments as emu_tiles (one scores16 GEMM per tile segment, one
    tie_tile launch per memory chunk); returns D (P x k), I (P x k), trusted (P bool)."""
    mod = _SETTINGS._load_tieemu_for_tdtr()
    L = mod.lib()
    emu = sh._emu()
    TC, dev, d = sh.tile_cols, sh.dev, sh.d
    P = len(Qp)
    Qp = Qp.contiguous()
    Dout = torch.empty((P, k), dtype=torch.float32, device=dev)
    Iout = torch.empty((P, k), dtype=torch.int64, device=dev)
    bad = torch.zeros(P, dtype=torch.bool, device=dev)
    Xe16 = emu.X16 if emu.exact16 else getattr(emu, "X16e", None)     # exact fp16 rows (scan copy or Xex16)
    use_half = Xe16 is not None and d % 8 == 0
    Xh = Xe16 if use_half else None
    if free is None:
        free = _SETTINGS.free_avail(dev)
    per = TC * 4 + (-(-TC // 32)) * 4
    cap = max(1, min(P, min(EMU_PAIR_BYTES, int(free * 0.25)) // per))
    stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    # host-side segment table (tile, start, count) over the whole pair list
    segs, o = [], 0
    for t, c in zip(seg_t, seg_c):
        segs.append((t, o, c)); o += c
    for a0 in range(0, P, cap):
        a1 = min(P, a0 + cap)
        n = a1 - a0
        qb = Qp[a0:a1]
        q16, E = emu.bound(qb)
        S = torch.empty((n, TC), dtype=torch.float32, device=dev)
        CMX = torch.empty((n, -(-TC // 32)), dtype=torch.float32, device=dev)
        for t, s0, c in segs:                              # the parts of the tile segments inside [a0, a1)
            lo, hi = max(s0, a0), min(s0 + c, a1)
            if lo < hi:
                mod.scores16(q16[lo - a0:hi - a0], emu.X16[t * TC:(t + 1) * TC], S[lo - a0:hi - a0],
                             CMX[lo - a0:hi - a0])
        offs = (tl_[a0:a1] * TC).to(torch.int32).contiguous()
        cnt = torch.zeros((n, mod.NCNT), dtype=torch.int32, device=dev)
        rc = L.tie_tile(1, _p(S), S.stride(0), TC, 0, _p(Dout[a0:a1]), None, _p(Iout[a0:a1]), k, k, n,
                        _p(qb), _p(sh.X32), _p(E), _p(CMX), CMX.stride(0), _p(cnt), d, emu.tol_mult, 1,
                        _p(Xh), emu.DP, _p(offs), 0, 2, 0, None, None, 0, None, 0, stream)
        if rc != 0:
            raise RuntimeError(f"tie_tile: CUDA error {rc}")
        bad[a0:a1] = cnt[:, 7] > 0
        del S, CMX
    Dout = canon(sh, Dout)                                 # TieEmu's keys are raw FMA chains
    return Dout, Iout, ~bad


def search(sh, q32, k, st=None, m2=None, qlp=None, qs=None):
    """FAISS's (D, I) for the rows of q32 (fp32, finite, inside the fp16 range: the caller filters) by TDTR.
    Returns D (B x k fp32), I (B x k int64), ok (B bool: False -> the caller must answer that row) and a stats dict."""
    t_all = time.perf_counter()
    T = _settings()
    dev = sh.dev
    B, d = q32.shape
    N, TC = sh.N, sh.tile_cols
    nT = -(-N // TC)
    nfull_tiles = N // TC                                   # tiles 0 .. nfull_tiles-1 have TC columns
    stt = {"rows": B, "k": k, "tiles": nT}
    D = torch.full((B, k), -1.0, dtype=torch.float32, device=dev)
    I = torch.full((B, k), -1, dtype=torch.int64, device=dev)
    ok = torch.zeros(B, dtype=torch.bool, device=dev)
    if B == 0:
        return D, I, ok, stt
    q32 = q32.contiguous()
    if qlp is None:
        qlp, qs, m2 = prep(sh, q32)
    Xh = sh.Xlp if (getattr(sh, "lowp_exact", False) and sh.prec == "fp16" and sh.Xlp is not None) else \
        getattr(sh, "Xex16", None)                         # the exact unsnapped fp16 copy, if kept
    stt["chain_src"] = "fp16" if Xh is not None else "fp32"
    ch_t = tile_block(TC, k)
    nb = TC // ch_t
    blk_max = max(BLOCKS_ROWTILE_MAX * k, 4096)
    stt["ch_t"] = ch_t
    sdt = torch.float32 if sh.prec == "int8" else torch.float16 if sh.prec != "bf16" else torch.bfloat16
    if dev.type == "cuda":
        free = _SETTINGS.free_avail(dev)
    else:
        free = 1 << 34
    R = sub_rows(B, nT, TC, k, ch_t, free)
    tm = {"score": 0.0, "cut": 0.0, "select": 0.0, "chain": 0.0, "lists": 0.0, "flags": 0.0, "faiss_tiles": 0.0,
          "pair": 0.0}
    cnt_ = {"cand": 0, "flag": 0, "calls": 0, "flag_rows": 0, "tie_rows": 0, "emu_pairs": 0, "rej_narrow": 0,
            "rej_keys": 0, "rej_emu": 0}

    def tick(name, t0):
        if T.PROFILE and dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        tm[name] += t1 - t0
        return t1

    def sub(r0, r1):
        m = r1 - r0
        qb, qlb, m2b = q32[r0:r1], qlp[r0:r1], m2[r0:r1]
        qsb = qs[r0:r1] if (qs is not None and qs.dim() > 0) else qs
        OK = torch.full((m, nT * k), -FLT_MAX, dtype=torch.float32, device=dev)
        OV = torch.full((m, nT * k), -1, dtype=torch.int64, device=dev)
        KP1 = torch.full((m, nT), float("-inf"), dtype=torch.float32, device=dev)
        good = torch.ones(m, dtype=torch.bool, device=dev)
        free_ = free
        if dev.type == "cuda":
            free_ = _SETTINGS.free_avail(dev)
        # S chunk (fp16) + block maxima + the chunk's candidates (~48 B per pair, ~1.5 k pairs per row-tile)
        per_tile = m * TC * 2 + m * k * 2 * 48
        tpc = max(1, min(nT, int(free_ * T.MEM_FRACTION) // max(per_tile, 1)))
        if getattr(T, "SHAPE_GUARD", "off") != "off" and getattr(T, "SHAPE_PROBE", None) is not None and tpc < nT:
            tpc = 1 << (tpc.bit_length() - 1)          # power-of-two tiles per score chunk (few GEMM shapes)
        for t0 in range(0, nT, tpc):
            t1 = min(nT, t0 + tpc)
            ts = time.perf_counter()
            c0, c1 = t0 * TC, min(t1 * TC, sh.NP)
            S = sh._score(qlb, qsb, c0, c1)                     # (m x (c1 - c0)), -inf past N
            ts = tick("score", ts)
            nf = max(0, min(t1, nfull_tiles) - t0)              # full tiles of this chunk
            parts = []                                          # (rows, tile, column in tile) per part
            if nf and (GATHER_CPU or dev.type == "cuda"):
                if USE_TRITON and dev.type == "cuda":
                    from . import tdtr_triton as _tt
                    mx2 = _tt.blockmax(S, nf * TC, ch_t)          # (m, nf * nb)
                else:
                    mx2 = S[:, :nf * TC].reshape(m, nf * nb, ch_t).amax(2)
                mx = mx2.view(m, nf, nb)
                tau = kth_largest(mx, k)                        # (m, nf): k distinct real columns >= tau
                cut = _cuts(m2b, tau, sdt)
                ts = tick("cut", ts)
                over = ((mx >= cut[:, :, None]).sum(2) > blk_max).any(1)
                if bool(over.any()):
                    good &= ~over
                    cut[over] = float("inf")
                pb = mx >= cut[:, :, None]                       # blocks reaching their tile's cut
                fb = torch.nonzero(pb.view(-1)).flatten()        # flat (row, tile, block), ascending
                del pb
                W = S.shape[1]                                   # chunk width: a multiple of ch_t (NP % 4096 == 0)
                V2 = S.view(m, W // ch_t, ch_t).view(-1, ch_t)   # every block of the chunk, row-major
                cutf = cut.reshape(-1)
                step = max(1, SUB_BYTES // (2 * ch_t))
                rs, tts, cs = [], [], []
                for g0 in range(0, len(fb), step):
                    f = fb[g0:g0 + step]
                    gr, rem = f // (nf * nb), f % (nf * nb)
                    gt = rem // nb
                    hr, hc = torch.nonzero(V2[gr * (W // ch_t) + rem] >= cutf[gr * nf + gt][:, None], as_tuple=True)
                    rs.append(gr[hr]); tts.append(gt[hr]); cs.append((rem[hr] % nb) * ch_t + hc)
                del V2, fb
                e = torch.zeros(0, dtype=torch.long, device=dev)
                rr = torch.cat(rs) if rs else e
                tl_ = torch.cat(tts) if rs else e
                cc = torch.cat(cs) if rs else e
                del rs, tts, cs, mx, mx2
                ts = tick("select", ts)
                ts = _lists_ranked(sh, qb, Xh, k, nT, rr, tl_, cc, list(range(t0, t0 + nf)), OK, OV, KP1, good,
                                   cnt_, tick, ts)
                del rr, tl_, cc
            elif nf:
                V = S[:, :nf * TC].view(m, nf, nb, ch_t)
                mx = V.amax(3)                                  # (m, nf, nb)
                tau = kth_largest(mx, k)                        # (m, nf): k distinct real columns >= tau
                cut = _cuts(m2b, tau, sdt)
                ts = tick("cut", ts)
                hb = mx >= cut[:, :, None].to(mx.dtype)
                over = (hb.sum(2) > blk_max).any(1)
                if bool(over.any()):
                    good &= ~over
                    hb &= ~over[:, None, None]
                br, bt, bb = torch.nonzero(hb, as_tuple=True)    # (row, tile, block) ascending
                del hb
                step = max(1, SUB_BYTES // (2 * ch_t))
                rs, ts_, cs = [], [], []
                for g0 in range(0, len(br), step):
                    gr, gt, gb = br[g0:g0 + step], bt[g0:g0 + step], bb[g0:g0 + step]
                    sub = V[gr, gt, gb]                         # (g, ch_t)
                    hr, hc = torch.nonzero(sub >= cut[gr, gt][:, None], as_tuple=True)
                    rs.append(gr[hr]); ts_.append(gt[hr]); cs.append(gb[hr] * ch_t + hc)
                del mx, V
                e = torch.zeros(0, dtype=torch.long, device=dev)
                parts.append((torch.cat(rs) if rs else e, torch.cat(ts_) if rs else e, torch.cat(cs) if rs else e,
                              list(range(t0, t0 + nf))))
                ts = tick("select", ts)
            for tt in range(t0 + nf, t1):                       # the ragged last tile (w < TC columns)
                a0 = (tt - t0) * TC
                w = N - tt * TC
                St = S[:, a0:a0 + w]
                nfull = w // ch_t
                if nfull >= k:                                   # k-th largest maximum of the full blocks
                    tau = kth_largest(St[:, :nfull * ch_t].view(m, nfull, ch_t).amax(2), k)
                elif w >= k:                                     # k-th largest single score
                    tau = kth_largest(St, k)
                else:                                            # fewer than k columns: all are candidates
                    tau = torch.full((m,), float("-inf"), device=dev)
                cut = _cuts(m2b, tau, sdt)
                ts = tick("cut", ts)
                hit = St >= cut[:, None]
                over = hit.sum(1) > blk_max * max(ch_t, 1)
                if bool(over.any()):
                    good &= ~over
                    hit &= ~over[:, None]
                rr, cc = torch.nonzero(hit, as_tuple=True)
                parts.append((rr, torch.full_like(rr, tt - t0), cc, [tt]))
                ts = tick("select", ts)
            del S
            for rr, tl, cc, tiles_here in parts:
                cnt_["cand"] += len(rr)
                tg = tl + t0                                     # global tile
                s = canon(sh, chain(qb, sh.X32, rr, cc + tg * TC, Xh))
                ts = tick("chain", ts)
                # sort per (row, tile) by score desc (any order of equal scores; TDTR_PROOF.md Lemma 5)
                gid = rr * nT + tg
                key = (gid.to(torch.int64) << 32) | sortable_desc(s)
                o = torch.sort(key, stable=STABLE_SORT).indices
                gid, cc, s = gid[o], cc[o], s[o]
                cntg = torch.bincount(gid, minlength=m * nT)
                first = torch.cumsum(cntg, 0) - cntg
                rank = torch.arange(len(gid), device=dev) - first[gid]
                gr, gt = gid // nT, gid % nT
                # every (row, tile) of this part must have min(k, w_t) candidates (certified cut); else not here
                tiles_here = torch.tensor(tiles_here, dtype=torch.long, device=dev)
                wt = torch.clamp(N - tiles_here * TC, max=TC)
                need = torch.clamp(wt, max=k)
                cnt_rt = cntg.view(m, nT)[:, tiles_here]
                short = (cnt_rt < need[None, :]).any(1)
                good &= ~short
                kk = rank < k
                OK[gr[kk], gt[kk] * k + rank[kk]] = s[kk]
                OV[gr[kk], gt[kk] * k + rank[kk]] = cc[kk]
                k1 = rank == k
                KP1[gr[k1], gt[k1]] = s[k1]
                ts = tick("lists", ts)
        # T_r, flags
        ts = time.perf_counter()
        L = OK.view(m, nT, k)
        Tr = torch.topk(OK, k, dim=1).values[:, -1]
        good &= Tr > -FLT_MAX
        eq = ((L[:, :, 1:] == L[:, :, :-1]) & (L[:, :, 1:] >= Tr[:, None, None])).any(2) if k > 1 else \
            torch.zeros((m, nT), dtype=torch.bool, device=dev)
        eq |= (L[:, :, -1] == KP1) & (KP1 >= Tr[:, None])
        eq &= good[:, None]
        # row-level tie (statistics / mode choice): equal scores among the row's top k + 1
        top = torch.topk(torch.cat([OK, KP1.clamp(min=-FLT_MAX)], 1), min(k + 1, nT * k + nT), dim=1).values
        cnt_["tie_rows"] += int(((top[:, 1:] == top[:, :-1]).any(1) & good).sum())
        del top
        ts = tick("flags", ts)
        # flagged (row, tile): FAISS's own tile list
        if VEC_FLAGS:                                   # every flagged pair at once (no per-tile host loop)
            _flagged_vec(sh, qb, eq, OK, OV, good, k, TC, N, nT, nfull_tiles, cnt_, free_)
            ts = tick("faiss_tiles", ts)
        else:                                           # v8 code, unchanged
            # flagged (row, tile): FAISS's own tile list
            fl_t = torch.nonzero(eq.any(0)).flatten().tolist()
            cnt_["flag"] += int(eq.sum()); cnt_["flag_rows"] += int(eq.any(1).sum())
            meth = tile_method(sh, k, int(eq.sum()) / max(1, len(fl_t)))
            fj, fr, ej, er = [], [], [], []
            for tt in fl_t:
                rows_t = torch.nonzero(eq[:, tt]).flatten()
                if min(TC, N - tt * TC) < k:                          # FAISS's list of a tile narrower than k: not used
                    cnt_["rej_narrow"] += int(good[rows_t].sum())
                    good[rows_t] = False
                    continue
                if meth == "emu" and tt < nfull_tiles:
                    ej.append((tt, qb[rows_t])); er.append(rows_t)
                else:
                    fj.append((tt, qb[rows_t])); fr.append(rows_t)
            res = faiss_tiles(sh, fj, k)
            tru = [None] * len(res)
            if ej:
                with _SETTINGS._EMU_LOCK:
                    r2, t2 = emu_tiles(sh, ej, k)
                res += r2; tru += t2
            cnt_["calls"] += len(fj); cnt_["emu_pairs"] += sum(len(r) for r in er)
            for (tt, _), rows_t, (Dt, It), tr_ in zip(fj + ej, fr + er, res, tru):
                same = (Dt == OK[rows_t, tt * k:(tt + 1) * k]).all(1)   # the keys (comparison-equal) must agree
                cnt_["rej_keys"] += int((~same & good[rows_t]).sum())
                if tr_ is not None:
                    cnt_["rej_emu"] += int((same & ~tr_ & good[rows_t]).sum())
                    same &= tr_
                good[rows_t[~same]] = False
                OK[rows_t, tt * k:(tt + 1) * k] = Dt
                OV[rows_t, tt * k:(tt + 1) * k] = It
            ts = tick("faiss_tiles", ts)
        Db, Ib = pair_pass(sh, OK, OV, k, TC, nT, qb)
        D[r0:r1], I[r0:r1] = Db, Ib
        ok[r0:r1] = good
        tick("pair", ts)
        del OK, OV, KP1, L, eq
    # sub-batches of R rows (every row is answered independently: the split changes no output bit); out of memory
    # in a sub-batch: release the cache, halve R and retry it (R never grows again in this call)
    r0, n_oom, n_left = 0, 0, 0
    while r0 < B:
        r1 = min(B, r0 + R)
        try:
            sub(r0, r1)
        except Exception as e:  # noqa: BLE001
            if not _is_oom(e):
                raise
            n_oom += 1
            if dev.type == "cuda":
                torch.cuda.empty_cache()
                T.free_reset(dev)
            if r1 - r0 > SUB_ROWS_MIN:
                R = max(SUB_ROWS_MIN, (r1 - r0) // 2)
                continue
            ok[r0:r1] = False                               # this sub-batch is left to the caller
            n_left += r1 - r0
        r0 = r1
    stt.update(cand=cnt_["cand"], cand_per_row=cnt_["cand"] / B, flagged_rowtiles=cnt_["flag"],
               flagged_rows=cnt_["flag_rows"], faiss_tile_calls=cnt_["calls"], tie_rows=cnt_["tie_rows"],
               emu_tile_pairs=cnt_["emu_pairs"], rej_narrow=cnt_["rej_narrow"], rej_keys=cnt_["rej_keys"],
               rej_emu=cnt_["rej_emu"],
               not_ok=int((~ok).sum()), time=tm, wall=time.perf_counter() - t_all, sub_rows=R, oom_retries=n_oom,
               oom_rows_left=n_left, rowtiles=B * nT)
    if st is not None:
        for kx, v in (("tdtr_rows", B), ("tdtr_cand", cnt_["cand"]), ("tdtr_flagged_rowtiles", cnt_["flag"]),
                      ("tdtr_flagged_rows", cnt_["flag_rows"]), ("tdtr_faiss_tile_calls", cnt_["calls"]),
                      ("tdtr_emu_tile_pairs", cnt_["emu_pairs"]), ("tdtr_rej_narrow", cnt_["rej_narrow"]),
                      ("tdtr_rej_keys", cnt_["rej_keys"]), ("tdtr_rej_emu", cnt_["rej_emu"]),
                      ("tdtr_not_ok", stt["not_ok"]), ("tdtr_tie_rows", cnt_["tie_rows"]),
                      ("tdtr_oom_retries", n_oom), ("tdtr_oom_rows_left", n_left), ("tdtr_rowtiles_total", B * nT)):
            st[kx] = st.get(kx, 0) + v
        for kx, v in tm.items():
            st["tdtr_" + kx] = st.get("tdtr_" + kx, 0.0) + v
    return D, I, ok, stt


def pair_pass(sh, OK, OV, k, TC, nT, qb):
    """FAISS's pair pass over the per-tile lists: incrementIndex (OV in place) + BlockSelectPair (libtieemu, built
    from the verbatim FAISS 1.8.0 selection headers, exact keys)"""
    te = _tieemu_lib()
    m = len(OK)
    dev = OK.device
    Db = torch.empty((m, k), dtype=torch.float32, device=dev)
    Ib = torch.empty((m, k), dtype=torch.int64, device=dev)
    E = torch.zeros(m, dtype=torch.float32, device=dev)
    cnt = torch.zeros((m, 8), dtype=torch.int32, device=dev)
    stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    rc = te.tie_increment(_p(OV), m, nT * k, k, TC, stream)
    if rc != 0:
        raise RuntimeError(f"tie_increment: CUDA error {rc}")
    rc = te.tie_pair(0, _p(OK), _p(OV), nT * k, nT * k, _p(Db), _p(Ib), k, k, m, _p(qb), _p(sh.X32), _p(E), _p(cnt),
                     qb.shape[1], 1.0, None, 0, None, 0, 0, stream)
    if rc != 0:
        raise RuntimeError(f"tie_pair: CUDA error {rc}")
    return Db, Ib


_TE = None


def _tieemu_lib():
    """libtieemu (FAISS 1.8's BlockSelectPair + incrementIndex, verbatim headers)"""
    global _TE
    if _TE is None:
        mod = _SETTINGS._load_tieemu_for_tdtr()
        _TE = mod.lib()
    return _TE
