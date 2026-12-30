"""FAISS's answer (compatibility order) of an index split over ranks by column tiles, in ONE scan.

FAISS's call over nT column tiles is (1) BlockSelect per tile -> K slots per tile, sorted; (2) blockSelectPair over the
nT K slots. This module computes (2) from the few slots that can change its state (docs in CHANGES_r15.md):

  Lemma P (prefix cut). M = K + 32 (TQ - 1). A slot whose key is < b, where b <= the M-th largest key among the slots
    its warp read in EARLIER steps (a step = 128 consecutive slots), is never inserted: -FLT_MAX there changes nothing.
  Lemma S (sampled bound). From sources that each publish every st-th value of a sorted key list, the n-th largest
    published value (n st >= M) has at least M keys >= it in the union.
  Lemma B (compaction). A step whose 128 keys are all -FLT_MAX changes nothing; the live steps may be packed in order.
  Theorem F (flags). Identifiers matter only where equal keys >= s* (the final K-th key) meet inside one tile list; the
    keys of the pair pass do not depend on identifiers, so s* is known before any flagged list is built.

Every rank scans its tiles in growing segments: the first by the per-tile K-th cut, the later ones by the row bound b,
which uses the slots of all earlier tiles (ranks before it and its own earlier segments) known at that moment.
"""
import ctypes
import math
import time

import torch
import triton
import triton.language as tl

from . import tdtr as _tdtr
from . import bounds as _bounds
from . import _fused as _fk
from .core import cut_down, norm64_up

FLT_MAX = 3.4028234663852886e38
NINF = float("-inf")
K_MAX = 1024               # buckets with 128 threads per block (4 warps); larger k: not answered here
ROWS_MAX = {1: 10240, 500: 4096}                   # rows per batch, from this k on
ROWS_MIN = 64
MX_BYTES = 1 << 32         # block-maximum matrix of one column chunk
LIST_MX_BYTES = 1 << 30    # the same for list mode (K-th largest over each tile)
PAIR_BYTES = 3 << 30       # compact pair-pass input of one launch
TILE_BYTES = 3 << 29       # whole-tile exact keys of one launch (flagged pairs)
CHAIN_MS = 0.12            # one whole tile (262,144 x 512) by the FMA chain, per row (DataComp)
BFKNN_MS = 0.6             # fixed cost of one bfKnn call on a tile
WORKSPACE = True           # keep the memory of a call (its measured peak) for the next one, see _ws_take / _ws_keep
PAIRS_MAX = 1 << 27        # candidate pairs of one launch; above it: the per-tile cut, then one tile per launch
BATCH_CUT = 4              # a batch whose candidates pass the budget on some rank is repeated with rows / BATCH_CUT
SAMPLES = 32               # published order statistics per (row, warp)
SEG_GROW = 2
THR_SUB = {1: 256, 100: 128, 1000: 128}      # block width of the threshold scan from this k on
SPARSE_GR = {1: 16, 100: 32}                       # rows of one work item of the sparse pass, from this k on
CHECK = True


class Unavailable(RuntimeError):
    """this module cannot answer the call; the caller uses the engine's other builders"""


def thread_q(k):
    """NumThreadQ of FAISS 1.8.0's runBlockSelectPair bucket of k"""
    for kk, tq in ((1, 1), (32, 2), (64, 3), (128, 3), (256, 4), (512, 8), (1024, 8)):
        if k <= kk:
            return tq
    raise Unavailable(f"k = {k} > {K_MAX}")


def warp_rank(k):
    """M of Lemma P"""
    return 1 if k == 1 else k + 32 * (thread_q(k) - 1)


def _warp_min(k, start, tiles):
    """keys the poorest warp reads in the complete steps before the end of `tiles` full lists that begin at slot start"""
    a, e = start, (start + tiles * k) // 128 * 128
    if e <= a:
        return 0
    return min(sum(max(0, min(e, s * 128 + 32 * q + 32) - max(a, s * 128 + 32 * q)) for s in {a // 128}) +
               32 * (e // 128 - a // 128 - 1) for q in range(4))


def segments(tiles, k):
    """local tile boundaries of the segments (the same list on every rank, clipped to its own tile count). The first one is
    the shortest after which every rank's own sample gives every warp M keys (so the next segment has a bound)"""
    nt_max = max(b - a for a, b in tiles)
    M = warp_rank(k)
    s0 = 2
    if k > 1:
        for t0, t1 in tiles:
            while s0 < nt_max and _warp_min(k, t0 * k, s0) < M:
                s0 += 1
    b = [0, min(s0, nt_max)]
    while b[-1] < nt_max:
        nx = b[-1] * SEG_GROW
        b.append(nt_max if nx * 1.34 >= nt_max else nx)
    return b


def _from(table, k):
    """the entry of the largest key <= k"""
    return table[max(x for x in table if x <= k)]


# Workspace. The driver serves about 4 GiB per call in 1 ms, but 12 GiB take 40 to 280 ms and 24 GiB 350 ms (
#), and torch's cache does not survive a caller's empty_cache(). So the memory of a call is kept as one tensor
# between calls, like the temporary memory of FAISS's StandardGpuResources. During a call the tensor is freed to torch's
# allocator, which serves the call from that block. ws_release() returns it.
_WS, _WS_NEED = {}, {}


def _ws_bytes(dev):
    t = _WS.get(torch.device(dev).index or 0)
    return t.numel() if t is not None else 0


def _ws_take(dev):
    if _WS.pop(torch.device(dev).index or 0, None) is not None:
        torch.cuda.reset_peak_memory_stats(dev)        # the peak of the call itself, without the block it reuses


def _ws_keep(dev, peak, free):
    i = torch.device(dev).index or 0
    if not WORKSPACE:
        return
    _WS_NEED[i] = max(_WS_NEED.get(i, 0), int(peak * 1.2))
    _WS.pop(i, None)
    try:
        _WS[i] = torch.empty(min(_WS_NEED[i], int(free) // 2), dtype=torch.uint8, device=dev)
    except torch.OutOfMemoryError:
        pass


def ws_release():
    """free the workspaces of all devices (and forget their sizes)"""
    _WS.clear()
    _WS_NEED.clear()


class _Overfull(RuntimeError):
    """the candidates of a batch exceed the budget on some rank (raised on every rank at the same point)"""


class SoloComm:
    rank, W = 0, 1

    def allgather(self, t):
        return [t]

    def alltoallv(self, parts):
        return parts

    def sum(self, v):
        return v

    def min(self, v):
        return v


# ------------------------------------------------------------------------------------------------ score back ends
class IPBackend:
    """inner product on one _Shard: fused fp16 scan (fp32 accumulators, bound E_thr), exact keys by the FMA chain"""

    def __init__(self, T, sh, q32):
        self.T, self.sh, self.dev = T, sh, sh.dev
        self.N, self.TC = sh.N, sh.tile_cols
        why = None
        if not (sh.prec == "fp16" and sh.fma_ok and sh.col_tail_ok and sh.tdtr_ok and sh.Xlp is not None):
            why = "shard not verified for TDTR"
        elif T.BOUND != "aposteriori" or T.MARGIN is not None:
            why = "non-default bound setting"
        elif sh._topk_kernel() != "fused":
            why = "fused kernels not available"
        elif not sh.height_ok(len(q32)):
            why = "partial query tile of this height is not verified"
        else:
            qn = norm64_up(q32)
            if bool((~torch.isfinite(qn) | (qn * sh.xmax > 3.0e4) | (q32.abs().amax(1) > 6.0e4)).any()):
                why = "non-finite or out-of-range rows"
        self.why = why
        if why:
            return
        self.q32 = q32.contiguous()
        self.qlp, _, dq = T.quantize(self.q32, sh.prec, sh.DP)
        self.m = T.MARGIN_MULT * _bounds.combine(dq, qn, sh.dxmax, sh.xmax, sh.d, sh.prec, "fp32", cut="directed")
        self.Xh = sh.Xlp if sh.lowp_exact else getattr(sh, "Xex16", None)
        self.buf = getattr(sh, "_pl_buf", None)
        if self.buf is None:
            self.buf = sh._pl_buf = _fk.SparseBuf(sh.dev)
            sh._pl_cb = _fk.CutBuf(sh.dev)
        self.cb = sh._pl_cb

    def batch(self, a, b):
        self.a = a
        self.cb.ensure(1 << 22)
        self.q, self.qb, self.mb = self.qlp[a:b].contiguous(), self.q32[a:b].contiguous(), self.m[a:b]

    def _x(self, c0, w):
        return self.sh.xsrc[c0:c0 + -(-w // 256) * 256]

    def blockmax(self, c0, w, BN):
        X = self._x(c0, w)
        if self.sh._fa_plain_on():                   # GPUs without TMA (Ampere): the plain pass A, probed at these widths
            return _fk.block_max_plain(self.q, X, w, BN)
        if _fk.FA_IMPL == "tma" and _fk.tma_ok(self.q, X, BN) and (BN == 256 or _fk.xs_ok(self.q.shape[1], BN)):
            return _fk.block_max_tma(self.q, X, w, BN)
        if _fk.FA_IMPL == "tma" and BN < 256 and _fk.tma_ok(self.q, X, 256):    # maxima of 256 / BN sub-blocks per tile
            NS = 256 // BN
            return _fk.block_max_tma(self.q, X, w, 256, NS=NS)[:, :-(-w // BN)].contiguous()
        return _fk.block_max(self.q, X, w, BN)

    def cut_kth(self, tau):                       # K distinct columns have a scan score >= tau
        return cut_down(tau, 2 * (self.mb if tau.dim() == 1 else self.mb[:, None].expand_as(tau)))

    def cut_key(self, b):                         # key >= b  =>  scan score >= b - E
        return cut_down(b, self.mb)

    def pairs(self, c0, w, BN, thr, MX):
        """(row, column in the chunk, exact key) of every pair with scan score >= thr[row]"""
        r, bl, _ = _fk.extract(MX, thr, self.cb)
        r, c = self._sparse(self._x(c0, w), w, thr, r, bl, BN)
        return r, c, self.keys(r, c + c0)

    def _sparse(self, X, w, thr, hr, hb, BN):
        """_fused.sparse_pairs (same kernel) with _work_items and the limit PAIRS_MAX"""
        q, buf = self.q, self.buf
        M, D = q.shape
        if not len(hr):
            e = torch.zeros(0, dtype=torch.long, device=self.dev)
            return e, e
        PR, WJ, WS, WC = _work_items(hr, hb, M, self.gr)
        buf.ensure(min(max(1 << 20, 16 * len(hr)), PAIRS_MAX))
        while True:
            buf.cnt.zero_()
            _fk._fb_sparse[(len(WS),)](q, X, thr, PR, WJ, WS, WC, buf.R, buf.C, buf.cnt, w, buf.cap, 1.0, X.stride(0),
                                       X.shape[1], D=D, BK=_fk._bk(D), XF32=X.dtype == torch.float32, KMASK=X.shape[1] < D,
                                       SCALE1=True, BN=BN, GR=self.gr)
            n = int(buf.cnt.item())
            if n < 0 or n > PAIRS_MAX:
                raise _fk.FusedOverflow(f"{n} candidate pairs")
            if n <= buf.cap:
                return buf.R[:n].long(), buf.C[:n].long()
            buf.cap = 0
            buf.R = buf.C = None
            buf.ensure(int(n * 1.25) + 1024)

    def keys(self, r, c):
        return _tdtr.canon(self.sh, _tdtr.chain(self.qb, self.sh.X32, r, c, self.Xh))

    def tile_keys(self, rows, tiles, w):
        """exact keys of whole tiles: rows (global row numbers), tiles (local), all of width w -> (P, w)"""
        P = len(rows)
        r = torch.arange(P, device=self.dev, dtype=torch.int32).repeat_interleave(w)
        c = (tiles.to(torch.int32)[:, None] * self.TC + torch.arange(w, device=self.dev, dtype=torch.int32)).reshape(-1)
        s = _tdtr.chain(self.q32[rows].contiguous(), self.sh.X32, r, c, self.Xh)
        return _tdtr.canon(self.sh, s).view(P, w)

    def tile_lists(self, rows, tiles, w, k):
        """FAISS's own list of each (row, tile) pair (tiles ascending): bfKnn on the tile for tiles with many rows
        (r14's faiss_tiles, padded to a verified height), the FMA chain over the whole tile + blockSelect for the rest"""
        P = len(rows)
        D = torch.empty((P, k), dtype=torch.float32, device=self.dev)
        I = torch.empty((P, k), dtype=torch.int64, device=self.dev)
        ut, uc = torch.unique_consecutive(tiles, return_counts=True)
        lim = BFKNN_MS / (CHAIN_MS * self.sh.d / 512 * w / 262144)
        jobs, at, small, o = [], [], [], 0
        for t, n in zip(ut.tolist(), uc.tolist()):
            if n > lim and w >= k:
                jobs.append((t, self.q32[rows[o:o + n]])); at.append((o, n))
            else:
                small.append(torch.arange(o, o + n, device=self.dev))
            o += n
        for (o, n), (Dt, It) in zip(at, _tdtr.faiss_tiles(self.sh, jobs, k)):
            D[o:o + n], I[o:o + n] = _tdtr.canon(self.sh, Dt), It
        if small:
            i = torch.cat(small)
            D[i], I[i] = select_tile(self.q32[rows[i]].contiguous(), self.tile_keys(rows[i], tiles[i], w), k)
        return D, I

    flip_ids = False

    @staticmethod
    def finish(D):
        return D

    def close(self):
        """drop everything that a call may have placed inside the workspace"""
        self.q = self.qb = self.mb = None
        self.buf.R = self.buf.C = None
        self.cb.R = self.cb.B = self.cb.V = None


@triton.jit
def _int8_submin_tma(qd, xd, QN, XN, OUT, M, N, NB, NUM_SMS: tl.constexpr, DP: tl.constexpr, BN: tl.constexpr,
                     BM: tl.constexpr, BK: tl.constexpr, NS: tl.constexpr):
    """canonical._int8_blockmin_tma with the minima of NS sub-blocks of every BN-column tile (integer arithmetic)"""
    start = tl.program_id(0)
    nm = tl.cdiv(M, BM)
    nt = nm * NB
    nk = tl.cdiv(DP, BK)
    here = nt // NUM_SMS
    if start < nt % NUM_SMS:
        here += 1
    tile = start - NUM_SMS
    ki = -1
    pm = 0
    pn = 0
    acc = tl.zeros((BM, BN), tl.int32)
    for _ in range(0, nk * here):
        ki = tl.where(ki == nk - 1, 0, ki + 1)
        if ki == 0:
            tile += NUM_SMS
            pm = tile % nm
            pn = tile // nm
        a = tl._experimental_descriptor_load(qd, [pm * BM, ki * BK], [BM, BK], tl.int8)
        b = tl._experimental_descriptor_load(xd, [pn * BN, ki * BK], [BN, BK], tl.int8)
        acc = tl.dot(a, b.T, acc, out_dtype=tl.int32)
        if ki == nk - 1:
            rm = pm * BM + tl.arange(0, BM)
            rn = pn * BN + tl.arange(0, BN)
            qn = tl.load(QN + rm, mask=rm < M, other=0)
            xn = tl.load(XN + rn, mask=rn < N, other=0)
            dist = qn[:, None] + xn[None, :] - 2 * acc
            dist = tl.where(rn[None, :] < N, dist, 2147483647)
            sb = tl.arange(0, BN) // (BN // NS)
            for s_ in tl.static_range(NS):
                ms = tl.min(tl.where(sb[None, :] == s_, dist, 2147483647), axis=1)
                tl.store(OUT + rm.to(tl.int64) * (NB * NS) + pn * NS + s_, ms.to(tl.float32), mask=rm < M)
            acc = tl.zeros((BM, BN), tl.int32)


class L2Backend:
    """squared L2, integer data in [0, 255]: the canonical path's INT8 kernels give the exact distance, which is also
    FAISS's fp32 value (il2.d_conditions). key = -distance"""

    def __init__(self, T, ix, sh, q32):
        from . import canonical as _c
        from . import il2
        self.c, self.dev = _c, sh.dev
        self.N, self.TC = sh.N, sh.tile_cols
        self.why = None
        cn = ix._canonical() if callable(getattr(ix, "_canonical", None)) else None
        if not il2.eligible_data(sh.d) or not bool(il2.int_rows(q32).all()):
            self.why = "not integer-valued L2 data of an accepted dimension"
        elif cn is not None and not cn.ready:
            cn._build()
        if self.why is None and (cn is None or getattr(cn, "Xi", None) is None):
            self.why = "no INT8 copy"
        if self.why:
            return
        self.cn = cn
        self.q32 = q32
        qi = torch.zeros((len(q32), cn.DP), dtype=torch.int8, device=self.dev)
        qi[:, :sh.d] = (q32.to(torch.int16) - 128).to(torch.int8)
        qq = qi.to(torch.int32)
        self.qi, self.qn = qi, (qq * qq).sum(1).to(torch.int32).contiguous()

    def batch(self, a, b):
        self.a = a
        self.cn.cutbuf.ensure(1 << 20)
        self.q, self.qnb = self.qi[a:b].contiguous(), self.qn[a:b].contiguous()

    def blockmax(self, c0, w, BN):
        cn, c = self.cn, self.c
        m, nb = len(self.q), -(-w // BN)
        if cn.tma and BN < c.INT8_BN:
            from triton.tools.experimental_descriptor import create_2d_tma_descriptor
            nt, NS = -(-w // c.INT8_BN), c.INT8_BN // BN
            qd = create_2d_tma_descriptor(self.q.data_ptr(), m, cn.DP, 128, 128, 1)
            xd = create_2d_tma_descriptor(cn.Xi[c0:c0 + w].data_ptr(), w, cn.DP, c.INT8_BN, 128, 1)
            nsm = torch.cuda.get_device_properties(self.dev).multi_processor_count
            out = torch.empty((m, nt * NS), dtype=torch.float32, device=self.dev)
            _int8_submin_tma[(min(nsm, -(-m // 128) * nt),)](
                qd, xd, self.qnb, cn.xnorm[c0:c0 + w], out, m, w, nt, NUM_SMS=nsm, DP=cn.DP, BN=c.INT8_BN, BM=128, BK=128,
                NS=NS, num_warps=8, num_stages=2)
            return out[:, :nb].neg_().contiguous()
        X, xn = cn.Xi[c0:c0 + w], cn.xnorm[c0:c0 + w]
        out = torch.empty((m, nb), dtype=torch.float32, device=self.dev)
        if cn.tma and BN == c.INT8_BN:
            from triton.tools.experimental_descriptor import create_2d_tma_descriptor
            qd = create_2d_tma_descriptor(self.q.data_ptr(), m, cn.DP, 128, 128, 1)
            xd = create_2d_tma_descriptor(X.data_ptr(), w, cn.DP, BN, 128, 1)
            nsm = torch.cuda.get_device_properties(self.dev).multi_processor_count
            c._int8_blockmin_tma[(min(nsm, -(-m // 128) * nb),)](
                qd, xd, self.qnb, xn, out, m, w, nb, NUM_SMS=nsm, DP=cn.DP, BN=BN, BM=128, BK=128, num_warps=8, num_stages=2)
        else:
            c._int8_blockmin[(-(-m // 64) * nb,)](self.q, X, self.qnb, xn, out, m, w, nb, DP=cn.DP, BN=BN, BM=64,
                                                  BK=128 if cn.DP % 128 == 0 else 32, num_warps=4, num_stages=3)
        return out.neg_()

    def cut_kth(self, tau):
        return tau.float()

    def cut_key(self, b):
        return b.float()

    def pairs(self, c0, w, BN, thr, MX):
        cn, c = self.cn, self.c
        r, bl, _ = cn.fk.extract(MX, thr.contiguous(), cn.cutbuf)
        if not len(r):
            e = torch.zeros(0, dtype=torch.long, device=self.dev)
            return e, e, torch.zeros(0, dtype=torch.float32, device=self.dev)
        pr, wj, ws, wc = _work_items(r, bl, len(self.q), 16)
        cn._ensure(min(c.INT8_MAX_PAIRS, max(1 << 20, 4 * len(r))))
        lim = (-thr).contiguous()
        while True:
            cn.counter.zero_()
            c._int8_sparse[(len(ws),)](self.q, cn.Xi[c0:c0 + w], self.qnb, cn.xnorm[c0:c0 + w], lim, pr, wj, ws, wc,
                                       cn.R, cn.C, cn.S, cn.counter, w, cn.cap, DP=cn.DP, BN=BN,
                                       BK=128 if cn.DP % 128 == 0 else 32, GR=16, num_warps=4, num_stages=3)
            n = int(cn.counter.item())
            if n < 0 or n > min(PAIRS_MAX, c.INT8_MAX_PAIRS):
                raise _fk.FusedOverflow(f"{n} candidate pairs")
            if n <= cn.cap:
                break
            cn._ensure(min(c.INT8_MAX_PAIRS, int(n * 1.25) + 1024))
        return cn.R[:n].long(), cn.C[:n].long(), cn.S[:n].to(torch.float32).neg_()

    def tile_keys(self, rows, tiles, w):
        cn, P = self.cn, len(rows)
        out = torch.empty((P, w), dtype=torch.float32, device=self.dev)
        ut, uc = torch.unique_consecutive(tiles, return_counts=True)
        o = 0
        for t, n in zip(ut.tolist(), uc.tolist()):
            rr = rows[o:o + n]
            np_ = max(32, -(-n // 8) * 8)
            qs = torch.zeros((np_, cn.DP), dtype=torch.int8, device=self.dev)
            qs[:n] = self.qi[rr]
            wp = w // 8 * 8                           # _int_mm needs a multiple of 8 columns
            c0 = t * self.TC
            S = torch.empty((n, w), dtype=torch.int32, device=self.dev)
            S[:, :wp] = torch._int_mm(qs, cn.Xi[c0:c0 + wp].t())[:n]
            if wp < w:
                S[:, wp:] = (self.qi[rr].to(torch.int32)[:, None, :] * cn.Xi[c0 + wp:c0 + w].to(torch.int32)[None]).sum(2)
            out[o:o + n] = 2 * S - self.qn[rr][:, None] - cn.xnorm[c0:c0 + w].to(torch.int32)[None]
            o += n
        return out

    def tile_lists(self, rows, tiles, w, k):
        K_ = self.tile_keys(rows, tiles, w)
        if k == 1:                                 # l2SelectMin1: the lexicographic minimum of (distance, column)
            D = K_.amax(1, keepdim=True)
            return D, (K_ == D).to(torch.int32).argmax(1, keepdim=True)
        return select_tile(self.q32[rows].contiguous(), K_, k)

    flip_ids = True            # K = 1: the warp reduction is Min<Pair> on (distance, id) = Max<Pair> on (-distance, -id)

    @staticmethod
    def finish(D):
        return D.neg_()

    def close(self):
        cn = self.cn
        self.q = self.qnb = None
        cn.R = cn.C = cn.S = None
        cn.cutbuf.R = cn.cutbuf.B = cn.cutbuf.V = None


# ------------------------------------------------------------------------------------------------ FAISS's kernels
def _p(t):
    return ctypes.c_void_p(t.data_ptr()) if t is not None else ctypes.c_void_p(0)


def _stream(dev):
    return ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)


def select_tile(q32, keys, k):
    """FAISS 1.8.0's blockSelect (libtieemu, emu = 0: FAISS's own add path) on exact keys (P x w)"""
    P, w = keys.shape
    dev = keys.device
    D = torch.empty((P, k), dtype=torch.float32, device=dev)
    I = torch.empty((P, k), dtype=torch.int64, device=dev)
    E = torch.zeros(P, dtype=torch.float32, device=dev)
    cnt = torch.zeros((P, 8), dtype=torch.int32, device=dev)
    rc = _tdtr._tieemu_lib().tie_tile(0, _p(keys), keys.stride(0), w, 0, None, _p(D), _p(I), k, k, P, _p(q32), None, _p(E),
                                      None, 0, _p(cnt), q32.shape[1], 1.0, 0, None, 0, None, 0, 0, 0, None, None, 0, None,
                                      0, _stream(dev))
    if rc != 0:
        raise RuntimeError(f"tie_tile: CUDA error {rc}")
    return D, I


def compact_pair(rl, slot, key, gid, m, k, nT, patch=None, flip=False):
    """Lemma B: blockSelectPair over the live 128-slot steps of every row. rl: row (0 .. m-1), slot = tile * k + position,
    gid int64. patch = (rl, slot, key, gid): identifiers written over the same slots (keys must agree)"""
    dev = key.device
    Stot = nT * k
    nbf, Lt = Stot // 128, Stot % 128
    bl = slot >> 7
    live = torch.zeros((m, nbf + 1), dtype=torch.bool, device=dev)
    live[rl, bl] = True
    live[:, nbf] = False
    idx = torch.cumsum(live, 1, dtype=torch.int32)
    L = max(1, int(idx[:, -1].max())) if nbf else 0
    ncomp = L * 128 + Lt

    def place(r_, s_):
        b_ = s_ >> 7
        return torch.where(b_ == nbf, L * 128, (idx[r_, b_].long() - 1) * 128) + (s_ & 127)
    OK = torch.full((m, ncomp), -FLT_MAX, dtype=torch.float32, device=dev)
    OV = torch.full((m, ncomp), -1, dtype=torch.int64, device=dev)
    p = place(rl, slot)
    OK[rl, p] = key
    OV[rl, p] = gid
    nbad = 0
    if patch is not None and len(patch[0]):
        pr, ps, pk, pg = patch
        pp = place(pr, ps)
        nbad = int((OK[pr, pp] != pk).sum())
        OV[pr, pp] = pg
    if flip:
        OV.neg_()
    D = torch.empty((m, k), dtype=torch.float32, device=dev)
    I = torch.empty((m, k), dtype=torch.int64, device=dev)
    E = torch.zeros(m, dtype=torch.float32, device=dev)
    cnt = torch.zeros((m, 8), dtype=torch.int32, device=dev)
    rc = _tdtr._tieemu_lib().tie_pair(0, _p(OK), _p(OV), ncomp, ncomp, _p(D), _p(I), k, k, m, _p(E), _p(E), _p(E), _p(cnt),
                                      4, 1.0, None, 0, None, 0, 0, _stream(dev))
    if rc != 0:
        raise RuntimeError(f"tie_pair: CUDA error {rc}")
    if flip:
        I.neg_()
    return D, I, nbad, ncomp


# ------------------------------------------------------------------------------------------------ one scan
def _sort_key(gid, key):
    return (gid << 32) | _tdtr.sortable_desc(key)


def _counts(sorted_ids, n):
    """bincount of an ascending int64 list with values in [0, n), and the first position of every value"""
    e = torch.searchsorted(sorted_ids, torch.arange(n + 1, device=sorted_ids.device))
    return e[1:] - e[:-1], e[:-1]


def _work_items(hr, hb, M, gr):
    """_fused.work_items with a 32-bit sort key where it fits: hit (row, block) pairs -> items of <= gr rows of one block"""
    nb = int(hb.max()) + 1
    if nb * M < 1 << 31:
        ks, _ = torch.sort(hb.to(torch.int32) * M + hr.to(torch.int32))
        hb, hr = (ks // M).long(), ks % M
    else:
        o = torch.argsort(hb.long() * M + hr)
        hr, hb = hr[o], hb[o].long()
    cnt, start = _counts(hb, nb)
    pos = torch.arange(len(hb), device=hb.device) - start[hb]
    WS = torch.nonzero(pos % gr == 0).flatten()
    j = hb[WS]
    WC = torch.clamp(cnt[j] - pos[WS], max=gr)
    return tuple(x.to(torch.int32).contiguous() for x in (hr, j, WS, WC))


def _samples(rows, slot, key, m, k, M, st, S, slot_end):
    """published order statistics (m, 4, S) of one segment: every st-th largest key per (row, warp), over the slots of
    complete steps only (slot < slot_end rounded down to 128)"""
    dev = key.device
    out = torch.full((m * 4, S), NINF, dtype=torch.float32, device=dev)
    if k > 1:
        e = slot < (slot_end // 128) * 128
        rows, slot, key = rows[e], slot[e], key[e]
    if len(key):
        rw = rows * 4 + ((slot & 127) >> 5)
        o = torch.sort(_sort_key(rw, key)).indices
        ks = key[o]
        cnt, first = _counts(rw[o], m * 4)
        pos = torch.arange(1, S + 1, device=dev) * st - 1
        ok = pos[None] < cnt[:, None]
        out = torch.where(ok, ks[(first[:, None] + pos[None]).clamp(max=len(ks) - 1)], out)
    return out.view(m, 4, S)


def _bound(src, S, k):
    """Lemma S on a list of sources -> b (m,), -inf where a warp has read too few keys"""
    if not src:
        return None
    a = torch.cat(src, 2)
    if k == 1:
        return a.amax((1, 2))
    return torch.topk(a, S, dim=2).values[:, :, -1].amin(1)


def search(be, k, comm, tiles, nT, free, tm=None, rows_batch=None):
    """_search; a call whose candidates pass the memory budget is repeated with fewer rows per batch"""
    cut = 0
    dev = be.dev
    na = torch.cuda.memory_stats(dev).get("num_device_alloc", 0)
    free += _ws_bytes(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    base = torch.cuda.memory_allocated(dev) - _ws_bytes(dev)                # held by the caller (index, FAISS objects)
    while True:
        try:
            out = _search(be, k, comm, tiles, nT, free, tm, rows_batch)
            be.close()
            peak = torch.cuda.max_memory_allocated(dev) - base
            _ws_keep(dev, peak, free)
            out[3].update(batch_cuts=cut, driver_allocs=torch.cuda.memory_stats(dev).get("num_device_alloc", 0) - na,
                          peak=peak, workspace=_ws_bytes(dev))
            return out
        except _Overfull as e:
            if e.args[0] <= ROWS_MIN:
                raise Unavailable("too many live slots for the memory at the smallest batch") from None
            rows_batch = max(ROWS_MIN, e.args[0] // BATCH_CUT)
            cut += 1


def _search(be, k, comm, tiles, nT, free, tm=None, rows_batch=None):
    """tiles: (first, end) global tile of every rank. Every rank passes the same rows (be.q32). Returns
    (rows, D, I, stats): the rows this rank owns with FAISS's keys and global identifiers."""
    dev, W, g = be.dev, comm.W, comm.rank
    tm = {} if tm is None else tm
    st_ = {"cand": 0, "kept": 0, "sent": 0, "flag": 0, "flag_rows": 0, "batches": 0, "pair_cols": 0, "bad": 0}

    def tick(n, t0):
        if tm.get("sync"):
            torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        tm[n] = tm.get(n, 0.0) + t1 - t0
        return t1
    if comm.min(int(be.why is None and k <= K_MAX)) == 0:
        raise Unavailable(be.why or "another rank cannot run it")
    TC, N = be.TC, be.N
    t0g, t1g = tiles[g]
    nt = t1g - t0g
    seg = segments(tiles, k)
    M = warp_rank(k)
    st = 1 if M <= 64 else M // SAMPLES
    S = -(-M // st)
    nq = len(be.q32)
    if rows_batch is None:
        NBc = min(TC * nt, N) // 256
        per = 8 * k * 40 + 4 * M * 4 * 40 + 2 * W * len(seg) * 4 * S * 4 + min(NBc, 1 << 17) * 4
        rows_batch = int(min(_from(ROWS_MAX, k), max(ROWS_MIN, free * 0.4 // per)))
    R = int(comm.min(rows_batch))
    BNf = _from(THR_SUB, k)
    be.gr = _from(SPARSE_GR, k)
    ch = 256
    while ch > 16 and (TC // ch) < 4 * k:
        ch //= 2
    # the rows this rank owns (every batch is split evenly over the ranks) and the outputs: before the workspace is opened
    span = [(a, min(nq, a + R)) for a in range(0, nq, R)]
    rows = torch.cat([torch.arange(a + (b - a) * g // W, a + (b - a) * (g + 1) // W, device=dev) for a, b in span])
    mo = len(rows)
    D = torch.empty((mo, k), dtype=torch.float32, device=dev)
    I = torch.empty((mo, k), dtype=torch.int64, device=dev)
    _ws_take(dev)
    held, eqs, own_rows = [], [], []
    seg_max = int(max(1 << 26, min(1 << 28, free * 0.3 // 70)))       # candidates of one segment (sort: ~70 bytes each)
    all_max = int(max(1 << 28, free * 0.5 // 24))                     # kept entries of one batch
    for a in range(0, nq, R):
        b = min(nq, a + R)
        m = b - a
        st_["batches"] += 1
        be.batch(a, b)
        over = False
        src = [[] for _ in range(W)]               # published samples of every rank, in segment order
        mine = []
        for j in range(len(seg) - 1):
            s0, s1 = min(seg[j], nt), min(seg[j + 1], nt)
            ts = time.perf_counter()
            bd = None if j == 0 else _bound([x for h in (range(W) if k == 1 else range(g)) for x in src[h]] +
                                            ([] if k == 1 else src[g]), S, k)
            rs, tls, cs, ks = [], [], [], []
            dense = bd is None or bool((bd == NINF).any())
            t, most, live = s0, max(1, PAIRS_MAX // (2 * m * k)), 0       # most: tiles per launch in list mode
            while t < s1 and not over:
                if dense:                          # per-tile K-th cut (TDTR's certificate), never below the row bound
                    c0, BN = t * TC, ch
                    nft = max(0, min(s1, N // TC, t + most) - t)       # full tiles left in this segment
                    if nft:                        # several full tiles in one launch; one cut per (row, tile)
                        nft = max(1, min(nft, LIST_MX_BYTES // (4 * m * (TC // BN))))
                        w, nbt = nft * TC, TC // BN
                        MX = be.blockmax(c0, w, BN).view(m, nft, nbt)
                        tau = torch.topk(MX, k, dim=2).values[:, :, -1] if k > 1 else MX.amax(2)
                        thr = be.cut_kth(tau)
                        if bd is not None:
                            thr = torch.maximum(thr, be.cut_key(bd)[:, None])
                        MX.masked_fill_(MX < thr[:, :, None], NINF)       # blocks below their tile's cut
                        MX = MX.view(m, -1)
                        thr = thr.amin(1)          # every pair with a scan score >= its tile's cut is in a kept block
                        t2 = t + nft
                    else:                          # the ragged last tile
                        w = N - c0
                        while BN > 16 and w // BN < k:
                            BN //= 2
                        MX = be.blockmax(c0, w, BN)
                        nfull = w // BN
                        if nfull >= k:
                            thr = be.cut_kth(torch.topk(MX[:, :nfull], k, dim=1).values[:, -1])
                        else:
                            thr = torch.full((m,), -FLT_MAX, dtype=torch.float32, device=dev)
                        if bd is not None:
                            thr = torch.maximum(thr, be.cut_key(bd))
                        t2 = t + 1
                else:
                    ntc = max(1, min(s1 - t, MX_BYTES // (4 * m * (TC // BNf))))
                    t2 = t + ntc
                    c0, w, BN = t * TC, min(t2 * TC, N) - t * TC, BNf
                    MX = be.blockmax(c0, w, BN)
                    thr = be.cut_key(bd)
                if tm.get("sync"):
                    torch.cuda.synchronize(dev)
                    tm["_mx_dense" if dense else "_mx_thr"] = tm.get("_mx_dense" if dense else "_mx_thr", 0.0) + time.perf_counter() - ts - tm.pop("_in", 0.0)
                    t9 = time.perf_counter()
                try:
                    r, c, key = be.pairs(c0, w, BN, thr.contiguous(), MX)
                except _fk.FusedOverflow:
                    del MX
                    st_["split"] = st_.get("split", 0) + 1
                    if not dense:                  # weak row bound: from here on each tile's own K-th cut as well
                        dense = True
                    elif t2 - t > 1:
                        most = 1
                    else:                          # no cut separates this tile
                        over = True
                    continue
                if tm.get("sync"):
                    torch.cuda.synchronize(dev)
                    tm["_pairs"] = tm.get("_pairs", 0.0) + time.perf_counter() - t9
                    tm["_in"] = time.perf_counter() - ts
                del MX
                st_["cand"] += len(r)
                if bd is not None:
                    e = key >= bd[r]
                    r, c, key = r[e], c[e], key[e]
                live += len(r)
                if live > seg_max or live + sum(len(x[1]) for x in mine) > all_max:
                    over = True
                rs.append(r); tls.append(t + c // TC); cs.append((c % TC).to(torch.int32)); ks.append(key)
                t = t2
            ts = tick("scan", ts)
            tm.pop("_in", None)
            nts = s1 - s0
            if over:
                rs = []
            if rs:
                r, tl, c, key = torch.cat(rs), torch.cat(tls), torch.cat(cs), torch.cat(ks)
                del rs, tls, cs, ks
                gid = r * nts + (tl - s0)
                o = torch.sort(_sort_key(gid, key)).indices
                gid, r, tl, c, key = gid[o], r[o], tl[o], c[o], key[o]
                del o
                cnt, first = _counts(gid, m * nts)
                if CHECK and bd is None:
                    need = torch.clamp(N - torch.arange(s0, s1, device=dev) * TC, max=min(TC, k)).clamp(max=k)
                    st_["bad"] += int((cnt.view(m, nts) < need[None]).sum())
                rank = torch.arange(len(gid), device=dev) - first[gid]
                # equal neighbours among the first k + 1 of a list: record its largest tied key (Theorem F)
                eq = torch.zeros(len(gid), dtype=torch.bool, device=dev)
                eq[1:] = (gid[1:] == gid[:-1]) & (key[1:] == key[:-1]) & (rank[1:] <= k)
                ei = torch.nonzero(eq).flatten()
                if len(ei):
                    eg = gid[ei]
                    f = torch.ones(len(ei), dtype=torch.bool, device=dev)
                    f[1:] = eg[1:] != eg[:-1]
                    ei = ei[f]
                    eqs.append((r[ei] + a, tl[ei], key[ei]))
                e = rank < k
                r, tl, c, key, rank = r[e], tl[e], c[e], key[e], rank[e]
                slot = (tl + t0g) * k + rank
                mine.append((j, r, slot, key, c))
                st_["kept"] += len(r)
                ts = tick("lists", ts)
            else:
                z = torch.zeros(0, dtype=torch.long, device=dev)
                r, slot, key = z, z, torch.zeros(0, dtype=torch.float32, device=dev)
            if W > 1 or j < len(seg) - 2:
                sm = _samples(r, slot, key, m, k, M, st, S, (t0g + s1) * k)
                ts = tick("samples", ts)
                torch.cuda.synchronize(dev)
                ts = tick("samples", ts)
                for h, x in enumerate(comm.allgather(sm)):
                    src[h].append(x)
                ts = tick("bound_wait", ts)
        if comm.min(-int(over)) < 0:
            raise _Overfull(R)
        # final filter with everything known, then the exchange (rows of the batch split evenly over the ranks)
        ts = time.perf_counter()
        parts = [[] for _ in range(W)]
        ob = [m * h // W for h in range(W + 1)]
        for j, r, slot, key, c in mine:
            pre = [x for h in (range(W) if k == 1 else range(g)) for x in src[h]] + ([] if k == 1 else src[g][:j])
            bd = _bound(pre, S, k) if pre else None
            if bd is not None:
                e = key >= bd[r]
                r, slot, key, c = r[e], slot[e], key[e], c[e]
            cut = torch.searchsorted(r, torch.tensor(ob, device=dev)).tolist()
            pk = torch.stack([r.to(torch.int32), slot.to(torch.int32), key.view(torch.int32), c])
            for h in range(W):
                parts[h].append(pk[:, cut[h]:cut[h + 1]])
        del mine, src
        e4 = torch.zeros((4, 0), dtype=torch.int32, device=dev)
        send = [torch.cat(x, 1) if x else e4 for x in parts]
        del parts
        st_["sent"] += sum(x.shape[1] for x in send)
        torch.cuda.synchronize(dev)
        ts = tick("pack", ts)
        got = comm.alltoallv(send)
        del send
        got = torch.cat(got, 1)
        n0 = sum(len(x) for x in own_rows)
        got[0] -= ob[g] - n0                       # row -> position among this rank's rows
        held.append(got)
        own_rows.append(torch.arange(a + ob[g], a + ob[g + 1], device=dev))
        ts = tick("wire", ts)
    assert mo == sum(len(x) for x in own_rows)
    ent = held
    ts = time.perf_counter()
    tstart = torch.cumsum(torch.tensor([0] + [len(x) for x in own_rows]), 0).tolist()

    def pair_rows(touch=None, patch=None):
        for i, ex in enumerate(ent):
            lo, hi = tstart[i], tstart[i + 1]
            if hi == lo:
                continue
            step = hi - lo
            sel = None
            if touch is not None:
                sel = lo + torch.nonzero(touch[lo:hi]).flatten()
                if not len(sel):
                    continue
                step = len(sel)
            cntr = torch.bincount(ex[0] - lo, minlength=hi - lo)
            est = max(1, int(cntr.max()))
            step = max(1, min(step, PAIR_BYTES // (12 * min(nT * k + 128, est * 24 + 4096))))
            allr = sel if sel is not None else torch.arange(lo, hi, device=dev)
            for u in range(0, len(allr), step):
                rr = allr[u:u + step]
                mp = torch.full((mo,), -1, dtype=torch.long, device=dev)
                mp[rr] = torch.arange(len(rr), device=dev)
                rl = mp[ex[0].long()]
                e = rl >= 0
                full = bool(e.all())
                x = ex if full else ex[:, e]
                rl = rl if full else rl[e]
                slot = x[1].long()
                pt = None
                if patch is not None:
                    pl = mp[patch[0].long()]
                    pe = pl >= 0
                    ps = patch[1][pe].long()
                    pt = (pl[pe], ps, patch[2][pe].view(torch.float32), ps // k * TC + patch[3][pe].long())
                Dc, Ic, nb, nc = compact_pair(rl, slot, x[2].contiguous().view(torch.float32), slot // k * TC + x[3].long(),
                                              len(rr), k, nT, pt, flip=k == 1 and be.flip_ids)
                D[rr], I[rr] = Dc, Ic
                st_["bad"] += nb
                st_["pair_cols"] = max(st_["pair_cols"], nc)
    pair_rows()
    ts = tick("pair", ts)
    # Theorem F: the exact global K-th key, then FAISS's own list for the (row, tile) pairs tied at or above it
    mxo = int(-comm.min(-mo))
    buf = torch.full((2, mxo), -1.0, dtype=torch.float64, device=dev)
    buf[0, :mo], buf[1, :mo] = rows.double(), D[:, k - 1].double()
    torch.cuda.synchronize(dev)
    ts = tick("pair", ts)
    sstar = torch.empty(nq, dtype=torch.float32, device=dev)
    owner = torch.empty(nq, dtype=torch.long, device=dev)
    posn = torch.empty(nq, dtype=torch.long, device=dev)
    for h, x in enumerate(comm.allgather(buf)):
        ok = x[0] >= 0
        rh = x[0][ok].long()
        sstar[rh] = x[1][ok].float()
        owner[rh] = h
        posn[rh] = torch.arange(len(rh), device=dev)
    ts = tick("sstar_wait", ts)
    out = torch.zeros((4, 0), dtype=torch.int32, device=dev)
    own = torch.zeros(0, dtype=torch.long, device=dev)
    if eqs:
        fr, ft, fk = (torch.cat([x[i] for x in eqs]) for i in range(3))
        e = fk >= sstar[fr]
        fr, ft = fr[e], ft[e]
        st_["flag"] = len(fr)
        if len(fr):
            o = torch.argsort(ft * nq + fr)
            fr, ft = fr[o], ft[o]
            pk = []
            lastw = N - (nt - 1) * TC
            nl = int((ft == nt - 1).sum()) if lastw < TC else 0
            for x0, x1, w in ((0, len(fr) - nl, TC), (len(fr) - nl, len(fr), lastw)):
                cap = max(1, TILE_BYTES // (w * 12))
                for u in range(x0, x1, cap):
                    r_, t_ = fr[u:min(x1, u + cap)], ft[u:min(x1, u + cap)]
                    Dt, It = be.tile_lists(r_, t_, w, k)
                    pr, pi = torch.nonzero((Dt >= sstar[r_][:, None]) & (It >= 0), as_tuple=True)
                    pk.append(torch.stack([r_[pr], (t_[pr] + t0g) * k + pi, Dt[pr, pi].contiguous().view(torch.int32).long(),
                                           It[pr, pi]]).to(torch.int32))
            out = torch.cat(pk, 1)
            own = owner[out[0].long()]
    torch.cuda.synchronize(dev)
    ts = tick("flags", ts)
    nfl = comm.sum(st_["flag"])
    if nfl:
        got = torch.cat(comm.alltoallv([out[:, own == h] for h in range(W)]), 1)
        ts = tick("flag_wire", ts)
        if got.shape[1]:
            got[0] = posn[got[0].long()].to(torch.int32)
            touch = torch.zeros(mo, dtype=torch.bool, device=dev)
            touch[got[0].long()] = True
            st_["flag_rows"] = int(touch.sum())
            pair_rows(touch, got)
        torch.cuda.synchronize(dev)
        ts = tick("pair2", ts)
    st_["bad"] = comm.sum(st_["bad"])
    if st_["bad"]:
        raise Unavailable(f"{st_['bad']} certificate checks did not hold")
    st_.update(rows_batch=R, segments=seg, M=M)
    return rows, be.finish(D), I, st_


from ._tlock import serialise as _serialise  # noqa: E402  (one launch lock for every Triton kernel, see _tlock.py)
_serialise(globals())
