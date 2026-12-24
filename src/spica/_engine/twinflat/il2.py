"""AnchorK v2: FAISS's tile lists for integer L2 without FAISS's per-tile k-selection.

Data class: every index and query value an integer in [0, 255] and 2 d 255^2 < 2^24 (BIGANN: d = 128). Then every
FAISS key and every partial sum is an integer below 2^24 (paper, "Integer L2"), FAISS's per-tile list keys are the exact
integers g_j = |x_j|^2 - 2 q.x_j, and its tile-list values are D_j = max(0, g_j + |q|^2) = |q - x_j|^2 (exact).

Exact keys from int8 tensor cores (int32 accumulation, exact):
    x8 = x - 128, q8 = q - 128;  q.x = S + 128 sum(q8) + 128 sum(x8) + 128^2 d,  S = q8.x8
    2 q.x - |x|^2 = 2 S + colc[x] + rowc[q],   colc = 256 sum(x8) - |x|^2,   rowc = 256 sum(q8) + 2 128^2 d
    D = |q|^2 - (2 S + colc + rowc)
Per (row, tile): the BW-column block maxima of 2 S + colc; the K + 1 largest blocks hold the tile's K + 1 largest
values (each selected block holds a value >= the (K+1)-th block maximum b, so the (K+1)-th largest value is >= b, and
every value > b lies in a block with maximum > b, all of which are selected); torch.topk over their columns gives the
tile's K + 1 smallest D in ascending order. These are the KEYS of FAISS's BlockSelect list of the tile (Theorem tdtr:
L'_t). Columns at slots of equal keys may differ from FAISS's; the flag rule (paper Section 3, TDTR_PROOF.md Lemma 2)
finds every (row, tile) where that can reach the output, and those take FAISS's own list (bfKnn on that tile).
FAISS's pair pass (libtieemu_l2: incrementIndex + BlockSelectPair, verbatim FAISS 1.8.0 headers) then merges.

No fp16 scan, no certified cut and no fp32 re-score: the int8 GEMM is exact. Nothing here changes any margin.
"""
import torch

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _blockmax(S, colc, M, w, nb, s_row, m_row, BW: tl.constexpr, NBP: tl.constexpr):
        r = tl.program_id(0).to(tl.int64)
        b0 = tl.program_id(1) * NBP
        bi = b0 + tl.arange(0, NBP)
        cj = bi[:, None] * BW + tl.arange(0, BW)[None, :]
        ok = cj < w
        s = tl.load(S + r * s_row + cj, mask=ok, other=0)
        c = tl.load(colc + cj, mask=ok, other=0)
        v = tl.where(ok, 2 * s + c, -(1 << 30))
        mx = tl.max(v, axis=1)
        tl.store(M + r * m_row + bi, mx.to(tl.float32), mask=bi < nb)

    @triton.jit
    def _gather_blocks(S, colc, B, C, w, nsel, s_row, b_row, c_row, BW: tl.constexpr, NBP: tl.constexpr):
        r = tl.program_id(0).to(tl.int64)
        j = tl.program_id(1) * NBP + tl.arange(0, NBP)
        jm = j < nsel
        b = tl.load(B + r * b_row + j, mask=jm, other=0).to(tl.int64)
        cj = b[:, None] * BW + tl.arange(0, BW)[None, :]
        ok = (cj < w) & jm[:, None]
        s = tl.load(S + r * s_row + cj, mask=ok, other=0)
        c = tl.load(colc + cj, mask=ok, other=0)
        v = tl.where(ok, (2 * s + c).to(tl.float32), -3.0e38)
        o = j[:, None] * BW + tl.arange(0, BW)[None, :]
        tl.store(C + r * c_row + o, v, mask=jm[:, None])
    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False

BW = 16                    # block width of the per-tile block maxima
ELEMS_PER_PROG = 1024      # columns per Triton program


D_MAX = 128                # largest dimension of the exact int8 path
COORD_ABS_MAX = 65280      # max |2 (q-128)(x-128) + 256 (x-128) - x^2| per coordinate, and of rowc's share


def d_conditions(d):
    """the three conditions on d, by name, and the paper's stated limit:
    int_mm_shape        d % 8 == 0 (cuBLASLt's int8 GEMM shape rule)
    faiss_partial_sums  every partial sum of FAISS's fp32 distance is an integer below 2^24: 2 d 255^2 < 2^24 (d <= 129)
    fp32_conversions    2 S + colc, rowc and the keys converted to fp32 here are below 2^24: 65280 d < 2^24 (d <= 257)
    d_max               d <= 128"""
    return {"int_mm_shape": d % 8 == 0, "faiss_partial_sums": 2 * d * 255 * 255 < (1 << 24),
            "fp32_conversions": COORD_ABS_MAX * d < (1 << 24), "d_max": d <= D_MAX}


def eligible_data(d):
    return all(d_conditions(d).values())      # same set of d as before (d % 8 == 0 and d <= 128); now stated


def int_range_ok(x):
    """every value an integer in [0, 255] (and finite)"""
    if not len(x):
        return True
    return bool(torch.equal(x, x.round())) and float(x.min()) >= 0 and float(x.max()) <= 255


def int_range_ok_chunked(X, step=1 << 22):
    """int_range_ok over row chunks (no full-size temporaries)"""
    return all(int_range_ok(X[a:a + step]) for a in range(0, len(X), step))


def int_rows(q32):
    """per row: all values integers in [0, 255]"""
    return ((q32 == q32.round()) & (q32 >= 0) & (q32 <= 255)).all(1)


class IntL2Tiles:
    """int8 copy (x - 128) and the column constants of one shard. Built only when the whole shard is integer L2."""

    def __init__(self, X32, tile_cols, bw=None):
        self.TC = int(tile_cols)
        self.N, self.d = X32.shape
        self.dev = X32.device
        self.BW = int(bw or BW)
        N8 = -(-self.N // 8) * 8
        self.X8 = torch.zeros((N8, self.d), dtype=torch.int8, device=self.dev)
        self.colc = torch.zeros(N8, dtype=torch.int32, device=self.dev)
        step = 1 << 22
        for c0 in range(0, self.N, step):
            xc = X32[c0:c0 + step]
            xi = xc.to(torch.int32)
            self.X8[c0:c0 + len(xc)] = (xi - 128).to(torch.int8)
            self.colc[c0:c0 + len(xc)] = 256 * (xi - 128).sum(1) - (xi * xi).sum(1)

    def nbytes(self):
        return self.X8.numel() + self.colc.numel() * 4

    def tile_ok(self, t, k):
        w = min(self.N, (t + 1) * self.TC) - t * self.TC
        return w >= self.BW * (k + 1)

    def prep(self, q32):
        """q32: (m, d) integer rows in [0, 255] -> (q8 padded, rowc int32, qn int32)"""
        m = len(q32)
        mp = max(32, -(-m // 8) * 8)
        qi = q32.to(torch.int32)
        q8 = torch.zeros((mp, self.d), dtype=torch.int8, device=self.dev)
        q8[:m] = (qi - 128).to(torch.int8)
        rowc = 256 * (qi - 128).sum(1) + 2 * 128 * 128 * self.d
        qn = (qi * qi).sum(1)
        return q8, rowc.to(torch.int32), qn.to(torch.int32)

    def tile_lists(self, t, q8, m, rowc, qn, k, prof=None, xc=None):
        """tile t: D (m, k + 1) fp32 ascending (exact) and tile-relative ids (m, k + 1) int64
        (r2: xc = an XCheck that samples this call's int8 product against ref_dot_i64, or None)"""
        BW = self.BW
        c0 = t * self.TC
        c1 = min(self.N, c0 + self.TC)
        w = c1 - c0
        wp = -(-w // 8) * 8
        S = torch._int_mm(q8, self.X8[c0:c0 + wp].t())          # (mp, wp) int32, exact
        if xc is not None:
            xc.gemm(self, S, q8, c0, w, m)
        _pt(prof, "gemm")
        cc = self.colc[c0:c0 + wp]
        nb = -(-w // BW)
        nbp = max(1, ELEMS_PER_PROG // BW)
        M = torch.empty((m, nb), dtype=torch.float32, device=self.dev)
        _blockmax[(m, -(-nb // nbp))](S, cc, M, w, nb, S.stride(0), M.stride(0), BW=BW, NBP=nbp)
        _pt(prof, "blockmax")
        nsel = k + 1
        bid = torch.topk(M, nsel, dim=1, largest=True, sorted=False).indices.contiguous()
        del M
        _pt(prof, "topk_blocks")
        C = torch.empty((m, nsel * BW), dtype=torch.float32, device=self.dev)
        _gather_blocks[(m, -(-nsel // nbp))](S, cc, bid, C, w, nsel, S.stride(0), bid.stride(0), C.stride(0),
                                             BW=BW, NBP=nbp)
        del S
        _pt(prof, "gather")
        v, p = torch.topk(C, nsel, dim=1, largest=True, sorted=True)
        del C
        D = (qn.view(-1, 1) - (v.to(torch.int32) + rowc.view(-1, 1))).to(torch.float32)   # exact, ascending
        ids = torch.gather(bid.to(torch.int64), 1, p // BW) * BW + p % BW
        _pt(prof, "topk_final")
        return D, ids


    def tile_keys(self, t, q8, rows, rowc, out, xc=None):
        """FAISS's exact keys g = |x|^2 - 2 q.x of rows `rows` of q8 against every column of tile t, into out
        (len(rows) x w fp32) (r2: xc as in tile_lists)"""
        c0 = t * self.TC
        w = min(self.N, c0 + self.TC) - c0
        wp = -(-w // 8) * 8
        n = len(rows)
        np_ = max(32, -(-n // 8) * 8)
        qs = q8[rows] if n == np_ else torch.cat([q8[rows], torch.zeros((np_ - n, self.d), dtype=torch.int8,
                                                                         device=self.dev)])
        S = torch._int_mm(qs, self.X8[c0:c0 + wp].t())[:n, :w]
        if xc is not None:
            xc.gemm(self, S, qs, c0, w, n)
        torch.add(S, S, out=S)
        S += self.colc[c0:c0 + w].view(1, -1)
        S += rowc[rows].view(-1, 1)
        torch.neg(S, out=S)
        out.copy_(S)                      # exact: |g| < 2^24
        return w

    def select_pairs(self, pr, pt, q32, q8, rowc, qn, k, lib, chunk_bytes=2 << 30, xc=None):
        """FAISS's own list of each (row pr[i], tile pt[i]) pair (pairs sorted by tile, then row): the exact keys of
        the pair's whole tile, then FAISS 1.8.0's l2SelectMinK selection (BlockSelect, Dir = false, k bucket as FAISS,
        libtieemu_l2 tie2_tile with emu = 0: FAISS's add() unchanged) on them. Returns D (P x k) ascending
        (= g + |q|^2, exact) and tile-relative ids (P x k)."""
        import ctypes
        P = len(pr)
        dev = self.dev
        Dout = torch.empty((P, k), dtype=torch.float32, device=dev)
        Iout = torch.empty((P, k), dtype=torch.int64, device=dev)
        if P == 0:
            return Dout, Iout
        p = lambda t_: ctypes.c_void_p(t_.data_ptr()) if t_ is not None else ctypes.c_void_p(0)  # noqa: E731
        ut, uc = torch.unique_consecutive(pt, return_counts=True)
        segs, o = [], 0
        for t, c in zip(ut.tolist(), uc.tolist()):
            segs.append((t, o, c)); o += c
        cap = max(1, chunk_bytes // (self.TC * 4))
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        # launches: consecutive pairs of equal tile width, at most cap pairs each
        launches, cur, curw = [], [], None
        for t, s0, c in segs:
            w = min(self.N, (t + 1) * self.TC) - t * self.TC
            a0 = s0
            while a0 < s0 + c:
                if cur and (curw != w or sum(x[2] for x in cur) >= cap):
                    launches.append((curw, cur)); cur = []
                room = cap - sum(x[2] for x in cur)
                n = min(room, s0 + c - a0)
                cur.append((t, a0, n)); curw = w; a0 += n
        if cur:
            launches.append((curw, cur))
        qrow = q32[pr].contiguous()
        for w, parts in launches:
            n_all = sum(x[2] for x in parts)
            a_first = parts[0][1]
            G = torch.empty((n_all, w), dtype=torch.float32, device=dev)
            o = 0
            for t, a0, n in parts:
                self.tile_keys(t, q8, pr[a0:a0 + n], rowc, G[o:o + n],
                               xc=xc if (xc is not None and xc.take_keys()) else None); o += n
            E = torch.zeros(n_all, dtype=torch.float32, device=dev)
            cnt = torch.zeros((n_all, 8), dtype=torch.int32, device=dev)
            Qs = qrow[a_first:a_first + n_all]
            rc = lib.tie2_tile(0, p(G), G.stride(0), w, 0, p(Dout[a_first:]), p(Iout[a_first:]), k, k, n_all,
                               p(Qs), None, p(E), None, 0, p(cnt), self.d, 1.0, 0, None, 0, None, None, 0, stream)
            if rc != 0:
                raise RuntimeError(f"tie2_tile: CUDA error {rc}")
            del G
        Dout += qn[pr].to(torch.float32).view(-1, 1)          # exact integers; FAISS's clamp never acts (D >= 0)
        return Dout, Iout


def _pt(prof, name):
    if prof is None:
        return
    import time
    torch.cuda.synchronize()
    now = time.perf_counter()
    if "_t" in prof:
        prof[name] = prof.get(name, 0.0) + now - prof["_t"]
    prof["_t"] = now


def flags_l2(OK, KP1, k, nT):
    """L2 flag rule on ascending lists: s = the row's k-th smallest key over all lists; (row, tile) flagged when two
    adjacent slots hold equal keys <= s, or the tile's k-th key equals its (k+1)-th and is <= s. Returns (eq (m, nT)
    bool, s (m,))."""
    m = len(OK)
    s = torch.topk(OK, k, dim=1, largest=False).values[:, -1]
    L = OK.view(m, nT, k)
    eq = ((L[:, :, 1:] == L[:, :, :-1]) & (L[:, :, 1:] <= s[:, None, None])).any(2) if k > 1 else \
        torch.zeros((m, nT), dtype=torch.bool, device=OK.device)
    eq |= (L[:, :, -1] == KP1) & (KP1 <= s[:, None])
    return eq, s


# ── r2 (PROOF_DELTA gaps 2): the exact-integer-GEMM axiom (X8) checked against an independent ──────
# computation. Everything below is new in and sits after the Triton kernels (their starting lines, which
# enter Triton's cache key, are unchanged).
#
# ref_dot_i64 is the reference: elementwise int64 products and an int64 sum per (row, column). No BLAS, no cuBLASLt,
# no torch._int_mm, no floating point. |a b| <= 2^14 and d <= 128 give |sum| <= 2^21, so int64 cannot overflow.

def ref_dot_i64(A8, B8, chunk_elems=1 << 22):
    """A8 (m x d), B8 (n x d), integer tensors -> (m x n) int64 = A8 B8^T, by elementwise int64 arithmetic.
    Temporaries of at most ~chunk_elems int64 elements at a time (plus one column block)."""
    A = A8.to(torch.int64)
    m, d = A.shape
    n = B8.shape[0]
    out = torch.empty((m, n), dtype=torch.int64, device=A8.device)
    step = max(1, int(chunk_elems) // max(1, m * d))
    for c0 in range(0, n, step):
        out[:, c0:c0 + step] = (A[:, None, :] * B8[c0:c0 + step].to(torch.int64)[None, :, :]).sum(2)
    return out


def ref_sqdist_i64(q, x):
    """q (r x d), x (r x k x d), integer-valued tensors (any dtype) -> (r x k) int64 = |q - x|^2, elementwise int64"""
    df = q.to(torch.int64)[:, None, :] - x.to(torch.int64)
    return (df * df).sum(2)


def adversarial_rows(d, device=None, lo=-128, hi=127):
    """(10 x d) int8 rows at the extremes of the shifted range [lo, hi] over the full d: all lo, all hi, the two
    alternations, half / half both ways, a single extreme element at each end, all -1, all 0. With themselves as
    columns the products reach d lo^2 = 2^21 (d = 128), d lo hi and every sign pattern of the int32 accumulator."""
    r = torch.zeros((10, d), dtype=torch.int8, device=device)
    r[0] = lo
    r[1] = hi
    r[2, 0::2] = hi; r[2, 1::2] = lo
    r[3, 0::2] = lo; r[3, 1::2] = hi
    r[4, :d // 2] = lo; r[4, d // 2:] = hi
    r[5, :d // 2] = hi; r[5, d // 2:] = lo
    r[6, 0] = lo
    r[7, d - 1] = hi
    r[8] = -1
    return r


def _strided(n, want):
    """about `want` positions of range(n), ends included, as a python list (no device work)"""
    if n <= want:
        return list(range(n))
    st = n / float(want - 1)
    return sorted({min(n - 1, int(i * st)) for i in range(want - 1)} | {n - 1})


def gemm_selftest(IL, q8_real=None, rows=32, tiles=None, sample_cols=2048, sample_rows=8, int_mm=None):
    """First-use probe of axiom X8 at the shapes a call uses: for each tile in `tiles` (default: the first tile =
    the full tile width, and the last = the ragged width) one product int_mm(A, B^T) of exactly the call's shape
    (rows x padded tile width x d), where
      A = `rows` rows: adversarial_rows(d) first, then real query rows (q8_real, cycled), zero rows if none;
      B = a CLONE of the tile's int8 rows with adversarial_rows(d) planted at its first, middle and last columns
          (IL.X8 itself is never written).
    Compared bit for bit with ref_dot_i64 on: every adversarial row and `sample_rows` real rows x (every planted
    column + `sample_cols` strided real columns). Returns {"ok": bool, "entries": compared, "bad": mismatches,
    "shapes": [...]}; never raises on a mismatch. int_mm: the product under test (default torch._int_mm)."""
    mm = int_mm or torch._int_mm
    d, dev = IL.d, IL.dev
    adv = adversarial_rows(d, dev)
    na = len(adv)
    rows = max(32, -(-int(rows) // 8) * 8)
    A = torch.zeros((rows, d), dtype=torch.int8, device=dev)
    A[:na] = adv
    nreal = 0
    if q8_real is not None and len(q8_real):
        nreal = min(rows - na, len(q8_real))
        A[na:na + nreal] = q8_real[:nreal]
    rsel = list(range(na)) + [na + i for i in _strided(nreal, sample_rows)]
    nT = -(-IL.N // IL.TC)
    tiles = [0, nT - 1] if tiles is None else list(tiles)
    out = {"ok": True, "entries": 0, "bad": 0, "shapes": [], "rows": rows, "real_rows": nreal}
    seen = set()
    for t in tiles:
        c0 = t * IL.TC
        w = min(IL.N, c0 + IL.TC) - c0
        wp = -(-w // 8) * 8
        if (rows, wp) in seen or w < 3 * na:
            continue
        seen.add((rows, wp))
        B = IL.X8[c0:c0 + wp].clone()
        plant = [0, (w - na) // 2, w - na]
        for p0 in plant:
            B[p0:p0 + na] = adv
        S = mm(A, B.t())
        csel = sorted({c for p0 in plant for c in range(p0, p0 + na)} | set(_strided(w, sample_cols)))
        ri = torch.tensor(rsel, dtype=torch.int64, device=dev)
        ci = torch.tensor(csel, dtype=torch.int64, device=dev)
        ref = ref_dot_i64(A[ri], B[ci])
        got = S[ri][:, ci].to(torch.int64)
        nbad = int((got != ref).sum())
        out["entries"] += ref.numel()
        out["bad"] += nbad
        out["shapes"].append({"tile": t, "rows": rows, "cols": wp, "d": d, "entries": ref.numel(), "bad": nbad,
                              "max_abs": int(ref.abs().max())})
        del S, B, ref, got
    out["ok"] = out["bad"] == 0 and out["entries"] > 0
    return out


class XCheck:
    """Per-call sample check of X8 on the int8 products the call itself made (no extra GEMM): a few rows x a few
    strided columns of S = torch._int_mm(A8, X8[tile]^T), compared with ref_dot_i64, and the returned distances of a
    few rows recomputed from the fp32 index rows (ref_sqdist_i64). The verdict stays on the device (self.bad) until
    the caller's own host sync reads it. Small launches: about 8 per checked product, about 15 for the outputs.
      rows, cols   sample size per product (default 4 x 256: 131,072 int64 products at d = 128)
      lists        tile_lists products checked per sub-batch (rotating over the tiles from call to call)
      keys         tile_keys products checked per select_pairs call"""

    def __init__(self, dev, n_tiles, seq=0, rows=4, cols=256, lists=1, keys=1):
        self.bad = torch.zeros((), dtype=torch.bool, device=dev)
        self.rows, self.cols = int(rows), int(cols)
        self.seq = int(seq)
        nl = max(0, min(int(lists), n_tiles))
        self.tiles = {(self.seq * nl + i * max(1, n_tiles // max(nl, 1))) % n_tiles for i in range(nl)} if nl else set()
        self.keys_left = int(keys)
        self.checked = 0                       # products + outputs compared (host count)
        self.entries = 0

    def want_tile(self, t):
        return t in self.tiles

    def take_keys(self):
        if self.keys_left <= 0:
            return False
        self.keys_left -= 1
        return True

    def gemm(self, IL, S, A8, c0, w, m):
        """S (>= m rows, >= w columns) int32 as torch._int_mm(A8, IL.X8[c0:c0 + wp].t()) returned it"""
        rs = max(1, m // self.rows)
        cs = max(1, w // self.cols)
        o = self.seq % cs
        a = A8[:m:rs][:self.rows]
        b = IL.X8[c0 + o:c0 + w:cs][:self.cols]
        got = S[:m:rs, o:w:cs][:self.rows, :self.cols]
        ref = (a.to(torch.int64)[:, None, :] * b.to(torch.int64)[None, :, :]).sum(2)
        self.bad |= (got != ref).any()
        self.checked += 1
        self.entries += ref.numel()

    def output(self, q32, X32, D, I, rows_idx):
        """D, I: a sub-batch's final (m x k) distances and global ids; rows_idx: 1-d int64 tensor of rows to check.
        The data are integers in [0, 255] (checked by the caller), so |q - x|^2 is an exact integer below 2^24 and
        its fp32 value is exact."""
        ids = I[rows_idx]
        ref = ref_sqdist_i64(q32[rows_idx], X32[ids.reshape(-1)].view(ids.shape[0], ids.shape[1], -1))
        self.bad |= (D[rows_idx] != ref.to(torch.float32)).any()
        self.checked += 1
        self.entries += ref.numel()


try:                                   # the launch lock every other kernel module of the package takes (_tlock.py);
    from ._tlock import serialise as _serialise   # il2's two kernels were launched outside it (threaded L2 replicas)
    _serialise(globals())
except Exception:  # noqa: BLE001  (standalone import of this file in a CPU test: no package, nothing to wrap)
    pass
