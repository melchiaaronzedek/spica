"""TieEmu: FAISS 1.8 GpuIndexFlatIP's exact top-k (D, I) -- including the order of equal scores and which tied
item is kept at position k -- without FAISS's fp32 brute force.

FAISS's selection (runDistance: per 262144-column tile a BlockSelect, then BlockSelectPair over the tile
results) depends on the scores only through the outcomes of comparisons. libtieemu.so runs FAISS's own selection
code on keys that carry an fp16-tensor-core score with a certified per-row bound E (|s16 - s| <= E); a comparison
is decided from the fp16 scores when they differ by more than E_a + E_b, otherwise both exact fp32 scores (the
sequential FMA chain, FAISS's full-tile SGEMM bits) are computed on demand and compared. Every comparison then has
FAISS's outcome, so the output is FAISS's.

    emu = TieEmu(X32, X16=None, dev=0)          # X32: (N x d) fp32 CUDA tensor (contiguous)
    D, I, st = emu.search(q32, k)               # q32: (B x d) fp32 CUDA tensor
"""
import ctypes
import os
import sys

import torch
torch.backends.cuda.matmul.allow_tf32 = False
import triton
import triton.language as tl

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_file(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_pkg_submodule(sub):
    """twinflat/<sub>.py imported as a submodule of a package, so that its relative imports resolve (;
    a standalone load of _triton.py fails since v4: it ends with "from ._tlock import ..."). Loaded by a TwinFlat
    package (which sets TWINFLAT_PKG to its own module name on this module before executing it): that package's own
    submodule (same kernel objects, same launch lock). Standalone (tests, tools): a private package object over
    ../twinflat whose __init__ is not executed."""
    import hashlib
    import importlib
    import sys
    import types
    pkg = globals().get("TWINFLAT_PKG")
    if pkg and pkg in sys.modules:
        return importlib.import_module(f"{pkg}.{sub}")
    path = os.path.normpath(os.path.join(HERE, "..", "twinflat"))
    name = "_tieemu_twinflat_pkg_" + hashlib.sha256(path.encode()).hexdigest()[:12]
    if name not in sys.modules:
        p = types.ModuleType(name)
        p.__path__ = [path]
        p.__package__ = name
        sys.modules[name] = p
    return importlib.import_module(f"{name}.{sub}")


_bounds = _load_file("tieemu_bounds", os.path.join(HERE, "..", "twinflat", "bounds.py"))
UP64 = 1.0 + 2.0 ** -30          # fp64 norms rounded up (same constant as twinflat.core.UP64)

_LIB = None
KEY_BYTES = 8
NCNT = 8
RAGGED = os.environ.get("TIEEMU_RAGGED", "auto")
# ragged last column tile (N mod tile_cols columns): "chain" (FMA chain = the full-tile bits), "faiss" (FAISS's own
# GEMM on those columns, <= 2048 of them: narrow cuBLAS shapes can differ from the chain), "auto" (faiss when the
# tile has <= 2048 columns, else chain), "sgemm" (torch SGEMM of the same shape; diagnostic: not FAISS's bits)
RAGGED_FAISS_MAX = 2048
COUNTERS = ("undecided", "fma_single", "cache_hits", "fma_batched", "steps_processed", "steps_skipped",
            "pre_insert", "error_rows")
FLT_MAX = 3.4028234663852886e38


def lib():
    global _LIB
    if _LIB is None:
        path = os.environ.get("TIEEMU_LIB", os.path.join(HERE, "libtieemu.so"))
        L = ctypes.CDLL(path)
        vp, ll, i, u, f = ctypes.c_void_p, ctypes.c_longlong, ctypes.c_int, ctypes.c_uint, ctypes.c_float
        L.tie_tile.argtypes = [i, vp, ll, ll, i, vp, vp, vp, ll, i, i, vp, vp, vp, vp, ll, vp, i, f, i,
                               vp, i, vp, u, i, i, vp, vp, i, vp, ll, vp]
        L.tie_pair.argtypes = [i, vp, vp, ll, ll, vp, vp, ll, i, i, vp, vp, vp, vp, i, f, vp, i, vp, u, i, vp]
        L.tie_increment.argtypes = [vp, ll, ll, i, ll, vp]
        for fn in (L.tie_tile, L.tie_pair, L.tie_increment, L.tie_key_bytes, L.tie_ncnt):
            fn.restype = ctypes.c_int
        assert L.tie_key_bytes() == KEY_BYTES and L.tie_ncnt() == NCNT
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


def _check(rc, what):
    if rc != 0:
        raise RuntimeError(f"tieemu {what}: CUDA error {rc}")


# ── fp16 tensor-core scores with fp32 output ─────────────────────────────────────────────────────────────────────
@triton.autotune(configs=[triton.Config({"BM": 64, "BN": 128}, num_warps=4, num_stages=3),
                          triton.Config({"BM": 128, "BN": 128}, num_warps=8, num_stages=3),
                          triton.Config({"BM": 64, "BN": 256}, num_warps=8, num_stages=3)],
                 key=["D"])
@triton.jit
def _gemm16_f32(Q, X, S, CM, M, NC, ldS, ldC, D: tl.constexpr, BK: tl.constexpr, BM: tl.constexpr,
                BN: tl.constexpr):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    pid_m = pid % num_m
    pid_n = pid // num_m
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, D, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(Q + rm.to(tl.int64)[:, None] * D + rk[None, :], mask=rm[:, None] < M, other=0.0)
        b = tl.load(X + rn.to(tl.int64)[None, :] * D + rk[:, None], mask=rn[None, :] < NC, other=0.0)
        acc = tl.dot(a, b, acc)
    tl.store(S + rm.to(tl.int64)[:, None] * ldS + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < NC))
    # maxima over aligned 32-column chunks (of exactly the stored values; -inf past NC)
    accm = tl.where(rn[None, :] < NC, acc, float("-inf"))
    cm = tl.max(tl.reshape(accm, (BM, BN // 32, 32)), axis=2)
    rc = pid_n * (BN // 32) + tl.arange(0, BN // 32)
    tl.store(CM + rm.to(tl.int64)[:, None] * ldC + rc[None, :], cm,
             mask=(rm[:, None] < M) & (rc[None, :] * 32 < NC))


def scores16(q16, X16tile, out, cmax):
    """out[:M, :NC] = q16 @ X16tile.T in fp32 (fp16 inputs, fp32 accumulation and output); cmax[:M, j] = max of
    out[:, 32 j : 32 j + 32]"""
    M, DP = q16.shape
    NC = X16tile.shape[0]
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(NC, meta["BN"]),)  # noqa: E731
    _gemm16_f32[grid](q16, X16tile, out, cmax, M, NC, out.stride(0), cmax.stride(0), D=DP,
                      BK=64 if DP % 64 == 0 else 32)
    return out


@triton.jit
def _dense_fma(Q, X, S, M, NC, ldS, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """S[r, c] = the sequential fp32 FMA chain over k (reference scores for the harness check)"""
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    pid_m = pid % num_m
    pid_n = pid // num_m
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(D):
        a = tl.load(Q + rm.to(tl.int64) * D + k, mask=rm < M, other=0.0)
        b = tl.load(X + rn.to(tl.int64) * D + k, mask=rn < NC, other=0.0)
        acc = tl.fma(a[:, None], b[None, :], acc)
    tl.store(S + rm.to(tl.int64)[:, None] * ldS + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < NC))


def scores_fma(q32, X32tile, out):
    M, d = q32.shape
    NC = X32tile.shape[0]
    BM, BN = 32, 128
    _dense_fma[(triton.cdiv(M, BM) * triton.cdiv(NC, BN),)](q32, X32tile, out, M, NC, out.stride(0), D=d, BM=BM, BN=BN)
    return out


# ── FAISS's tiling ───────────────────────────────────────────────────────────────────────────────────────────────
def faiss_tile_cols(d, N, dev=0):
    """DistanceUtils.cuh chooseTileSize: tileCols = min(targetUsage / (2 * 4) / preferredTileRows, N)"""
    mem = torch.cuda.get_device_properties(dev).total_memory
    target = (512 << 20) if mem <= (4 << 30) else (768 << 20) if mem <= (8 << 30) else (1 << 30)
    rows = 1024 if d <= 32 else 512
    return min(target // (2 * 4) // rows, N)


def ragged_sgemm(q32, Xt, tile_rows=512):
    """fp32 scores of the rows of q32 against a narrow column tile Xt as FAISS computes them: one SGEMM per query
    tile of tile_rows rows (zero-padded), C = Q X^T (TF32 off)"""
    m = len(q32)
    out = torch.empty((m, len(Xt)), dtype=torch.float32, device=q32.device)
    qt = torch.zeros((tile_rows, q32.shape[1]), dtype=torch.float32, device=q32.device)
    for a in range(0, m, tile_rows):
        b = min(m, a + tile_rows)
        qt.zero_(); qt[:b - a] = q32[a:b]
        out[a:b] = (qt @ Xt.T)[:b - a]
    return out


def _pad_dim(d):
    return -(-d // 32) * 32


def _fp16_normal(h):
    """twinflat.core.fp16_normal (subnormal fp16 elements -> 0 or +-2^-14). Defined after
    the Triton kernels of this file: their starting lines, which enter Triton's cache key, are unchanged."""
    import sys
    pkg = globals().get("TWINFLAT_PKG")
    if pkg and pkg in sys.modules:
        import importlib
        return importlib.import_module(f"{pkg}.core").fp16_normal(h)
    global _CORE_STANDALONE
    if globals().get("_CORE_STANDALONE") is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("tieemu_twinflat_core", os.path.join(HERE, "..", "twinflat", "core.py"))
        _CORE_STANDALONE = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_CORE_STANDALONE)
    return _CORE_STANDALONE.fp16_normal(h)


class TieEmu:
    def __init__(self, X32, X16=None, dxmax=None, xmax=None, dev=None, hash_slots=1 << 16, tol_mult=1.0 + 1e-3,
                 exact16=None):
        self.X32 = X32.contiguous()
        self.dev = X32.device if dev is None else torch.device(dev)
        self.N, self.d = X32.shape
        self.DP = _pad_dim(self.d)
        self.tol_mult = tol_mult
        self.hash_slots = hash_slots
        assert hash_slots & (hash_slots - 1) == 0
        step = 1 << 21
        if X16 is None:
            X16 = torch.zeros((self.N, self.DP), dtype=torch.float16, device=self.dev)
            for a in range(0, self.N, step):
                X16[a:a + step, :self.d] = _fp16_normal(self.X32[a:a + step].half())   # G3
        self.X16 = X16
        if dxmax is None or xmax is None:                # fp64 norms, rounded up (validator F4)
            dm, xm = 0.0, 0.0
            for a in range(0, self.N, step):
                xs = self.X32[a:a + step].double()
                dm = max(dm, float((self.X16[a:a + step, :self.d].double() - xs).norm(dim=1).max()) * UP64)
                xm = max(xm, float(xs.norm(dim=1).max()) * UP64)
            dxmax, xmax = dm, xm
        self.dxmax, self.xmax = float(dxmax), float(xmax)
        if exact16 is None:                              # exact elementwise test, not dxmax == 0 (F4)
            exact16 = all(bool(torch.equal(self.X16[a:a + step, :self.d].float(), self.X32[a:a + step]))
                          for a in range(0, self.N, step))
        self.exact16 = bool(exact16)
        self.tile_cols = faiss_tile_cols(self.d, self.N, self.dev.index or 0)
        self.n_tiles = -(-self.N // self.tile_cols)
        lib()

    def ragged_faiss(self, q32, c0, c1):
        """the scores of columns [c0, c1) (a narrow last tile, <= 2048 columns) as FAISS's own GEMM computes them:
        FAISS's bfKnn on those columns with k = c1 - c0, query rows padded to whole 512-row tiles"""
        import faiss
        if getattr(self, "_fres", None) is None:
            self._fres = faiss.StandardGpuResources()
        nc = c1 - c0
        m = len(q32)
        mp = -(-m // 512) * 512
        qt = torch.zeros((mp, self.d), dtype=torch.float32, device=self.dev); qt[:m] = q32
        Xt = self.X32[c0:c1].contiguous()
        Dt = torch.empty((mp, nc), dtype=torch.float32, device=self.dev)
        It = torch.empty((mp, nc), dtype=torch.int64, device=self.dev)
        a = faiss.GpuDistanceParams()
        a.metric = faiss.METRIC_INNER_PRODUCT; a.k = nc; a.dims = self.d
        a.vectors = faiss.cast_integer_to_void_ptr(Xt.data_ptr()); a.vectorsRowMajor = True
        a.vectorType = faiss.DistanceDataType_F32; a.numVectors = nc
        a.queries = faiss.cast_integer_to_void_ptr(qt.data_ptr()); a.queriesRowMajor = True
        a.queryType = faiss.DistanceDataType_F32; a.numQueries = mp
        a.outDistances = faiss.cast_integer_to_float_ptr(Dt.data_ptr())
        a.outIndicesType = faiss.IndicesDataType_I64
        a.outIndices = faiss.cast_integer_to_void_ptr(It.data_ptr())
        a.device = self.dev.index or 0
        torch.cuda.synchronize(self.dev)
        faiss.bfKnn(self._fres, a)
        torch.cuda.synchronize(self.dev)
        out = torch.empty((m, nc), dtype=torch.float32, device=self.dev)
        out.scatter_(1, It[:m], Dt[:m])
        return out

    def bound(self, q32):
        q16 = torch.zeros((len(q32), self.DP), dtype=torch.float16, device=self.dev)
        q16[:, :self.d] = _fp16_normal(q32.half())      # G3: operands normal or zero; dq is measured after it
        dq = (q16[:, :self.d].double() - q32.double()).norm(dim=1) * UP64          # fp64, rounded up (F4)
        qn = q32.double().norm(dim=1) * UP64
        E = _bounds.combine(dq, qn, self.dxmax, self.xmax, self.d, "fp16", "fp32")
        E32 = E.float()
        E32 = torch.where(E32.double() < E, torch.nextafter(E32, torch.full_like(E32, float("inf"))), E32)
        return q16, E32.contiguous()                                                 # rounded up to fp32

    def search(self, q32, k, mode="emu", rows_per_pass=1024, timing=False, skip=True, lazy=False, half="auto",
               prefetch=False, allexact=False, ragged=None):
        """(D, I, stats) for the rows of q32 as FAISS GpuIndexFlatIP.search answers them when every query tile is
        scored with full-tile SGEMM bits. mode="emu": fp16 scores + certified refinement; mode="ref": exact fp32 FMA
        chain scores for all columns, float keys (harness check)."""
        L = lib()
        q32 = q32.contiguous()
        B = len(q32)
        dev = self.dev
        emu = 1 if mode == "emu" else 0
        D = torch.empty((B, k), dtype=torch.float32, device=dev)
        I = torch.empty((B, k), dtype=torch.int64, device=dev)
        cnt = torch.zeros((B, NCNT), dtype=torch.int32, device=dev)
        TC, nT = self.tile_cols, self.n_tiles
        st = {"rows": B, "k": k, "tile_cols": TC, "n_tiles": nT, "mode": mode}
        tm = {"scores": 0.0, "select": 0.0, "pair": 0.0}
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        RB = rows_per_pass
        S = torch.empty((min(RB, B), TC), dtype=torch.float32, device=dev)
        CMX = torch.empty((min(RB, B), -(-TC // 32)), dtype=torch.float32, device=dev) if emu else None
        H = torch.empty((min(RB, B), self.hash_slots), dtype=torch.int64, device=dev) if (emu and lazy) else None
        Xe16 = self.X16 if self.exact16 else getattr(self, "X16e", None)   # exact fp16 rows (Xex16) or None
        use_half = bool(emu and (half is True or half == "auto") and Xe16 is not None and self.d % 8 == 0)
        Xh = Xe16 if use_half else None
        st.update(lazy=bool(lazy), half_gather=bool(use_half))
        if nT > 1:
            OK = torch.empty((min(RB, B), nT * k), dtype=torch.float32, device=dev)
            OV = torch.empty((min(RB, B), nT * k), dtype=torch.int64, device=dev)
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)] if timing else None
        prefetch = bool(prefetch and emu and not lazy and k > 1 and not allexact)
        ragged = ragged or RAGGED
        if ragged == "auto":
            ragged = "faiss" if (nT > 1 and 0 < self.N % TC <= RAGGED_FAISS_MAX) else "chain"
        FLX = None
        if allexact or (emu and nT > 1 and self.N % TC and ragged in ("sgemm", "faiss")):
            # all-exact flags: diagnostic (allexact) or the ragged last column tile, whose exact scores FAISS computes
            # with an SGEMM of that narrow shape (not the FMA chain): recomputed here with the same GEMM shape
            FLX = torch.full((min(RB, B), -(-TC // 32)), -1, dtype=torch.int32, device=dev)
        st["ragged"] = ragged if (nT > 1 and self.N % TC) else None
        st["prefetch"] = prefetch
        if prefetch:
            _tk = _load_pkg_submodule("_triton")    # (was a standalone load: failed since v4)
            cap = max(4096, 32 * min(2048, 1 << (k - 1).bit_length()))
            REQ = torch.empty((min(RB, B), cap), dtype=torch.int32, device=dev)
            RQN = torch.zeros(min(RB, B), dtype=torch.int32, device=dev)
            ldF = -(-TC // 32)
            FL = torch.zeros((min(RB, B), ldF), dtype=torch.int32, device=dev)
            cnt_spec = torch.zeros((min(RB, B), NCNT), dtype=torch.int32, device=dev)
            tm["spec"] = 0.0; tm["prefetch"] = 0.0
            st["prefetched"] = 0; st["req_overflow_rows"] = 0
        for r0 in range(0, B, RB):
            r1 = min(B, r0 + RB)
            m = r1 - r0
            qb = q32[r0:r1]
            if emu:
                q16, E = self.bound(qb)
                if H is not None:
                    H[:m].fill_(-1)
                st["E_max"] = max(st.get("E_max", 0.0), float(E.max()))
                st["E_sum"] = st.get("E_sum", 0.0) + float(E.sum())
            else:
                q16, E = None, torch.zeros(m, dtype=torch.float32, device=dev)
            ext = (_p(Xh), self.DP, _p(H), self.hash_slots - 1, 1 if lazy else 0)
            targs = (_p(qb), _p(self.X32), _p(E), _p(CMX), CMX.stride(0) if emu else 0, _p(cnt[r0:r1]), self.d,
                     self.tol_mult, 1 if skip else 0) + ext + (
                0, None, None, 0, _p(FL) if prefetch else (_p(FLX) if allexact else None),
                FL.stride(0) if prefetch else (FLX.stride(0) if allexact else 0), stream)
            targs_exact = targs[:-7] + (0, None, None, 0, _p(FLX), FLX.stride(0) if FLX is not None else 0, stream)
            sargs = None
            if prefetch:
                sargs = (_p(qb), _p(self.X32), _p(E), _p(CMX), CMX.stride(0), _p(cnt_spec), self.d, self.tol_mult,
                         1 if skip else 0) + ext + (1, _p(REQ), _p(RQN), cap, None, 0, stream)
            pargs = (_p(qb), _p(self.X32), _p(E), _p(cnt[r0:r1]), self.d, self.tol_mult) + ext + (stream,)
            for t in range(nT):
                c0, c1 = t * TC, min(self.N, (t + 1) * TC)
                if timing:
                    ev[0].record()
                ragged_t = emu and nT > 1 and (c1 - c0) < TC and (ragged == "sgemm" or
                                                                   (ragged == "faiss" and c1 - c0 <= RAGGED_FAISS_MAX))
                if emu:
                    scores16(q16, self.X16[c0:c1], S[:m], CMX[:m])
                    if allexact:
                        scores_fma(qb, self.X32[c0:c1], S[:m])
                    if ragged_t:
                        S[:m, :c1 - c0] = ragged_sgemm(qb, self.X32[c0:c1]) if ragged == "sgemm" else \
                            self.ragged_faiss(qb, c0, c1)
                else:
                    scores_fma(qb, self.X32[c0:c1], S[:m])
                if timing:
                    ev[1].record()
                if prefetch:
                    # speculative pass: which columns enter a thread queue; their exact scores are then computed in
                    # one batch (FMA chain) and written into S, flagged exact for the real pass
                    RQN.zero_()
                    if nT == 1:
                        rc = L.tie_tile(1, _p(S), S.stride(0), c1 - c0, c0, None, _p(D[r0:r1]), _p(I[r0:r1]), k, k, m,
                                        *sargs)
                    else:
                        rc = L.tie_tile(1, _p(S), S.stride(0), c1 - c0, c0,
                                        ctypes.c_void_p(OK.data_ptr() + t * k * OK.element_size()), None,
                                        ctypes.c_void_p(OV.data_ptr() + t * k * 8), nT * k, k, m, *sargs)
                    _check(rc, "spec")
                    if timing:
                        ev[3].record(); torch.cuda.synchronize(dev)
                        tm["spec"] += ev[1].elapsed_time(ev[3]) / 1e3
                        ev[1].record()
                    n_r = RQN[:m].clamp(max=cap)
                    st["req_overflow_rows"] += int((RQN[:m] > cap).sum())
                    rr, jj = torch.nonzero(torch.arange(cap, device=dev)[None, :] < n_r[:, None], as_tuple=True)
                    cc = REQ[:m][rr, jj].long()
                    ex = _tk.rescore_fma(qb, self.X32, rr, cc)
                    cl = cc - c0
                    S[:m][rr, cl] = ex
                    FL[:m].zero_()
                    bit = cl & 31
                    val = torch.where(bit == 31, torch.full_like(bit, -2 ** 31), 1 << bit).int()
                    FL[:m].view(-1).index_add_(0, rr * FL.stride(0) + (cl >> 5), val)
                    st["prefetched"] += len(rr)
                    if timing:
                        ev[3].record(); torch.cuda.synchronize(dev)
                        tm["prefetch"] += ev[1].elapsed_time(ev[3]) / 1e3
                        ev[1].record()
                if nT == 1:
                    rc = L.tie_tile(emu, _p(S), S.stride(0), c1 - c0, c0, None, _p(D[r0:r1]), _p(I[r0:r1]), k, k, m,
                                    *targs)
                else:
                    rc = L.tie_tile(emu, _p(S), S.stride(0), c1 - c0, c0,
                                    ctypes.c_void_p(OK.data_ptr() + t * k * OK.element_size()), None,
                                    ctypes.c_void_p(OV.data_ptr() + t * k * 8), nT * k, k, m,
                                    *(targs_exact if ragged_t else targs))
                _check(rc, "tile")
                if timing:
                    ev[2].record(); torch.cuda.synchronize(dev)
                    tm["scores"] += ev[0].elapsed_time(ev[1]) / 1e3
                    tm["select"] += ev[1].elapsed_time(ev[2]) / 1e3
            if nT > 1:
                if timing:
                    ev[0].record()
                _check(L.tie_increment(_p(OV), m, nT * k, k, TC, stream), "increment")
                _check(L.tie_pair(emu, _p(OK), _p(OV), nT * k, nT * k, _p(D[r0:r1]), _p(I[r0:r1]), k, k, m, *pargs),
                       "pair")
                if timing:
                    ev[1].record(); torch.cuda.synchronize(dev)
                    tm["pair"] += ev[0].elapsed_time(ev[1]) / 1e3
        if emu:
            c = cnt.long()
            for j, name in enumerate(COUNTERS):
                st[name] = int(c[:, j].sum())
            # rows in which an undecidable comparison was reached (must not happen): not trusted
            self.bad_rows = torch.nonzero(c[:, 7] > 0).flatten()
            st["error_rows"] = int(len(self.bad_rows))
            fma = c[:, 1] + c[:, 3]
            st.update(fma=int(fma.sum()), hits=st["cache_hits"], fma_row_max=int(fma.max()) if B else 0,
                      undecided_row_max=int(c[:, 0].max()) if B else 0)
            c = torch.cat([c[:, :1], fma[:, None], c[:, 1:]], 1)   # last_counts: 0 undecided, 1 all FMA chains, 2.. raw
            st["fma_per_row"] = st["fma"] / max(B, 1)
            st["E_mean"] = st.pop("E_sum", 0.0) / max(B, 1)
            st["dxmax"] = self.dxmax
            if prefetch:
                st["prefetched_per_row"] = st["prefetched"] / max(B, 1)
            self.last_counts = c
        if timing:
            st["time"] = tm
        return D, I, st
