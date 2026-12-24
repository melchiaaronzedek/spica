"""TieEmu-L2: FAISS 1.8 GpuIndexFlatL2's exact top-k (D, I) -- including the order of equal distances and which tied
item is kept at position k -- without FAISS's fp32 brute force.

Per 262,144-column tile (FAISS's tiling), as FAISS's runDistance(computeL2 = true) does it:
  keys      g = fl(||x||^2 + fl(-2 s)) (s = the sequential FMA chain = FAISS's full-tile SGEMM bits, ||x||^2 = FAISS's
            norm bits, twinflat.l2arith); here an fp16 tensor-core value g^ with a certified per-row bound
            |g^ - g| <= E stands in for g, and libtieemu_l2.so runs FAISS's own BlockSelect (Dir = false) on it,
            replacing g^ by g wherever FAISS's code compares it within E of another key (tieemu_l2.cu);
  k == 1    l2SelectMin1 returns the lexicographic minimum (g, column) of the tile: computed from the columns with
            g^ <= min g^ + 2E, re-scored exactly;
  then      D = max(0, fl(g + ||q||^2)) on the tile's k results (runSumAlongRows); with several tiles, index += tile *
            tileCols and FAISS's blockSelectPair (Dir = false) over the D of all tiles.
A narrow last column tile whose FAISS GEMM is not the FMA chain (N mod 262,144 <= RAGGED_FAISS_MAX columns) takes
FAISS's own inner products of those columns (bfKnn, METRIC_INNER_PRODUCT, the same GEMM shape) as exact keys.

    emu = TieEmuL2(X32, xn, X16=None, dxmax=None, xmax=None)
    D, I, st = emu.search(q32, k)
"""
import ctypes
import os

import torch
import triton
import triton.language as tl

torch.backends.cuda.matmul.allow_tf32 = False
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


_bounds = _load_file("tieemu_l2_bounds", os.path.join(HERE, "..", "twinflat", "bounds.py"))
_arith = _load_file("tieemu_l2_arith", os.path.join(HERE, "..", "twinflat", "l2arith.py"))
UP64 = 1.0 + 2.0 ** -30          # fp64 norms rounded up (same constant as twinflat.core.UP64)
_tk = _load_pkg_submodule("_triton")    # (was a standalone load: failed since v4)

_LIB = None
NCNT = 8
RAGGED_FAISS_MAX = 2048
COUNTERS = ("unused0", "fma_single", "unused2", "fma_batched", "steps_processed", "steps_skipped", "unused6",
            "unused7")


def lib():
    global _LIB
    if _LIB is None:
        L = ctypes.CDLL(os.environ.get("TIEEMU_L2_LIB", os.path.join(HERE, "libtieemu_l2.so")))
        vp, ll, i, f = ctypes.c_void_p, ctypes.c_longlong, ctypes.c_int, ctypes.c_float
        L.tie2_tile.argtypes = [i, vp, ll, ll, i, vp, vp, ll, i, i, vp, vp, vp, vp, ll, vp, i, f, i, vp, i, vp,
                                vp, ll, vp]
        L.tie2_pair.argtypes = [vp, vp, ll, ll, vp, vp, ll, i, i, vp]
        L.tie2_increment.argtypes = [vp, ll, ll, i, ll, vp]
        for fn in (L.tie2_tile, L.tie2_pair, L.tie2_increment, L.tie2_ncnt):
            fn.restype = ctypes.c_int
        assert L.tie2_ncnt() == NCNT
        _LIB = L
    return _LIB


def _p(t):
    return ctypes.c_void_p(t.data_ptr()) if t is not None else ctypes.c_void_p(0)


def _check(rc, what):
    if rc != 0:
        raise RuntimeError(f"tieemu_l2 {what}: CUDA error {rc}")


@triton.autotune(configs=[triton.Config({"BM": 64, "BN": 128}, num_warps=4, num_stages=3),
                          triton.Config({"BM": 128, "BN": 128}, num_warps=8, num_stages=3),
                          triton.Config({"BM": 64, "BN": 256}, num_warps=8, num_stages=3)],
                 key=["D"])
@triton.jit
def _gemm16_l2(Q, X, XN, S, CM, M, NC, ldS, ldC, D: tl.constexpr, BK: tl.constexpr, BM: tl.constexpr,
               BN: tl.constexpr):
    """S[r, c] = fl(xn[c] + (-2) acc) with acc the fp16 x fp16 -> fp32 tensor-core dot; CM = minima over aligned
    32-column chunks of exactly the stored values (+inf past NC)"""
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
    xn = tl.load(XN + rn, mask=rn < NC, other=0.0)
    g = xn[None, :] + acc * -2.0
    tl.store(S + rm.to(tl.int64)[:, None] * ldS + rn[None, :], g, mask=(rm[:, None] < M) & (rn[None, :] < NC))
    gm = tl.where(rn[None, :] < NC, g, float("inf"))
    cm = tl.min(tl.reshape(gm, (BM, BN // 32, 32)), axis=2)
    rc = pid_n * (BN // 32) + tl.arange(0, BN // 32)
    tl.store(CM + rm.to(tl.int64)[:, None] * ldC + rc[None, :], cm,
             mask=(rm[:, None] < M) & (rc[None, :] * 32 < NC))


def keys16(q16, X16tile, xn_tile, out, cmin):
    M, DP = q16.shape
    NC = X16tile.shape[0]
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(NC, meta["BN"]),)  # noqa: E731
    _gemm16_l2[grid](q16, X16tile, xn_tile, out, cmin, M, NC, out.stride(0), cmin.stride(0), D=DP,
                     BK=64 if DP % 64 == 0 else 32)
    return out


@triton.jit
def _dense_fma(Q, X, S, M, NC, ldS, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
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


def chain_dense(q32, X32tile, out):
    M, d = q32.shape
    NC = X32tile.shape[0]
    BM, BN = 32, 128
    _dense_fma[(triton.cdiv(M, BM) * triton.cdiv(NC, BN),)](q32, X32tile, out, M, NC, out.stride(0), D=d, BM=BM,
                                                           BN=BN)
    return out


def faiss_tile_cols(d, N, dev=0):
    mem = torch.cuda.get_device_properties(dev).total_memory
    target = (512 << 20) if mem <= (4 << 30) else (768 << 20) if mem <= (8 << 30) else (1 << 30)
    rows = 1024 if d <= 32 else 512
    return min(target // (2 * 4) // rows, N)


def _pad_dim(d):
    return -(-d // 32) * 32


def l2_bound(dq, qn_true, dxmax, xmax, d):
    """per-row bound E on |g^ - g|, g^ = fl(xn + (-2) v), v = fp16 tensor-core dot (fp32 accumulation, fp32 output),
    g = fl(xn + (-2) s), s = FAISS's fp32 dot (see twinflat/bounds.py l2_terms)"""
    return _bounds.l2_terms(dq, qn_true, dxmax, xmax, d)[0]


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


class TieEmuL2:
    def __init__(self, X32, xn, X16=None, dxmax=None, xmax=None, dev=None, tol_mult=1.0 + 1e-3, col_tail_chain=None,
                 exact16=None):
        self.X32 = X32.contiguous()
        self.xn = xn.contiguous()
        self.dev = X32.device if dev is None else torch.device(dev)
        self.N, self.d = X32.shape
        self.DP = _pad_dim(self.d)
        self.tol_mult = tol_mult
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
        rem = self.N % self.tile_cols
        # a ragged last tile whose FAISS GEMM may not be the chain (decided by the caller's calibration)
        self.ragged_faiss = (self.n_tiles > 1 and 0 < rem <= RAGGED_FAISS_MAX and col_tail_chain is not True)
        self._fres = None
        lib()

    # FAISS's inner products of a narrow column tile (its own GEMM shape: 512-row query tiles x nc columns)
    def ragged_ip(self, q32, c0, c1):
        import faiss
        if self._fres is None:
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
        dq = (q16[:, :self.d].double() - q32.double()).norm(dim=1) * UP64           # fp64, rounded up (F4)
        qn = q32.double().norm(dim=1) * UP64
        E = l2_bound(dq, qn, self.dxmax, self.xmax, self.d)
        E32 = E.float()
        E32 = torch.where(E32.double() < E, torch.nextafter(E32, torch.full_like(E32, float("inf"))), E32)
        return q16, E32.contiguous()

    def _exact_keys(self, qb, rr, cc, c0, c1, ragged_ip):
        """exact keys of pairs (rr local rows, cc global columns inside [c0, c1))"""
        if ragged_ip is not None:
            s = ragged_ip[rr, cc - c0]
        else:
            s = _tk.rescore_fma(qb, self.X32, rr, cc)
        return self.xn[cc] + (-2.0 * s)

    def search(self, q32, k, mode="emu", rows_per_pass=1024, skip=True, qn=None):
        """(D, I, stats) for the rows of q32 as FAISS GpuIndexFlatL2.search answers them when every query tile is
        scored with full-tile SGEMM bits. qn: FAISS's ||q||^2 bits (computed when None)"""
        L = lib()
        q32 = q32.contiguous()
        B = len(q32)
        dev = self.dev
        emu = 1 if mode == "emu" else 0
        qn = _arith.faiss_sqnorms(q32) if qn is None else qn
        D = torch.empty((B, k), dtype=torch.float32, device=dev)
        I = torch.empty((B, k), dtype=torch.int64, device=dev)
        cnt = torch.zeros((B, NCNT), dtype=torch.int32, device=dev)
        TC, nT = self.tile_cols, self.n_tiles
        st = {"rows": B, "k": k, "tile_cols": TC, "n_tiles": nT, "mode": mode, "ragged_faiss": self.ragged_faiss}
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        RB = rows_per_pass
        S = torch.empty((min(RB, B), TC), dtype=torch.float32, device=dev)
        CMN = torch.empty((min(RB, B), -(-TC // 32)), dtype=torch.float32, device=dev)
        FLX = torch.full((min(RB, B), -(-TC // 32)), -1, dtype=torch.int32, device=dev)
        use_half = emu and self.exact16 and self.d % 8 == 0
        Xh = self.X16 if use_half else None
        st["half_gather"] = bool(use_half)
        if nT > 1:
            OK = torch.empty((min(RB, B), nT * k), dtype=torch.float32, device=dev)
            OV = torch.empty((min(RB, B), nT * k), dtype=torch.int64, device=dev)
        k1_exact = 0
        for r0 in range(0, B, RB):
            r1 = min(B, r0 + RB)
            m = r1 - r0
            qb = q32[r0:r1]
            qnb = qn[r0:r1]
            q16, E = self.bound(qb)
            st["E_max"] = max(st.get("E_max", 0.0), float(E.max()))
            for t in range(nT):
                c0, c1 = t * TC, min(self.N, (t + 1) * TC)
                nc = c1 - c0
                rag = self.ragged_faiss and t == nT - 1 and nc < TC
                rip = self.ragged_ip(qb, c0, c1) if rag else None
                if emu or k == 1:
                    keys16(q16, self.X16[c0:c1], self.xn[c0:c1], S[:m], CMN[:m])
                if not emu or rag:                  # exact keys for every column of the tile
                    if rip is None:
                        chain_dense(qb, self.X32[c0:c1], S[:m])
                    else:
                        S[:m, :nc] = rip
                    S[:m, :nc] = self.xn[c0:c1][None, :] + (-2.0 * S[:m, :nc])
                exact_all = (not emu) or rag
                if k == 1:
                    Kt, Vt, ne = self._tile_k1(qb, S[:m, :nc], E, c0, c1, exact_all, rip)
                    k1_exact += ne
                    if nT == 1:
                        D[r0:r1, 0] = _arith.clamp_add(Kt, qnb); I[r0:r1, 0] = Vt
                    else:
                        OK[:m, t] = _arith.clamp_add(Kt, qnb); OV[:m, t] = Vt
                    continue
                ext = (_p(qb), _p(self.X32), _p(E), _p(CMN), CMN.stride(0), _p(cnt[r0:r1]), self.d, self.tol_mult,
                       1 if (skip and not exact_all) else 0, _p(Xh), self.DP, _p(self.xn))
                F = (_p(FLX), FLX.stride(0)) if (exact_all and emu) else (None, 0)
                if nT == 1:
                    rc = L.tie2_tile(emu, _p(S), S.stride(0), nc, c0, _p(D[r0:r1]), _p(I[r0:r1]), k, k, m, *ext, *F,
                                     stream)
                    _check(rc, "tile")
                    D[r0:r1] = _arith.clamp_add(D[r0:r1], qnb[:, None])
                else:
                    rc = L.tie2_tile(emu, _p(S), S.stride(0), nc, c0,
                                     ctypes.c_void_p(OK.data_ptr() + t * k * 4), ctypes.c_void_p(OV.data_ptr() + t * k * 8),
                                     nT * k, k, m, *ext, *F, stream)
                    _check(rc, "tile")
                    OK[:m, t * k:(t + 1) * k] = _arith.clamp_add(OK[:m, t * k:(t + 1) * k], qnb[:, None])
            if nT > 1:
                _check(L.tie2_increment(_p(OV), m, nT * k, k, TC, stream), "increment")
                _check(L.tie2_pair(_p(OK), _p(OV), nT * k, nT * k, _p(D[r0:r1]), _p(I[r0:r1]), k, k, m, stream),
                       "pair")
        c = cnt.long()
        for j, name in enumerate(COUNTERS):
            if not name.startswith("unused"):
                st[name] = int(c[:, j].sum())
        st["fma"] = int((c[:, 1] + c[:, 3]).sum()) + k1_exact
        st["fma_per_row"] = st["fma"] / max(B, 1)
        return D, I, st

    def _tile_k1(self, qb, St, E, c0, c1, exact_all, rip):
        """l2SelectMin1 on one tile: the lexicographic minimum (g, local column) of every row"""
        m, nc = St.shape
        if exact_all:
            g = St
            mn = g.min(1).values
            hit = g == mn[:, None]
            loc = torch.where(hit, torch.arange(nc, device=self.dev)[None, :], nc).min(1).values
            return mn, loc, 0
        mn = St.min(1).values.double()
        cut = mn + 2.0 * E.double() * self.tol_mult
        rr, cl = torch.nonzero(St.double() <= cut[:, None], as_tuple=True)
        g = self._exact_keys(qb, rr, cl + c0, c0, c1, rip)
        # lexicographic (g, column) minimum per row: sort by column, then stably by g, then by row
        o = torch.argsort(cl, stable=True)
        o = o[torch.argsort(g[o], stable=True)]
        o = o[torch.argsort(rr[o], stable=True)]
        rr, cl, g = rr[o], cl[o], g[o]
        first = torch.ones(len(rr), dtype=torch.bool, device=self.dev)
        first[1:] = rr[1:] != rr[:-1]
        Kt = torch.empty(m, dtype=torch.float32, device=self.dev)
        Vt = torch.empty(m, dtype=torch.int64, device=self.dev)
        Kt[rr[first]] = g[first]; Vt[rr[first]] = cl[first]
        return Kt, Vt, int(len(rr))
