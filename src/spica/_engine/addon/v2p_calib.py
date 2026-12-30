"""Start-up probes of the margin. install(engine) wraps engine.calibrate(), so that the first search of an index
runs the kernel shapes of that index on structured inputs and stops the fast path if a result leaves its bound.
Verdicts are stored per GPU model, library digests and shape (ANCHORK_VERDICTS, 'off' disables the store)."""
import copy
import glob
import hashlib
import json
import os
import socket
import sys
import time

PAPER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))                       # (v2p)
V21 = os.path.dirname(HERE)                                              # (v2p)
PROBES = os.path.join(V21, "probes")
CODE = PAPER                                                   # the frozen twinflat (probe (a) kernels)
if CODE not in sys.path:
    sys.path.insert(0, CODE)
while PROBES in sys.path:
    sys.path.remove(PROBES)
sys.path.insert(0, PROBES)
import v6_calib  # noqa: E402  (probe_fused_shard)
import v5_calib  # noqa: E402  (shape_probe)

import emu_probe  # noqa: E402  (v2p, G1)

PROBE_MODULES = ("a1probe", "calib_probe", "triton_probe", "fused_probe", "fused_calib", "fused_probe_b", "v6_calib",
                 "v5_calib", "emu_probe")


def check_modules():
    """every probe module this process has imported must be the v21 copy (not the original directories)"""
    bad = {n: getattr(sys.modules[n], "__file__", None) for n in PROBE_MODULES if n in sys.modules
           and os.path.dirname(os.path.abspath(sys.modules[n].__file__)) != PROBES}
    if bad:
        raise ImportError(f"v21_calib: probe modules not from {PROBES}: {bad}")
    return sorted(n for n in PROBE_MODULES if n in sys.modules)


check_modules()

CUBLAS_ROWS_V8 = (1, 16, 32, 64, 128, 256, 512, 1024, None)     # None = BATCH
_ORIG = {}
_CACHE = {}
_ENGINE = {}

# ── verdict store ───────────────────────────────────────────────────────────────────────────────────────────────
SCHEMA = 1
TIMING_KEYS = frozenset(("seconds", "cublas_seconds", "probe_s", "cached", "store"))
STATS = {"lookups": 0, "hits": 0, "misses": 0, "writes": 0, "exists": 0, "invalid": 0, "verify_equal": 0,
         "verify_different": 0, "verify_unstored": 0, "errors": 0, "store_seconds": 0.0}
EVENTS = []
_FP_STATIC = {}
_SHA_CACHE = {}


def store_dir():
    return os.environ.get("ANCHORK_VERDICTS", os.path.expanduser("~/.cache/anchork/verdicts"))


def store_mode():
    m = os.environ.get("ANCHORK_VERDICTS_MODE", "use")
    if store_dir() == "off" or m not in ("use", "verify"):
        return "off"
    return m


def _plain(x):
    """JSON-safe copy (numpy scalars to Python, tuples / sets to lists); unknown objects -> str"""
    try:
        import numpy as np
    except Exception:  # noqa: BLE001
        np = None
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (set, frozenset)):
        return sorted((_plain(v) for v in x), key=str)
    if isinstance(x, (bool, int, float, str)) or x is None:
        return x
    if np is not None:
        if isinstance(x, np.bool_):
            return bool(x)
        if isinstance(x, np.integer):
            return int(x)
        if isinstance(x, np.floating):
            return float(x)
        if isinstance(x, np.ndarray):
            return _plain(x.tolist())
    return str(x)


def _canon(x):
    return json.dumps(_plain(x), sort_keys=True, separators=(",", ":"), allow_nan=True)


def _sha(x):
    return hashlib.sha256(_canon(x).encode()).hexdigest()


def _body(v):
    """a verdict without its timing fields (what verify compares and the checksum covers)"""
    if isinstance(v, dict):
        return {k: _body(x) for k, x in v.items() if k not in TIMING_KEYS}
    if isinstance(v, list):
        return [_body(x) for x in v]
    return v


def _pass_fields_ok(v):
    """every PASS field of a stored verdict must be a real bool or None (a string "False" must never enable)"""
    if isinstance(v, dict):
        for k, x in v.items():
            if k in ("PASS", "PASS_raw") and not (x is None or isinstance(x, bool)):
                return False
            if not _pass_fields_ok(x):
                return False
    elif isinstance(v, list):
        return all(_pass_fields_ok(x) for x in v)
    return True


def _diff(a, b, path="", out=None, cap=40):
    out = [] if out is None else out
    if len(out) >= cap:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}.{k}: only in {'fresh' if k not in a else 'stored'}")
            else:
                _diff(a[k], b[k], f"{path}.{k}", out, cap)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            _diff(x, y, f"{path}[{i}]", out, cap)
    elif a != b and not (isinstance(a, float) and isinstance(b, float) and a != a and b != b):
        out.append(f"{path}: {str(a)[:60]} != {str(b)[:60]}")
    return out


def _file_id(p, sha=False):
    try:
        rp = os.path.realpath(p)
        st = os.stat(rp)
        r = {"path": rp, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "ino": st.st_ino}
        if sha:
            k = (rp, st.st_size, st.st_mtime_ns)
            if k not in _SHA_CACHE:
                h = hashlib.sha256()
                with open(rp, "rb") as f:
                    for blk in iter(lambda: f.read(1 << 24), b""):
                        h.update(blk)
                _SHA_CACHE[k] = h.hexdigest()
            r["sha256"] = _SHA_CACHE[k]
        return r
    except OSError as e:
        return {"path": p, "error": type(e).__name__}


LIB_PATTERNS = ("libcublas.so", "libcublasLt.so", "libcudart.so", "libcuda.so", "libnvrtc", "libnvJitLink",
                "libtorch_cuda.so", "libc10_cuda.so", "libtriton.so", "_swigfaiss", "libfaiss", "libtieemu",
                "libtdtr", "libnvidia-ptxjitcompiler")


def _mapped_libs():
    """loaded shared objects of interest (from /proc/self/maps)"""
    found = set()
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 6 and parts[5].startswith("/") and ".so" in parts[5]:
                    b = os.path.basename(parts[5])
                    if any(b.startswith(pt) or pt in b for pt in LIB_PATTERNS):
                        found.add(parts[5])
    except OSError:
        pass
    return sorted(found)


def _rc(root):
    """rc_build.rc_hash (:32-37)"""
    h = hashlib.sha256()
    for f in sorted(glob.glob(f"{root}/twinflat/*.py") + glob.glob(f"{root}/twinflat/*.cu")
                    + glob.glob(f"{root}/tieemu/*.py") + glob.glob(f"{root}/tieemu/*.cu")):
        h.update(os.path.basename(f).encode()); h.update(open(f, "rb").read())
    return h.hexdigest()[:16]


def code_hashes(engine_dir=None):
    def sha_file(p):
        return hashlib.sha256(open(p, "rb").read()).hexdigest()
    me = os.path.abspath(__file__)
    return {"engine_rc_hash": _rc(engine_dir) if engine_dir else None, "frozen_rc_hash": _rc(CODE),
            "addon_sha256": sha_file(me), "addon_md5": hashlib.md5(open(me, "rb").read()).hexdigest(),
            "probes_sha256": {os.path.basename(p): sha_file(p) for p in sorted(glob.glob(f"{PROBES}/*.py"))}}


def _static_fp(dev):
    """the parts of the fingerprint that cannot change inside a process (computed once per device)"""
    import torch
    d = torch.device(dev)
    di = d.index if d.index is not None else torch.cuda.current_device()
    if di in _FP_STATIC:
        return _FP_STATIC[di]
    strict = os.environ.get("ANCHORK_VERDICTS_STRICT", "0") == "1"
    with torch.cuda.device(di):                       # load cuBLAS / cuBLASLt (a tiny fp16 GEMM) before listing libs
        a = torch.ones((16, 16), device=f"cuda:{di}", dtype=torch.float16)
        (a @ a).sum().item()
        del a
    faiss = _ENGINE["mod"]._faiss
    import numpy as np
    import triton
    from triton.compiler.compiler import triton_key
    from triton.backends.nvidia import compiler as tnc
    pr = torch.cuda.get_device_properties(di)
    gpu = {"uuid": str(getattr(pr, "uuid", "")), "name": pr.name, "capability": f"{pr.major}.{pr.minor}",
           "sm_count": pr.multi_processor_count, "total_memory": pr.total_memory,
           "l2_cache": getattr(pr, "L2_cache_size", None)}
    try:
        drv = open("/proc/driver/nvidia/version").read().strip().splitlines()[0]
    except OSError as e:
        drv = f"unavailable: {type(e).__name__}"
    try:
        ptxas, ptxv = tnc._path_to_binary("ptxas")
        ptx = {"file": _file_id(ptxas, sha=True), "version": ptxv}
    except Exception as e:  # noqa: BLE001
        ptx = {"error": repr(e)[:200]}
    libs = {}
    mapped = _mapped_libs()
    for p in mapped:
        small = any(t in os.path.basename(p) for t in ("libtieemu", "libtdtr"))
        libs[os.path.basename(p)] = _file_id(p, sha=strict or small)
    cud = [p for p in mapped if os.path.basename(p).startswith("libcuda.so")]
    if cud:                                           # the driver's PTX JIT compiler (FAISS ships compute_80 PTX)
        for p in sorted(glob.glob(os.path.join(os.path.dirname(os.path.realpath(cud[0])),
                                               "libnvidia-ptxjitcompiler.so*"))):
            libs.setdefault(os.path.basename(p), _file_id(p, sha=strict))
    eng = _ENGINE.get("dir")
    for p in (sorted(glob.glob(f"{eng}/tieemu/*.so") + glob.glob(f"{eng}/twinflat/*.so")) if eng else []):
        libs.setdefault("engine:" + os.path.relpath(p, eng), _file_id(p, sha=True))
    fp = {"schema": SCHEMA, "gpu": gpu, "driver": drv, "cuda_runtime": torch.version.cuda,
          "torch": {"version": torch.__version__, "git": torch.version.git_version,
                    "cudnn": torch.backends.cudnn.version()},
          "triton": {"version": triton.__version__, "triton_key": hashlib.sha256(triton_key().encode()).hexdigest(),
                     "ptxas": ptx},
          "faiss": {"version": faiss.__version__}, "python": sys.version.split()[0], "numpy": np.__version__,
          "libs": libs, "strict": strict, "code": code_hashes(eng)}
    _FP_STATIC[di] = fp
    return fp


ENV_PREFIXES = ("CUBLAS", "NVIDIA_", "TORCH_", "PYTORCH_", "TRITON_", "CUDA_", "TWINFLAT_", "V9_", "LD_PRELOAD")
ENV_EXCLUDE = ("CUDA_VISIBLE_DEVICES", "CUDA_CACHE_PATH", "TRITON_CACHE_DIR", "TRITON_HOME", "TRITON_DUMP_DIR")
ENGINE_SETTINGS = ("TOPK_KERNEL", "PRECISION", "FUSED_FALLBACK", "BATCH", "LOWP_ROWS_MIN", "CH_MAX", "FUSED_BN",
                   "SHAPE_W0", "SHAPE_W0_SMALL", "SHAPE_SMALL_ROWS", "SHAPE_GUARD", "MAX_K", "MEM_FRACTION",
                   "LOWP_COPY", "TIE_ORDER", "BOUND", "MARGIN", "MARGIN_MULT", "REPLICA_MODE")


def _val(x):
    """a deterministic text for a setting (never an object repr with a memory address)"""
    if isinstance(x, (str, int, float, bool)) or x is None:
        return repr(x)
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(_val(v) for v in x) + "]"
    if isinstance(x, dict):
        return "{" + ", ".join(f"{_val(k)}: {_val(v)}" for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))) + "}"
    s = str(x)
    return type(x).__name__ + ("" if " at 0x" in s else f"({s})")


def _dynamic_fp():
    import torch
    m = torch.backends.cuda.matmul
    st = {"allow_tf32": bool(m.allow_tf32),
          "allow_fp16_reduced_precision_reduction": bool(m.allow_fp16_reduced_precision_reduction),
          "allow_bf16_reduced_precision_reduction": bool(m.allow_bf16_reduced_precision_reduction),
          "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
          "float32_matmul_precision": torch.get_float32_matmul_precision()}
    try:
        st["preferred_blas_library"] = str(torch.backends.cuda.preferred_blas_library())
    except Exception:  # noqa: BLE001
        st["preferred_blas_library"] = None
    env = {k: v for k, v in sorted(os.environ.items()) if k.startswith(ENV_PREFIXES) and k not in ENV_EXCLUDE
           and not k.startswith("ANCHORK_")}
    mod = _ENGINE.get("mod")
    eng = {k: _val(getattr(mod, k, None)) for k in ENGINE_SETTINGS} if mod is not None else {}
    if mod is not None:
        fk = getattr(mod, "_fk", None)
        eng["_fused"] = _val([(k, getattr(fk, k, None)) for k in ("FA_IMPL", "NSUB", "SUB_MIN", "SPARSE_GR",
                                                                   "CUT_DUAL")]) if fk is not None else None
    return {"torch_state": st, "env": env, "engine": eng}


def _perturb(fp):
    spec = os.environ.get("ANCHORK_VERDICTS_PERTURB", "")
    for path in [s for s in spec.split(",") if s]:
        cur = fp
        parts = path.split("/")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = f"{cur.get(parts[-1])}+perturbed"
    return fp


def fingerprint(dev):
    """the full fingerprint (static part cached per device, state re-read) and its sha256"""
    fp = copy.deepcopy(_static_fp(dev))
    fp.update(_dynamic_fp())
    fp = _plain(_perturb(fp))
    return fp, _sha(fp)


def entry_path(fp, kind, full):
    uid = "".join(c if c.isalnum() or c in "-_" else "_" for c in fp["gpu"]["uuid"]) or "nouuid"
    return os.path.join(store_dir(), uid, f"{kind}-{_sha(full)[:40]}.json")


def read_entry(path, full):
    """(stored verdict or None, reason); any problem is a miss"""
    try:
        with open(path) as f:
            e = json.load(f)
    except FileNotFoundError:
        return None, "absent"
    except Exception as ex:  # noqa: BLE001
        return None, f"unreadable: {type(ex).__name__}"
    try:
        if e.get("schema") != SCHEMA or e.get("kind") != full["kind"]:
            return None, "schema/kind"
        if e.get("fingerprint") != full["fingerprint"]:
            return None, "fingerprint differs"
        if e.get("key") != full["key"]:
            return None, "key differs"
        v = e.get("verdict")
        if not isinstance(v, dict) or e.get("verdict_sha256") != _sha(_body(v)):
            return None, "checksum"
        if not _pass_fields_ok(v):
            return None, "PASS field type"
        return v, "ok"
    except Exception as ex:  # noqa: BLE001
        return None, f"invalid: {type(ex).__name__}"


def write_entry(path, full, verdict):
    """write once: temporary file + fsync + os.link (never a rename over an existing name)"""
    v = _plain(verdict)
    e = {"schema": SCHEMA, "kind": full["kind"], "fingerprint": full["fingerprint"], "key": full["key"],
         "verdict": v, "verdict_sha256": _sha(_body(v)),
         "written": {"pid": os.getpid(), "job": os.environ.get("SLURM_JOB_ID"),
                     "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}}
    tmp = f"{path}.tmp.{socket.gethostname()}.{os.getpid()}.{time.time_ns()}"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp, "w") as f:
            f.write(json.dumps(e, sort_keys=True, indent=1))
            f.flush(); os.fsync(f.fileno())
        try:
            os.link(tmp, path)
            return "written"
        except FileExistsError:
            return "exists"
    except Exception as ex:  # noqa: BLE001
        return f"error: {type(ex).__name__}"
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def stored(dev, kind, key, fn):
    """verdict of probe `kind` with `key` on GPU `dev`: use = the stored verdict under an identical key, else fn()
    (then stored); verify = fn() always, compared with the stored verdict; off = fn()"""
    mode = store_mode()
    if mode == "off":
        return fn()
    t0 = time.perf_counter()
    ev = {"kind": kind, "mode": mode}
    STATS["lookups"] += 1
    try:
        fp, fps = fingerprint(dev)
        full = {"kind": kind, "fingerprint": fp, "key": _plain(key)}
        path = entry_path(fp, kind, full)
        ev["entry"] = os.path.basename(path)
        ev["fingerprint_sha"] = fps[:16]
        old, why = read_entry(path, full)
    except Exception as ex:  # noqa: BLE001
        STATS["errors"] += 1
        ev.update(result="error", error=repr(ex)[:300]); EVENTS.append(ev)
        return fn()
    ev["lookup_s"] = time.perf_counter() - t0
    if mode == "use" and old is not None:
        STATS["hits"] += 1
        ev["result"] = "hit"
        STATS["store_seconds"] += time.perf_counter() - t0
        EVENTS.append(ev)
        return dict(copy.deepcopy(old), store="hit")
    if why not in ("absent", "ok"):
        STATS["invalid"] += 1
        ev["invalid"] = why
    if old is None:
        STATS["misses"] += 1
    t1 = time.perf_counter()
    v = fn()
    ev["probe_s"] = time.perf_counter() - t1
    t2 = time.perf_counter()
    if mode == "verify" and old is not None:
        d = _diff(_body(_plain(old)), _body(_plain(v)))
        STATS["verify_equal" if not d else "verify_different"] += 1
        ev.update(result="verify_equal" if not d else "verify_different", diffs=d)
    else:
        if mode == "verify":
            STATS["verify_unstored"] += 1
        w = write_entry(path, full, v)
        STATS["writes" if w == "written" else "exists" if w == "exists" else "errors"] += 1
        ev.update(result="miss", write=w)
    STATS["store_seconds"] += ev["lookup_s"] + (time.perf_counter() - t2)
    EVENTS.append(ev)
    return dict(v, store=ev["result"])


def _store_for(shard):
    return lambda kind, key, fn: stored(shard.dev, kind, key, fn)


# ── probes (v9_calib, with the store) ─────────────────────────────────────────────────────────────────────────────
def probe_heights(mod, shard):
    """calib_probe.probe_shard with the v8 height set; PASS over the launched heights (>= mod.LOWP_ROWS_MIN)"""
    import calib_probe as cp
    import torch
    check_modules()
    key = (torch.cuda.get_device_name(shard.dev), shard.DP, getattr(shard, "prec", None),
           shard.__class__.__name__, CUBLAS_ROWS_V8)
    if key in _CACHE:
        return dict(_CACHE[key], cached=True, seconds=0.0)
    saved_rows, saved_cache = cp.CUBLAS_ROWS, cp._CACHE
    cp.CUBLAS_ROWS, cp._CACHE = CUBLAS_ROWS_V8, {}
    try:
        p = cp.probe_shard(shard, store=_store_for(shard) if store_mode() != "off" else None)
    finally:
        cp.CUBLAS_ROWS, cp._CACHE = saved_rows, saved_cache
    rmin = int(getattr(mod, "LOWP_ROWS_MIN", 1))
    for c in p["cublas"]:
        c["launched"] = c["rows"] >= rmin
    launched = [c for c in p["cublas"] if c["launched"]]
    one = [c for c in p["cublas"] if c["rows"] == 1]
    p["PASS_raw"] = p["PASS"]
    p["PASS"] = bool(all(c["PASS"] for c in launched) and p["triton"]["PASS"])
    p["heights_probed"] = [c["rows"] for c in p["cublas"]]
    p["rows_min_launched"] = rmin
    p["one_row"] = ({"PASS": one[0]["PASS"], "F_eff": one[0]["F_eff"], "launched": False,
                     "note": "never launched: low-precision score GEMMs are padded to >= LOWP_ROWS_MIN rows"}
                    if one else None)
    _CACHE[key] = {k: v for k, v in p.items() if k not in ("seconds", "cached")}
    return p


_GCACHE = {}


def probe_graph_passb(mod, shard):
    """(c) Assumption 1 for graphcanon._fbg on this shard's padded dimension, block widths of the fused path"""
    import importlib
    import torch
    import triton
    import fused_probe_b as FPB
    import a1probe as A1
    check_modules()
    gc = importlib.import_module(mod.__name__ + ".graphcanon")
    fk = mod._fk
    bns = tuple(sorted(({mod.effective_block(shard.N, k, mod.FUSED_BN) for k in range(1, 129)}
                        & set(fk.FA_TMA_BY_BN)) | set(getattr(gc, "CANON_WIDTHS", ())), reverse=True))   # r9
    key = (torch.cuda.get_device_name(shard.dev), shard.DP, bns, gc.FB_WARPS, gc.FB_STAGES, gc.GR,
           torch.__version__, triton.__version__)
    if key in _GCACHE:
        return dict(_GCACHE[key], cached=True, seconds=0.0)
    t0 = time.perf_counter()

    class GProbe(FPB.BProbe):
        def fb_sparse(self, cfg, q, X, thr, scale, rows, blocks, BN):
            qq = q if scale == 1.0 else -q                 # exact: the accumulator of -q is minus that of q
            return gc.probe_fbg_call(qq.contiguous(), X, thr, rows, blocks, BN, X.shape[0])

    T, ex = A1.build_tests(shard.DP, "fp16", 24)

    def run():
        cells = []
        with torch.cuda.device(shard.dev):
            P = GProbe(str(shard.dev), fk=fk)
            for BN in bns:
                v = P.fcell("fb_sparse", {"num_warps": gc.FB_WARPS, "num_stages": gc.FB_STAGES}, shard.DP, 256,
                            max(32768, (len(T) + 1) * 256), T, ex, False, BN)
                v["kernel"] = "graph_fbg"
                c = {k: v.get(k) for k in ("kernel", "PASS", "F_eff", "rounding_mode", "DP", "BN", "fail_reasons",
                                           "hopper_F25_model_bit_mismatches", "launches")}
                if "subnormal" in v:
                    c["subnormal"] = v["subnormal"]
                for k_ in ("subfield", "g3raw"):          # v2p (G3a): informational
                    if k_ in v:
                        c[k_] = v[k_]
                cells.append(c)
        return {"PASS": bool(cells) and all(c["PASS"] for c in cells), "cells": cells, "block_widths": list(bns)}
    if store_mode() == "off":
        out = run()
    else:
        out = stored(shard.dev, "graph_passb", {"DP": shard.DP, "block_widths": list(bns), "FB_WARPS": gc.FB_WARPS,
                                                "FB_STAGES": gc.FB_STAGES, "GR": gc.GR, "M": 256,
                                                "N": max(32768, (len(T) + 1) * 256), "tests": A1.tests_digest(T)}, run)
    out = dict(out, seconds=time.perf_counter() - t0, cached=False)
    _GCACHE[key] = {k: v for k, v in out.items() if k != "seconds"}
    return out


def shape_probe(shard, key, run, A_shape, B_shape, out):
    """v5_calib.shape_probe (call-time GEMM descriptor) behind the store; the key is the engine's descriptor key plus
    the output view's strides and the test-set digest"""
    if store_mode() == "off":
        return v5_calib.shape_probe(shard, key, run, A_shape, B_shape, out)
    import a1probe as A1
    T, _ = v5_calib._tests(A_shape[1])
    k = {"descriptor": [str(x) for x in key], "A_shape": list(A_shape), "B_shape": list(B_shape),
         "out_stride": list(out.stride()), "out_dtype": str(out.dtype), "nrand": v5_calib.NRAND, "seed": 1234,
         "tests": A1.tests_digest(T)}
    return stored(shard.dev, "shape", k, lambda: v5_calib.shape_probe(shard, key, run, A_shape, B_shape, out))


# ── v2p: G1 (emulator score GEMM), G16 (per-tile call shapes), G2 (X5 record) ─────────────────────────────────────
_ECACHE = {}
EMU_PROBE_MIN_FREE = 6 << 30


def _emu_module(mod, shard):
    """(the engine's loaded TieEmu module for this shard's metric, kind) or (None, kind)"""
    l2 = shard.__class__.__name__.endswith("L2")
    if l2:
        return getattr(sys.modules.get(mod.__name__ + ".l2"), "_TIEEMU_L2", None), "l2"
    return getattr(mod, "_TIEEMU", None), "ip"


def probe_emu_gemm(mod, shard):
    """(d) the Assumption-1 verdict of TieEmu's score GEMM on this shard, or None when the shard has no emulator
    (library not loaded, no fp16 copy, EMULATE and TDTR off). Sets nothing; the caller puts it on the shard."""
    import torch
    check_modules()
    em, kind = _emu_module(mod, shard)
    if em is None or shard.prec != "fp16" or getattr(shard, "Xlp", None) is None:
        return None
    if os.environ.get("ANCHORK_EMU_PROBE_FORCE_FAIL", "0") == "1":      # negative test: no store, no launch
        return {"PASS": False, "forced_fail": True, "kernel": emu_probe.KERNELS[kind], "kind": kind, "DP": shard.DP,
                "fail_reasons": ["ANCHORK_EMU_PROBE_FORCE_FAIL"], "seconds": 0.0, "cached": False}
    NC = int(shard.tile_cols)
    ck = (torch.cuda.get_device_name(shard.dev), kind, shard.DP, NC, tuple(emu_probe.config_strs(em, kind)))
    if ck in _ECACHE:
        return dict(_ECACHE[ck], cached=True, seconds=0.0)
    t0 = time.perf_counter()
    free = torch.cuda.mem_get_info(shard.dev)[0] + torch.cuda.memory_reserved(shard.dev) \
        - torch.cuda.memory_allocated(shard.dev)
    if free < EMU_PROBE_MIN_FREE:
        return {"PASS": False, "skipped": f"{free / 2 ** 30:.1f} GiB free: emulator GEMM not probed", "kind": kind,
                "kernel": emu_probe.KERNELS[kind], "DP": shard.DP, "seconds": 0.0, "cached": False}

    def run():
        return emu_probe.probe(em, kind, shard.DP, NC, shard.dev)
    if store_mode() == "off":
        out = run()
    else:
        out = stored(shard.dev, "emu_gemm", emu_probe.key(em, kind, shard.DP, NC), run)
    out = dict(out, seconds=time.perf_counter() - t0, cached=False)
    _ECACHE[ck] = {k: v for k, v in out.items() if k != "seconds"}
    return out


def emu_gemm_audit(mod):
    """after searches (harness): the autotune choices of the engine's emulator kernels against the probed cells"""
    out = {}
    for (name, kind, DP, NC, cfgs), rec in _ECACHE.items():
        em = getattr(mod, "_TIEEMU", None) if kind == "ip" else \
            getattr(sys.modules.get(mod.__name__ + ".l2"), "_TIEEMU_L2", None)
        if em is not None:
            out[f"{kind}_DP{DP}"] = emu_probe.autotune_audit(em, kind, rec)
    return out


def g16_tile_shapes(mod, shard, k=64):
    """(e) GAPS G16: FAISS on ONE column tile, rows zero-padded to each verified height (tdtr.faiss_tiles: the call
    TDTR issues for a flagged tile; not a shape the reference issues), against the FMA chain. Through the shard's
    own FAISS resources (as faiss_tiles does when it has no pool), so no pool memory is taken at calibration."""
    import torch
    td = mod._tdtr
    if not getattr(shard, "tdtr_ok", False) or shard.N <= shard.tile_cols:
        return None
    t0 = time.perf_counter()
    dev, TC, N, tr = shard.dev, shard.tile_cols, shard.N, shard.tile_rows
    nfull = N // TC
    tiles = sorted({0, nfull - 1}) + ([nfull] if N % TC else [])
    heights = sorted(h for h, v in shard.heights.items() if v and h < tr) + [tr]
    g = torch.Generator(device="cpu").manual_seed(1616)
    Xh = shard.Xlp if (getattr(shard, "lowp_exact", False) and shard.prec == "fp16" and shard.Xlp is not None) else None
    rec = {"tiles": tiles, "heights": {}, "pairs": 0}
    saved_pool = getattr(shard, "_tdtr_pool", None)
    if saved_pool is None:
        shard._tdtr_pool = [shard.res]
    try:
        with torch.cuda.device(dev):
            for h in heights:
                ok = True
                for t in tiles:
                    w = min(TC, N - t * TC)
                    kk = min(k, w)
                    sel = (t * TC + torch.randint(0, w, (h,), generator=g)).to(dev)
                    q = shard.X32[sel].clone()
                    qn_ = q.norm(dim=1, keepdim=True)
                    q += torch.randn((h, shard.d), generator=g).to(dev) * qn_ * (0.01 / max(shard.d, 1) ** 0.5)
                    assert td.heights_pad(shard, h) == h, (h, td.heights_pad(shard, h))
                    (Dt, It), = td.faiss_tiles(shard, [(t, q)], kk)
                    rr = torch.arange(h, device=dev).repeat_interleave(kk)
                    cc = It.flatten() + t * TC
                    o = torch.argsort(rr * N + cc)
                    sc = td.canon(shard, td.chain(q, shard.X32, rr[o], cc[o], Xh))
                    ok = ok and bool(torch.equal(sc.view(torch.int32), Dt.flatten()[o].view(torch.int32)))
                    rec["pairs"] += int(len(rr))
                rec["heights"][str(h)] = ok
                if not ok:
                    if h < tr:
                        shard.heights[h] = False            # padded to a larger verified height / a full tile
                    else:
                        shard.tdtr_ok = False                # the full-tile call shape itself differs: no TDTR here
    finally:
        if saved_pool is None:
            shard._tdtr_pool = None
    rec["ok"] = all(rec["heights"].values())
    rec["seconds"] = time.perf_counter() - t0
    return rec


# ---- (d) (port of 's v10_calib (d)): the plain pass A (no TMA) ------------------------------------------------------------------
_PCACHE = {}
PLAIN_WIDTHS = (256, 128, 64, 32, 16)      # every width the one-scan builder (plists.IPBackend) can launch on a plain shard


class _PlainKernels:
    """the package's _fused module as the fused probe sees it on a plain shard: pass-A configuration list = one entry
    (block_max_plain's own configuration at each block width, plain_cfg(DP, BN)), no TMA configurations; everything
    else (pass B _fb_sparse and FB_CONFIGS, work_items, SPARSE_GR, _bk, ...) is the package's"""
    PLAIN = "block_max_plain: plain_cfg(DP, BN)"

    def __init__(self, fk):
        self._fk = fk
        self.FA_CONFIGS = [self.PLAIN]
        self.FA_TMA_CONFIGS = []

    def __getattr__(self, name):
        return getattr(self._fk, name)


def _plain_probe_class():
    import fused_probe_b as FPB

    class PlainProbe(FPB.BProbe):
        """fused_probe_b's probe (readouts, verdict unchanged) with pass A launched exactly as a plain shard launches it"""

        def fa_blockmax(self, cfg, q, X, scale, BN):
            fk = self.fk
            pc = fk.plain_cfg(q.shape[1], BN)
            out = fk.block_max_plain(q, X, X.shape[0], BN, cfg=pc, scale=scale)
            self.asm.setdefault(f"fa_blockmax_plain|{q.shape[1]}|{X.dtype}|{BN}|{pc}", {"note": "plain pass A"})
            return out

        def fa_blockmax_ns(self, cfg, q, X, scale, BN, NS):
            raise RuntimeError("plain pass A: no sub-block epilogue (plain shards use NS = 1)")
    return PlainProbe


def probe_plain_shard(mod, shard):
    """(d) the fused probe on the plain pass A (every block width the shard can dispatch) and pass B"""
    import torch
    import triton
    import fused_calib as FC
    import fused_probe_b as FPB
    fk = mod._fk
    t0 = time.perf_counter()
    xsrc = getattr(shard, "xsrc", None)
    xf32 = bool(xsrc is not None and xsrc.dtype == torch.float32)
    bns = tuple(sorted({b for b in FC.block_widths(mod, shard.N) if b >= 16} | set(PLAIN_WIDTHS), reverse=True))
    cfgs = {int(bn): fk.plain_cfg(shard.DP, bn) for bn in bns}
    key = (torch.cuda.get_device_name(shard.dev), shard.DP, xf32, bns, str(sorted(cfgs.items())),
           str(fk.FB_CONFIGS), torch.__version__, triton.__version__)
    if key in _PCACHE:
        return dict(_PCACHE[key], cached=True, seconds=0.0)
    with torch.cuda.device(shard.dev):
        P = _plain_probe_class()(str(shard.dev), fk=_PlainKernels(fk))
        r = FPB.probe_fused_b(DPS=(shard.DP,), BNS=bns, xf32=(xf32,), shapes=((256, 32768),), nsfn=lambda bn: 1, P=P,
                              log=lambda *a: None)
    out = {"PASS": r["PASS"], "kernel_set": "plain pass A (_fa_blockmax_plain) + pass B (_fb_sparse); no TMA",
           "DP": shard.DP, "xf32": xf32, "block_widths": list(bns), "plain_configs": {str(k): v for k, v in cfgs.items()},
           "cells": r["summary"]["cells"], "pass": r["summary"]["pass"], "by_kernel": r["summary"]["by_kernel"],
           "skipped": r["summary"]["skipped_configs_out_of_resources"],
           "cell_verdicts": [{k: c.get(k) for k in ("kernel", "config", "BN", "PASS", "F_eff", "rounding_mode",
                                                    "fail_reasons", "hopper_F25_model_bit_mismatches")}
                             for c in r["cells"]],
           "seconds": time.perf_counter() - t0, "cached": False}
    _PCACHE[key] = out
    return out


def install(mod):
    if mod in _ORIG:
        return
    orig = mod.calibrate
    _ORIG[mod] = orig
    _ENGINE["mod"] = mod
    _ENGINE["dir"] = os.path.dirname(os.path.dirname(os.path.abspath(mod.__file__)))

    def calibrate(shard, *a, **kw):
        t0 = time.perf_counter()
        s0 = dict(STATS); e0 = len(EVENTS)
        split = {}
        p1 = probe_heights(mod, shard)
        split["heights_s"] = time.perf_counter() - t0
        p2 = None
        t1 = time.perf_counter()
        if mod.TOPK_KERNEL == "fused" and shard.prec in ("fp16", "bf16"):
            tma_error = None
            if getattr(shard, "fa_plain", None) is None:                  # every shard whose TMA pass A runs: as r4
                try:
                    p2 = v6_calib.probe_fused_shard(mod, shard, store=_store_for(shard) if store_mode() != "off" else None)
                except Exception as e:  # noqa: BLE001
                    if mod._alloc_failure(e):
                        raise
                    tma_error = repr(e)[:400]
                    shard._fused_fail(e, "fused build probe")      # -> fa_plain "pending" (FUSED_PLAIN) or fallback
                    p2 = {"PASS": None, "ran": False, "error": tma_error, "fallback": mod.FUSED_FALLBACK,
                          "note": "fused kernels cannot run on this GPU; top-k kernel switched for this shard"}
            else:
                tma_error = (getattr(shard, "fused_tma_error", None) or {}).get("error")
            if getattr(shard, "fa_plain", None) == "pending":       # (d), reached only after a TMA failure
                try:
                    p2 = probe_plain_shard(mod, shard)
                except Exception as e:  # noqa: BLE001
                    if mod._alloc_failure(e):
                        raise
                    shard._fused_fail(e, "plain probe")             # cannot run either -> FUSED_FALLBACK
                    p2 = {"PASS": None, "ran": False, "error": repr(e)[:400], "fallback": mod.FUSED_FALLBACK,
                          "kernel_set": "plain pass A + pass B",
                          "note": "plain fused kernels cannot run on this GPU either; top-k kernel switched"}
                else:
                    if p2["PASS"]:
                        shard.fa_plain = True
                    else:                                           # ran and failed: not used, calibration fails below
                        shard._fused_fail(RuntimeError("plain pass-A probe FAIL (Assumption 1)"), "plain probe")
                p2 = dict(p2, tma_error=tma_error, fa_plain=getattr(shard, "fa_plain", None))
        split["fused_s"] = time.perf_counter() - t1
        p3 = None
        t2 = time.perf_counter()
        if mod.TOPK_KERNEL == "fused" and shard.prec == "fp16" and getattr(shard, "Xlp", None) is not None \
                and (p2 is not None and p2.get("PASS")):
            try:
                p3 = probe_graph_passb(mod, shard)
            except Exception as e:  # noqa: BLE001
                if mod._alloc_failure(e):
                    raise
                p3 = {"PASS": False, "error": repr(e)[:400]}
        split["graph_s"] = time.perf_counter() - t2
        shard.graph_probe = p3                            # graphcanon reads it: no graph without a PASS here
        t3 = time.perf_counter()                          # v2p (G1): the emulator's score GEMM, before any launch
        try:
            if getattr(mod, "NO_FAISS", False):
                raise RuntimeError("no FAISS: the emulator is not used")
            p4 = probe_emu_gemm(mod, shard)
        except Exception as e:  # noqa: BLE001
            if mod._alloc_failure(e):
                raise
            p4 = {"PASS": False, "error": repr(e)[:400]}
        split["emu_gemm_s"] = time.perf_counter() - t3
        shard.emu_gemm_probe = p4                         # the engine's emu_usable() reads it (EMU_GEMM_GUARD)
        fp = orig(shard, *a, **kw)
        fp["emu_gemm_probe"] = p4
        t4 = time.perf_counter()                          # v2p (G16): chain identity at TDTR's per-tile call shapes
        if os.environ.get("ANCHORK_G16", "1") != "0" and not getattr(mod, "NO_FAISS", False):
            try:
                fp["g16_tile_shapes"] = g16_tile_shapes(mod, shard)
            except Exception as e:  # noqa: BLE001
                if mod._alloc_failure(e):
                    raise
                fp["g16_tile_shapes"] = {"ok": False, "error": repr(e)[:400]}
                shard.tdtr_ok = False
            if fp.get("tdtr") is not None:
                fp["tdtr"]["ok_after_g16"] = bool(shard.tdtr_ok)
        split["g16_s"] = time.perf_counter() - t4
        x5 = dict(fp.get("cublas_ws") or (mod.cublas_determinism() if hasattr(mod, "cublas_determinism") else {}))
        x5["policy"] = os.environ.get("ANCHORK_X5", "warn")       # v2p (G2)
        fp["x5"] = x5
        if not x5.get("documented"):
            mod._log(f"X5: CUBLAS_WORKSPACE_CONFIG not in effect as documented ({x5}); policy {x5['policy']}")
            if x5["policy"] == "require":
                fp["ok"] = False
                fp["fail"] = "x5_cublas_workspace_config"
        fp["asm1_probe"] = p1
        fp["fused_probe"] = p2
        fp["graph_passb_probe"] = p3
        fp["probe_addon"] = "v2p_calib"
        fp["probe_seconds"] = time.perf_counter() - t0 - fp.get("seconds", 0.0)
        split["store_s"] = STATS["store_seconds"] - s0["store_seconds"]
        fp["probe_split"] = split
        fp["probe_store"] = {"dir": store_dir(), "mode": store_mode(),
                             **{k: STATS[k] - s0[k] for k in STATS if k != "store_seconds"},
                             "events": EVENTS[e0:]}
        if store_mode() != "off":
            try:
                fp["probe_store"]["fingerprint_sha"] = fingerprint(shard.dev)[1]
            except Exception as e:  # noqa: BLE001
                fp["probe_store"]["fingerprint_sha"] = repr(e)[:200]
        fp["probe_tests"] = p1.get("tests")
        if (not p1["PASS"]) or (p2 is not None and p2.get("PASS") is False):
            fp["ok"] = False
            fp["fail"] = "assumption1_probe"
        return fp
    mod.calibrate = calibrate
    mod.SHAPE_PROBE = shape_probe
    me = (os.path.abspath(__file__), "install")
    if me not in list(mod.WORKER_INIT):
        mod.WORKER_INIT = list(mod.WORKER_INIT) + [me]
