"""md5 pins of every file the guarantee rests on that the engine hash rule does not
read. The rule covers twinflat/*.py, twinflat/*.cu, tieemu/*.py, tieemu/*.cu; this file
is twinflat/_pins.py, so the pins are inside the hash, and the package checks them when it loads the files:

  addon/, probes/    the probe add-on: its verdicts license pass 1 (accumulator heights, GEMM descriptors, fused
                     kernels, graph pass B) and the emulator's score GEMM (PROOF 3.3 hypothesis (A))
  faissprops/        the cudaGetDeviceProperties cache that FAISS's own tile geometry reads (PROOF_DELTA R8)
  *.so               the CUDA libraries built from the hashed .cu files (the chain kernel and both selectors)
  theory/            the worst-case budget read by BOUND = "theory"

Paths are relative to the engine directory (the parent of twinflat/). Plain python, no torch: importable before
torch and testable on a CPU. check() never raises; the callers decide what a mismatch means (twinflat/__init__.py:
PINS = "enforce" | "record" | "off").
"""
import hashlib
import os
import sys

PINS = {
    "addon/v2p_calib.py": "327840c5ec2e381275f8f7d793988157",
    "probes/a1probe.py": "2d3e05b3e4dbfba48ace29ec9318297b",
    "probes/calib_probe.py": "fc7868c376a3ec7be96b773c01f0e1bb",
    "probes/emu_probe.py": "3dee9578079b2a3266b679e83d1fe8c2",
    "probes/fused_calib.py": "129223f9258a3ac54450cccbfe693c5d",
    "probes/fused_probe_b.py": "6a2c57cee5062c48110f8bdf04af32b7",
    "probes/fused_probe.py": "fa385c34759e5eedfab864340b14f7ab",
    "probes/triton_probe.py": "298f77c4011ab377cccbc738759703ab",
    "probes/v5_calib.py": "04e5755d8959f8b09dce6989d73013b7",
    "probes/v6_calib.py": "c6474bae0f8fb6a28031c1c5552b2edf",
    "faissprops/faissprops.c": "8efde6f20c1ec0e7ed1cfec2dd2df485",
    "faissprops/libfaissprops.so": "a80cc3164a84ee2003ce01495ca6f224",
    "twinflat/libtdtr.so": "3f9fd2873483771fd35ca2698ed5710f",
    "tieemu/libtieemu.so": "a0766d1e3ea6db18bc60ef8ae05c5bf8",
    "tieemu/libtieemu_l2.so": "0836a52ee176594f512c37db368a9115",
    "theory/bounds.py": "8d322e7e065bfbb5d519dd352c88a084",
    "theory/tree_bound.py": "b9a137b336f087f0f0c6f479c7f834c9",
}
SHIM = ("faissprops/libfaissprops.so", "faissprops/faissprops.c")
LIB_ENV = {"TDTR_LIB": "twinflat/libtdtr.so", "TIEEMU_LIB": "tieemu/libtieemu.so",
           "TIEEMU_L2_LIB": "tieemu/libtieemu_l2.so"}
ENGINE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MD5 = {}


def _md5(rel):
    if rel not in _MD5:
        try:
            h = hashlib.md5()
            with open(os.path.join(ENGINE_DIR, rel), "rb") as f:
                for blk in iter(lambda: f.read(1 << 20), b""):
                    h.update(blk)
            _MD5[rel] = h.hexdigest()
        except OSError as e:
            _MD5[rel] = f"unreadable: {e.__class__.__name__}"
    return _MD5[rel]


def check(names=None):
    """{"ok", "files", "bad": {relative path: md5 found}} for the pinned files `names` (default: all). Each file is
    read once per process."""
    if names is None:
        from . import _platform
        names = [n for n in PINS if _platform.USE_FAISS or not (n.endswith(".so") or n.startswith("faissprops/"))]
    names = list(names)
    bad = {n: _md5(n) for n in names if _md5(n) != PINS.get(n)}
    return {"ok": not bad, "files": len(names), "bad": bad}


def _same(a, b):
    try:
        return os.path.realpath(a) == os.path.realpath(b)
    except (OSError, TypeError):
        return False


def _src(fn):
    code = getattr(fn, "__code__", None)
    return getattr(code, "co_filename", None) or getattr(sys.modules.get(getattr(fn, "__module__", None)), "__file__", None)


_PROBE_NAMES = tuple(os.path.basename(n)[:-3] for n in PINS if n.startswith("probes/"))
_HOOKS = {}


def hooks(pkg):
    """Are the probe hooks installed on the package module `pkg` the pinned files of this engine directory?
    calibrate (the add-on wraps it), SHAPE_PROBE, and every probe module of the pinned names that this process has
    imported must come from ENGINE_DIR/addon or ENGINE_DIR/probes; a library path overridden by environment
    (TDTR_LIB, TIEEMU_LIB, TIEEMU_L2_LIB) must be the pinned file. No add-on at all (the engine's own calibrate,
    SHAPE_PROBE None) is fine: nothing outside the hash is in use then. Returns {"ok", "bad": [..]}.
    Cached on the identity of the hooks, the loaded probe modules and the three environment values, so a repeated
    call is a few dictionary lookups (no file-system access)."""
    key = (id(getattr(pkg, "calibrate", None)), id(getattr(pkg, "SHAPE_PROBE", None)),
           tuple(id(sys.modules.get(n)) for n in _PROBE_NAMES), tuple(os.environ.get(e) for e in LIB_ENV))
    hit = _HOOKS.get(id(pkg))
    if hit is not None and hit[0] == key:
        return hit[1]
    bad = []
    own = os.path.abspath(pkg.__file__)
    addons = [os.path.join(ENGINE_DIR, n) for n in PINS if n.startswith("addon/")]
    for name in ("calibrate", "SHAPE_PROBE"):
        fn = getattr(pkg, name, None)
        if fn is None:
            continue
        src = _src(fn)
        if src is None or not (_same(src, own) or any(_same(src, a) for a in addons)):
            bad.append(f"{name} from {src}")
    for n in PINS:
        if n.startswith("probes/"):
            m = sys.modules.get(os.path.basename(n)[:-3])
            f = getattr(m, "__file__", None) if m is not None else None
            if m is not None and not _same(f, os.path.join(ENGINE_DIR, n)):
                bad.append(f"module {os.path.basename(n)[:-3]} from {f}")
    for env, rel in LIB_ENV.items():
        v = os.environ.get(env)
        if v and not _same(v, os.path.join(ENGINE_DIR, rel)):
            bad.append(f"{env}={v}")
    out = {"ok": not bad, "bad": bad}
    _HOOKS[id(pkg)] = (key, out)
    return out


def verdict(pkg):
    """files + hooks, for the calibration record and the enforce test"""
    f, h = check(), hooks(pkg)
    return {"ok": f["ok"] and h["ok"], "files": f["files"], "bad_files": f["bad"], "bad_hooks": h["bad"]}
