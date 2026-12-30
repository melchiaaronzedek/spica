"""Spica: exact top-K search on GPUs with a fixed output order.

    import spica
    index = spica.Index(d, metric="ip")        # or metric="l2"
    index.add(x)                               # float32 array of shape (n, d), any number of calls
    D, I = index.search(q, k)

Canonical order (the default) rounds the exact score once to float32 and breaks ties by the smaller identifier. The result
depends on the vectors, the queries and k alone, so it is the same for any split over GPUs. Compatibility order returns
the bytes of FAISS 1.8.0 on the same GPU and needs that FAISS build (see README)."""
import importlib.util as _ilu
import os as _os
import sys as _sys
import threading as _threading

__version__ = "0.1.1"
__all__ = ["Index", "load", "has_compat", "__version__"]

_os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")      # read by cuBLAS when CUDA starts: fixed split of its work
_ENGINE = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "_engine")
_LOCK = _threading.RLock()
_ORDERS = {"canonical": "canonical", "compat": "faiss"}


def _module(name, path, search=None):
    spec = _ilu.spec_from_file_location(name, path, submodule_search_locations=search)
    mod = _ilu.module_from_spec(spec)
    _sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        _sys.modules.pop(name, None)
        raise
    return mod


def load(order="canonical"):
    """The engine module with the given output order. It has the interface of the faiss module for flat indexes:

        engine = spica.load("compat")
        index = engine.index_cpu_to_all_gpus(engine.IndexFlatIP(d), ngpu=1)

    The order is a setting of the module, so use Index to work with both orders in one program."""
    if order not in _ORDERS:
        raise ValueError("order must be 'canonical' or 'compat'")
    with _LOCK:
        mod = _sys.modules.get("twinflat")
        if mod is None:
            pkg = _os.path.join(_ENGINE, "twinflat")
            mod = _module("twinflat", _os.path.join(pkg, "__init__.py"), [pkg])
            _module("v2p_calib", _os.path.join(_ENGINE, "addon", "v2p_calib.py")).install(mod)
        elif not _os.path.abspath(mod.__file__ or "").startswith(_ENGINE + _os.sep):
            raise ImportError(f"another module named twinflat is loaded: {mod.__file__}")
        if order == "compat" and mod.NO_FAISS:
            raise RuntimeError(f"compatibility order is not available: {mod._plat.REASON}")
        mod.TIE_ORDER = _ORDERS[order]
    return mod


def has_compat():
    """True if compatibility order can run in this installation"""
    return not load().NO_FAISS


def _array(a, d, name):
    import numpy as np
    if hasattr(a, "detach"):                                      # a torch tensor
        a = a.detach().cpu().numpy()
    a = np.asarray(a)
    if a.ndim != 2 or a.shape[1] != d:
        raise ValueError(f"{name} must have shape (n, {d}), got {a.shape}")
    if a.dtype.kind not in "fiub":
        raise TypeError(f"{name} must hold real numbers, got {a.dtype}")
    return np.ascontiguousarray(a, dtype=np.float32)


class Index:
    """Exact flat index on one or more GPUs.

    d       dimension
    metric  "ip" (inner product, larger is better) or "l2" (squared Euclidean distance, smaller is better)
    order   "canonical" or "compat"
    gpus    a GPU number, or a list of them. With several GPUs the vectors are split into contiguous parts, one per GPU.
            The answer does not depend on the split. Compatibility order runs here on one GPU.

    Inputs are converted to float32 before anything else, so float64 inputs are rounded first."""

    def __init__(self, d, metric="ip", order="canonical", gpus=0):
        if metric not in ("ip", "l2"):
            raise ValueError("metric must be 'ip' or 'l2'")
        if order not in _ORDERS:
            raise ValueError("order must be 'canonical' or 'compat'")
        self.d, self.metric, self.order = int(d), metric, order
        if self.d < 1:
            raise ValueError("d must be positive")
        self.gpus = [int(g) for g in (gpus if isinstance(gpus, (list, tuple)) else [gpus])]
        if not self.gpus or len(set(self.gpus)) != len(self.gpus):
            raise ValueError("gpus must name at least one GPU, each of them once")
        if order == "compat" and len(self.gpus) > 1:
            raise ValueError("compatibility order runs on one GPU in this class")
        self._parts, self._shards, self._starts = [], None, None
        self.ntotal = 0
        self.last_stats = []

    def add(self, x):
        """Append vectors. Their identifiers continue from ntotal. The GPU copy is built at the next search."""
        x = _array(x, self.d, "x")
        if len(x):
            self._parts.append(x.copy())
            self.ntotal += len(x)
            self._shards = None

    def reset(self):
        self._parts, self._shards, self.ntotal = [], None, 0

    def _build(self, eng):
        import numpy as np
        X = self._parts[0] if len(self._parts) == 1 else np.concatenate(self._parts)
        self._parts = [X]
        g = min(len(self.gpus), len(X))
        b = [len(X) * i // g for i in range(g + 1)]
        shards = []
        for dev, lo, hi in zip(self.gpus, b, b[1:]):
            host = (eng.IndexFlatIP if self.metric == "ip" else eng.IndexFlatL2)(self.d)
            ix = eng.index_cpu_to_gpu(eng._faiss.StandardGpuResources(), dev, host)
            ix.add(X[lo:hi])
            shards.append(ix)
        self._shards, self._starts, self._warm = shards, b[:-1], set()

    def search(self, q, k):
        """(D, I): scores (float32) and identifiers (int64), both of shape (len(q), k), best first. If k is larger than
        the number of vectors, the rest of a row holds the identifier -1."""
        import numpy as np
        q = _array(q, self.d, "q"); k = int(k)
        if k < 1:
            raise ValueError("k must be positive")
        worst = -np.inf if self.metric == "ip" else np.inf
        if not len(q) or not self.ntotal:
            return np.full((len(q), k), worst, np.float32), np.full((len(q), k), -1, np.int64)
        with _LOCK:                                               # the order is a setting of the engine module
            eng = load(self.order)
            if self._shards is None:
                self._build(eng)
            if len(self._shards) == 1:
                D, I = self._shards[0].search(q, k)
                self.last_stats = [getattr(self._shards[0], "last_stats", None)]
                return np.asarray(D, np.float32), np.asarray(I, np.int64)
            out, err = [None] * len(self._shards), []

            def run(i):
                try:
                    out[i] = self._shards[i].search(q, k)
                except BaseException as e:  # noqa: BLE001
                    err.append(e)
            if k not in self._warm:                               # first call: compile and probe one GPU at a time
                for i in range(len(out)):
                    run(i)
                self._warm.add(k)
            else:
                th = [_threading.Thread(target=run, args=(i,)) for i in range(len(out))]
                [t.start() for t in th]; [t.join() for t in th]
            if err:
                raise err[0]
            self.last_stats = [getattr(s, "last_stats", None) for s in self._shards]
            return merge([(D, np.where(np.asarray(I) >= 0, np.asarray(I, np.int64) + lo, -1))
                          for (D, I), lo in zip(out, self._starts)], k, self.metric)


def merge(parts, k, metric="ip"):
    """The first k entries in canonical order of the lists of disjoint parts, each a pair (D, I) with global identifiers"""
    import numpy as np
    D = np.concatenate([np.asarray(p[0], np.float32) for p in parts], 1)
    I = np.concatenate([np.asarray(p[1], np.int64) for p in parts], 1)
    o = np.lexsort((I, -D if metric == "ip" else D, I < 0), axis=1)[:, :k]
    return np.take_along_axis(D, o, 1), np.take_along_axis(I, o, 1)
