"""Stand-in for the `faiss` module when FAISS is not used (_platform.USE_FAISS is False).

Canonical order needs none of FAISS's output. The engine touches FAISS in three places, which this module covers:
  * a shard creates a StandardGpuResources (here an empty object),
  * IndexFlatIP and IndexFlatL2 hold the data on the host before it goes to the GPU (here a numpy copy),
  * query rows with NaN or infinite entries lie outside the canonical contract. A float64 brute force on the host answers
    them here, and the engine counts them in last_stats["nonexact_rows"].
Whatever needs FAISS's own GPU kernels raises FaissUnavailable."""
import numpy as np

__version__ = "none"
SHIM = True

METRIC_INNER_PRODUCT = 0
METRIC_L2 = 1
DistanceDataType_F32 = 0
IndicesDataType_I64 = 1


class FaissUnavailable(RuntimeError):
    """this build runs without FAISS (canonical order only)"""


def _no(*a, **k):
    raise FaissUnavailable("compatibility order needs the GPU build of FAISS 1.8.0 and the repository installation (see README)")


class StandardGpuResources:
    """placeholder: nothing is allocated"""


class GpuIndexFlatConfig:
    def __init__(self):
        self.device = 0


class GpuDistanceParams:
    def __init__(self):
        _no()


GpuIndexFlatIP = GpuIndexFlatL2 = _no
bfKnn = _no


def cast_integer_to_void_ptr(x):
    _no()


cast_integer_to_float_ptr = cast_integer_to_void_ptr


class _CpuFlat:
    """numpy flat index (float64 brute force); only for rows outside the canonical contract"""

    def __init__(self, d, metric):
        self.d, self.metric_type = int(d), metric
        self._x = np.zeros((0, self.d), np.float32)
        self.ntotal = 0

    def add(self, x):
        x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, self.d)
        self._x = np.concatenate([self._x, x]) if self.ntotal else x.copy()
        self.ntotal = len(self._x)

    def reset(self):
        self._x = np.zeros((0, self.d), np.float32)
        self.ntotal = 0

    def search(self, q, k, D=None, I=None):
        q = np.ascontiguousarray(q, dtype=np.float32).reshape(-1, self.d)
        n, N = len(q), self.ntotal
        Do = np.full((n, k), -np.inf if self.metric_type == METRIC_INNER_PRODUCT else np.inf, np.float32)
        Io = np.full((n, k), -1, np.int64)
        kk = min(k, N)
        step = max(1, (1 << 26) // max(1, N))
        X64 = self._x.astype(np.float64)
        for a in range(0, n, step):
            q64 = q[a:a + step].astype(np.float64)
            with np.errstate(all="ignore"):
                S = q64 @ X64.T
                if self.metric_type == METRIC_L2:
                    S = (q64 * q64).sum(1)[:, None] + (X64 * X64).sum(1)[None, :] - 2.0 * S
                    S = np.where(np.isnan(S), np.inf, S)
                    o = np.argsort(S, axis=1, kind="stable")[:, :kk]
                else:
                    S = np.where(np.isnan(S), -np.inf, S)
                    o = np.argsort(-S, axis=1, kind="stable")[:, :kk]
            Do[a:a + step, :kk] = np.take_along_axis(S, o, 1).astype(np.float32)
            Io[a:a + step, :kk] = o
        if D is not None:
            D[...] = Do
        if I is not None:
            I[...] = Io
        return Do, Io


class IndexFlatIP(_CpuFlat):
    def __init__(self, d):
        super().__init__(d, METRIC_INNER_PRODUCT)


class IndexFlatL2(_CpuFlat):
    def __init__(self, d):
        super().__init__(d, METRIC_L2)


def index_cpu_to_gpu(res, device, index, co=None):
    """the CPU index itself (searched on the host): used only for rows outside the canonical contract"""
    return index


def index_cpu_to_all_gpus(index, co=None, ngpu=-1):
    return index
