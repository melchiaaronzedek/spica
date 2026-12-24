"""One process-wide lock around every Triton kernel launch TwinFlat makes.

Triton 3.2's Autotuner.run keeps per-call state on the shared kernel object: it sets self.nargs at entry, reads it
while it benchmarks a new key (and in config pre-hooks) and sets it to None at exit, on every call. With several GPUs
TwinFlat searches the replicas / shards from one thread per GPU, so while one thread tunes a new key another
thread's call can reset self.nargs, and the first fails with "TypeError: 'NoneType' object is not a mapping"
(_fused._fb_sparse at G = 2 with WARM_KERNELS = False, as the benchmark grid builds).
Build-time pre-tuning (WARM_KERNELS) only covers the keys it happens to launch and can be switched off, so every
launch takes this lock instead.

serialise(module_globals) replaces .run on every Triton kernel object of that module (Autotuner, Heuristics and
plain JITFunction: the launch path kernel[grid](...) looks .run up on the instance) by a wrapper that holds LOCK for
the Python-side launch. Launches are asynchronous, so the GPUs still overlap; the lock covers the host-side dispatch
(which the GIL serialises anyway) and the one-time benchmarking of a new autotune key. With one GPU (one thread) the
lock is never contended. Nothing in Triton itself is changed, and kernels of other packages are not touched.
"""
import threading

LOCK = threading.RLock()


def _wrap(kernel):
    if getattr(kernel, "_twinflat_serialised", False):
        return
    orig = kernel.run

    def run(*args, **kwargs):
        with LOCK:
            return orig(*args, **kwargs)
    kernel.run = run
    kernel._twinflat_serialised = True


def serialise(module_globals):
    """wrap every Triton kernel object found in this module namespace; returns their names"""
    try:
        from triton.runtime.jit import KernelInterface
    except Exception:  # noqa: BLE001  (no Triton: nothing to wrap)
        return []
    names = []
    for name, obj in list(module_globals.items()):
        if isinstance(obj, KernelInterface):
            _wrap(obj)
            names.append(name)
    return names
