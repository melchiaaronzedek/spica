"""worker of the process replica mode (_mp.py): one GPU (CUDA_VISIBLE_DEVICES set by the parent), the
package loaded from its directory under the parent's module name, a single-GPU GpuIndexFlatIP over the index in the
parent's shared memory. Requests over a multiprocessing.connection socket:
  ("init", xshm, N, d, settings, inits)  ("ready", k, diff)  ("search", qshm, n, d, Dshm, Ishm, k, a, b, diff)
  ("settings", diff)  ("settled", k)  ("state", k)  ("dispatch_state",)  ("call", name, args, kwargs, diff)  ("quit",)
  python _mp_worker.py PKGDIR MODNAME HOST:PORT AUTHKEY_HEX"""
import importlib.util
import os
import sys
import time
import traceback
from multiprocessing import resource_tracker, shared_memory
from multiprocessing.connection import Client

import numpy as np


def _load(pkgdir, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(pkgdir, "__init__.py"),
                                                  submodule_search_locations=[pkgdir])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _attach(name, cache):
    if name not in cache:
        s = shared_memory.SharedMemory(name=name)
        try:                                  # the parent owns (and unlinks) every block
            resource_tracker.unregister(s._name, "shared_memory")
        except Exception:  # noqa: BLE001
            pass
        cache[name] = s
    return cache[name]


def _small(st):
    out = {}
    for k, v in (st or {}).items():
        if isinstance(v, (bool, int, float, str, type(None))):
            out[k] = v
        elif isinstance(v, dict) and len(v) <= 64:
            out[k] = {str(kk): vv for kk, vv in v.items() if isinstance(vv, (bool, int, float, str, type(None)))}
    return out


def main():
    pkgdir, name, addr, key = sys.argv[1], sys.argv[2], sys.argv[3], bytes.fromhex(sys.argv[4])
    host, port = addr.rsplit(":", 1)
    conn = Client((host, int(port)), authkey=key)
    import torch
    conn.send(("hello", os.environ.get("CUDA_VISIBLE_DEVICES"), "GPU-" + str(torch.cuda.get_device_properties(0).uuid),
               os.getpid()))
    mod = None
    g = None
    shm = {}
    while True:
        msg = conn.recv()
        op = msg[0]
        if op == "quit":
            break
        try:
            if op == "init":
                _, xname, N, d, snap, inits = msg
                mod = _load(pkgdir, name)
                from importlib.util import spec_from_file_location, module_from_spec
                for i, (path, fn) in enumerate(inits):
                    sp = spec_from_file_location(f"_twinflat_worker_init_{i}", path)
                    m = module_from_spec(sp); sp.loader.exec_module(m)
                    getattr(m, fn)(mod)
                from importlib import import_module as _im
                mpm = _im(name + "._mp")
                mpm.apply_settings(mod, snap)
                mod.REPLICA_MODE = "thread"             # a worker is a single-GPU index
                xs = _attach(xname, shm)
                X = np.ndarray((N, d), dtype=np.float32, buffer=xs.buf)
                g = mod.GpuIndexFlatIP(d, [0])
                mod.IndexFlatIP.add(g, X)               # no copy (contiguous float32)
                conn.send(("ok", os.getpid()))
            elif op == "ready":
                _, k, diff = msg
                mpm.apply_settings(mod, diff)
                g._ready(k)
                cal = g.calibration[0] if g.calibration else None
                conn.send(("ready", g.mode, _small_cal(cal)))
            elif op == "settings":
                mpm.apply_settings(mod, msg[1])
                conn.send(("ok",))
            elif op == "search":
                _, qn, n, d, dn, inn, k, a, b, diff = msg
                mpm.apply_settings(mod, diff)
                Q = np.ndarray((n, d), dtype=np.float32, buffer=_attach(qn, shm).buf)
                Dv = np.ndarray((n, k), dtype=np.float32, buffer=_attach(dn, shm).buf)
                Iv = np.ndarray((n, k), dtype=np.int64, buffer=_attach(inn, shm).buf)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                D, I = g.search(Q[a:b], k)
                Dv[a:b] = D; Iv[a:b] = I
                torch.cuda.synchronize()
                conn.send(("ok", time.perf_counter() - t0, _small(g.last_stats)))
                for nm in [x for x in shm if x not in (qn, dn, inn, xname)]:   # buffers the parent replaced
                    try:
                        shm.pop(nm).close()
                    except Exception:  # noqa: BLE001
                        pass
            elif op == "settled":
                conn.send(("ok", bool(g._twin_settled(msg[1]))))
            elif op == "dispatch_state":
                conn.send(("ok", {str(k): v for k, v in g.dispatch_state().items()}))
            elif op == "state":
                k = msg[1]
                sh = (g._shards or [None])[0]
                key = mod._emu_bucket(k)
                conn.send(("ok", {} if sh is None else {
                    "tdtr_choice": sh.tdtr_choice.get(key), "all_state": sh.all_state.get(key),
                    "tdtr_verified": sh.tdtr_verified.get(key), "emu_choice": sh.emu_choice.get(key),
                    "dispatch": {str(kk): v for kk, v in g.dispatch_state().items()},
                    "shape_events": list(getattr(mod, "SHAPE_EVENTS", []))}))
            elif op == "call":
                _, fn, args, kw, diff = msg
                mpm.apply_settings(mod, diff)
                res = getattr(g, fn)(*args, **kw)
                conn.send(("ok", res, _small(g.last_stats)))
            else:
                conn.send(("err", f"unknown op {op}"))
        except BaseException:  # noqa: BLE001
            conn.send(("err", traceback.format_exc()))
    for s in shm.values():
        try:
            s.close()
        except Exception:  # noqa: BLE001
            pass
    conn.close()


def _small_cal(cal):
    if not cal:
        return cal
    out = {}
    for k, v in cal.items():
        if isinstance(v, (bool, int, float, str, type(None))):
            out[k] = v
        elif isinstance(v, dict):
            out[k] = {str(kk): vv for kk, vv in v.items() if isinstance(vv, (bool, int, float, str, type(None), list, dict))}
    return out


if __name__ == "__main__":
    main()
