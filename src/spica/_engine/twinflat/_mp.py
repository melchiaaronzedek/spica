"""IndexReplicas with ONE WORKER PROCESS PER GPU (REPLICA_MODE = "process", the multi-GPU default).

index_cpu_to_all_gpus(IndexFlatIP, ngpu=G > 1) returns GpuIndexFlatIPMP. Its search() splits the queries exactly as
FAISS's IndexReplicas does (replica_parts: contiguous chunks of ceil(n / G) rows) and each worker answers its chunk
with a single-GPU TwinFlat GpuIndexFlatIP over the whole index (_mp_worker.py; the same package loaded from the same
directory). The answer of each chunk is byte-identical to the GpuIndexFlatIP replica FAISS runs on that chunk (the
single-GPU results: Theorems of the paper, TDTR theorem), so the concatenation is IndexReplicas' answer -- the same
argument as the threaded mode, with no shared state needed for correctness.

Why processes: in one process the replicas' host work (Python, launches, the delegated-row step) serialises on the
GIL and the Triton launch lock; with one process per GPU it runs in parallel. Transfers: the index once into POSIX
shared memory at build (every worker maps it; the parent keeps only that copy); per call the queries are copied into
a shared buffer and each worker writes its D, I rows into shared output buffers (parallel copies, no pickling of
arrays); messages carry only names, row ranges and changed settings.

Settings: the parent's package settings (upper-case module attributes of simple types, also of the tdtr and _fused
modules) are forwarded to the workers with every call when they changed, so module-level switches (TIE_ORDER,
THRESHOLD, AUTO_DISPATCH, ...) act as in the threaded mode. Each worker keeps its own run-time decisions (TDTR
probe, whole-batch state, dispatch floor) for its own chunk.
"""
import os
import secrets
import subprocess
import sys
import threading
import time
import weakref
from multiprocessing import shared_memory
from multiprocessing.connection import Listener

import numpy as np

_SIMPLE = (bool, int, float, str, type(None))


def _simple(v):
    return isinstance(v, _SIMPLE) or (isinstance(v, tuple) and all(isinstance(x, _SIMPLE) for x in v))


def settings_snapshot(pkg):
    """{(module tag, NAME): value} of every upper-case setting of simple type"""
    out = {}
    for tag, m in (("pkg", pkg), ("tdtr", getattr(pkg, "_tdtr", None)), ("fused", getattr(pkg, "_fk", None))):
        if m is None:
            continue
        for k, v in vars(m).items():
            if k[:1].isupper() and k.upper() == k and _simple(v):
                out[(tag, k)] = v
    return out


def apply_settings(pkg, snap):
    mods = {"pkg": pkg, "tdtr": getattr(pkg, "_tdtr", None), "fused": getattr(pkg, "_fk", None)}
    for (tag, k), v in snap.items():
        if mods.get(tag) is not None:
            setattr(mods[tag], k, v)


class _Shm:
    """a named shared-memory block with numpy views (owned by the parent: unlinked on close)"""

    def __init__(self, nbytes):
        self.shm = shared_memory.SharedMemory(create=True, size=max(int(nbytes), 1))
        self.name = self.shm.name
        self.size = self.shm.size

    def view(self, shape, dtype):
        return np.ndarray(shape, dtype=dtype, buffer=self.shm.buf)

    def close(self):
        try:
            self.shm.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.shm.unlink()
        except Exception:  # noqa: BLE001
            pass


def _pcopy(dst, src, parts):
    """dst[a:b] = src[a:b] for every (a, b) in parts, one thread per part (numpy releases the GIL in copies)"""
    if len(parts) <= 1:
        for a, b in parts:
            dst[a:b] = src[a:b]
        return
    th = [threading.Thread(target=lambda a=a, b=b: np.copyto(dst[a:b], src[a:b])) for a, b in parts]
    [t.start() for t in th]; [t.join() for t in th]


def _shutdown(workers, conns, shms, listener):
    for c in conns:
        try:
            c.send(("quit",))
        except Exception:  # noqa: BLE001
            pass
    for p in workers:
        try:
            p.wait(30)
        except Exception:  # noqa: BLE001
            try:
                p.kill()
            except Exception:  # noqa: BLE001
                pass
    for s in shms:
        if s is not None:
            s.close()
    if listener is not None:
        try:
            listener.close()
        except Exception:  # noqa: BLE001
            pass


def make_class(pkg):
    """GpuIndexFlatIPMP bound to the package module `pkg` (works under any module name)"""

    class GpuIndexFlatIPMP(pkg.IndexFlatIP):
        """IndexReplicas twin with one worker process per GPU (see module docstring)"""
        replica_mode = "process"

        def __init__(self, d, devices, parts=()):
            super().__init__(d)
            self.devices = list(devices)
            for p in parts:
                pkg.IndexFlatIP.add(self, p)
            self._w = None
            self.mode = None
            self.calibration = None
            self.last_stats = {}
            self.stats = pkg._new_stats()
            self.worker_info = None
            self._sent = {}

        # ── life cycle ──
        def add(self, x):
            pkg.IndexFlatIP.add(self, x)
            self._drop()

        def reset(self):
            pkg.IndexFlatIP.reset(self)
            self._drop()

        def _drop(self):
            if self._w is not None:
                self._w["fin"]()
            self._w = None
            self.mode = None
            self._sent = {}

        def close(self):
            self._drop()

        def _start(self):
            if self._w is not None:
                return
            t0 = time.time()
            X = self._array()
            N, d = X.shape
            xs = _Shm(N * d * 4)
            xv = xs.view((N, d), np.float32)
            _pcopy(xv, X, [(N * i // 8, N * (i + 1) // 8) for i in range(8) if N * i // 8 < N * (i + 1) // 8])
            self._parts = [xv]                      # the parent keeps only the shared copy
            key = secrets.token_bytes(16)
            # backlog >= workers: with the default backlog (1) simultaneous connects can stall in the kernel's
            # accept queue (seen once at G = 8: one worker blocked in connect for 48 min)
            L = Listener(("127.0.0.1", 0), authkey=key, backlog=len(self.devices) + 8)
            addr = "%s:%d" % L.address
            vis = os.environ.get("CUDA_VISIBLE_DEVICES")
            vis = vis.split(",") if vis else [str(i) for i in range(max(self.devices) + 1)]
            pkgdir = os.path.dirname(os.path.abspath(pkg.__file__))
            worker = os.path.join(pkgdir, "_mp_worker.py")
            procs, conns = [], []
            for dv in self.devices:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=vis[dv])
                procs.append(subprocess.Popen([sys.executable, "-u", worker, pkgdir, pkg.__name__, addr, key.hex()],
                                              env=env))
            for _ in self.devices:
                conns.append(L.accept())
            # accept order != device order: each worker says which device it is
            byvis = {}
            for c in conns:
                hello = c.recv()
                byvis[hello[1]] = (c, hello)
            conns = [byvis[vis[dv]][0] for dv in self.devices]
            info = [byvis[vis[dv]][1] for dv in self.devices]
            snap = settings_snapshot(pkg)
            inits = list(getattr(pkg, "WORKER_INIT", []) or [])
            for c in conns:
                c.send(("init", xs.name, N, d, snap, inits))
            for c in conns:
                r = c.recv()
                if r[0] != "ok":
                    _shutdown(procs, conns, [xs], L)
                    raise RuntimeError(f"worker init failed: {r[1]}")
            self._sent = dict(snap)
            st = {"procs": procs, "conns": conns, "xs": xs, "L": L, "q": None, "D": None, "I": None}
            st["fin"] = weakref.finalize(self, _shutdown, procs, conns, [xs], L)
            self._w = st
            self.worker_info = {"hello": info, "start_s": time.time() - t0}
            pkg._log(f"{N:,} x {d}: {len(self.devices)} worker processes started in {time.time()-t0:.1f}s")

        def _diff(self):
            snap = settings_snapshot(pkg)
            diff = {k: v for k, v in snap.items() if self._sent.get(k, object()) != v or k not in self._sent}
            self._sent = snap
            return diff

        def _ask(self, msgs):
            """send one message per worker (None: skip), receive every reply"""
            conns = self._w["conns"]
            live = []
            for i, m in enumerate(msgs):
                if m is not None:
                    conns[i].send(m); live.append(i)
            out = {}
            err = None
            for i in live:
                try:
                    r = conns[i].recv()
                except EOFError:
                    r = ("err", f"worker {i} died")
                if r[0] == "err":
                    err = err or r[1]
                out[i] = r
            if err:
                raise RuntimeError(f"twinflat worker error:\n{err}")
            return out

        def _ready(self, k):
            if len(self._array()) < pkg.MIN_COLS:
                self.mode = "faiss"
            self._start()
            diff = self._diff()
            r = self._ask([("ready", k, diff)] * len(self.devices))
            modes = [r[i][1] for i in range(len(self.devices))]
            self.mode = modes[0] if len(set(modes)) == 1 else "mixed:" + ",".join(map(str, modes))
            self.calibration = [r[i][2] for i in range(len(self.devices))]
            return self if self.mode == "twinflat" else None

        def _twin_settled(self, k):
            if self._w is None:
                return True
            r = self._ask([("settled", k)] * len(self.devices))
            return all(r[i][1] for i in r)

        def dispatch_key(self, k, n, threshold=None):
            return pkg.GpuIndexFlatIP.dispatch_key(k, n, threshold)

        def dispatch_state(self):
            if self._w is None:
                return {}
            return self._ask([("dispatch_state",)] + [None] * (len(self.devices) - 1))[0][1]

        @property
        def _dispatch(self):
            return self.dispatch_state()

        def _buf(self, name, nbytes):
            b = self._w[name]
            if b is None or b.size < nbytes:
                if b is not None:
                    b.close()
                b = _Shm(int(nbytes * 1.25) + 4096)
                self._w[name] = b
                self._w["fin"].detach()
                self._w["fin"] = weakref.finalize(self, _shutdown, self._w["procs"], self._w["conns"],
                                                  [self._w[x] for x in ("xs", "q", "D", "I")], self._w["L"])
            return b

        def search(self, x, k, *a, **kw):
            t0 = time.perf_counter()
            q = np.ascontiguousarray(x, dtype="float32")
            n = len(q)
            if n == 0:
                self.last_stats = {"queries": 0, "k": k, "path": "empty", "delegated_rows": 0}
                return np.zeros((0, k), np.float32), np.zeros((0, k), np.int64)
            self._start()
            G = len(self.devices)
            d = q.shape[1]
            qb = self._buf("q", n * d * 4)
            Db = self._buf("D", n * k * 4)
            Ib = self._buf("I", n * k * 8)
            qv = qb.view((n, d), np.float32)
            parts = pkg.replica_parts(n, G)
            rng = [(int(p[0]), int(p[-1]) + 1) if len(p) else None for p in parts]
            _pcopy(qv, q, [r_ for r_ in rng if r_ is not None])
            t1 = time.perf_counter()
            diff = self._diff()
            msgs = [("search", qb.name, n, d, Db.name, Ib.name, k, r_[0], r_[1], diff) if r_ else ("settings", diff)
                    for r_ in rng]
            rep = self._ask(msgs)
            t2 = time.perf_counter()
            Dv, Iv = Db.view((n, k), np.float32), Ib.view((n, k), np.int64)
            D = np.empty((n, k), np.float32); I = np.empty((n, k), np.int64)
            live = [r_ for r_ in rng if r_ is not None]
            _pcopy(D, Dv, live); _pcopy(I, Iv, live)
            wall = time.perf_counter() - t0
            self._stats([rep[i] for i in range(G) if rng[i] is not None],
                        [i for i in range(G) if rng[i] is not None], n, k, wall,
                        {"copy_in_s": t1 - t0, "workers_s": t2 - t1, "copy_out_s": time.perf_counter() - t2})
            return D, I

        def _stats(self, reps, idx, n, k, wall, ipc):
            sts = [r[2] for r in reps]
            st = {"queries": n, "k": k, "path": "twinflat (process replicas)", "replica_mode": "process",
                  "wall_s": wall, "ipc": ipc, "worker_wall_s": [r[1] for r in reps]}
            for key in ("delegated_rows", "tie_rows", "candidates", "bad_rows", "pass1_rows", "tdtr_answered_rows",
                        "tdtr_all_answered_rows", "tdtr_all_delegated_rows", "emulated_rows", "fused_overflow_rows",
                        "fused_overflow_rows_delegated", "nonexact_rows") + tuple(pkg.PHASES):
                vals = [s.get(key) for s in sts if isinstance(s.get(key), (int, float))]
                st[key] = sum(vals) if vals else 0
            for key in ("rows_by_path", "faiss_rows_by_reason"):
                agg = {}
                for s in sts:
                    for kx, v in (s.get(key) or {}).items():
                        agg[kx] = agg.get(kx, 0) + v
                st[key] = agg
            st["per_gpu"] = [dict({kx: s.get(kx) for kx in ("rows_by_path", "faiss_rows_by_reason", "delegated_rows",
                                                             "tie_rows", "tdtr_answered_rows", "wall_s", "path",
                                                             "tdtr", "fallback", "score")},
                                  device=int(self.devices[i]), queries=int(s.get("queries", 0)), worker=i)
                             for s, i in zip(sts, idx)]
            st["contract_met"] = all(s.get("contract_met", True) for s in sts)
            for s in sts:
                for kx, v in s.items():
                    if kx.startswith("tdtr_") and isinstance(v, (int, float)) and kx not in st:
                        st[kx] = st.get(kx, 0) + v
            self.last_stats = st
            S = self.stats
            S["queries"] += n; S["searches"] += 1; S["wall_s"] += wall
            for key in ("candidates", "delegated_rows", "tie_rows", "bad_rows", "nonexact_rows"):
                S[key] = S.get(key, 0) + st.get(key, 0)
            for key in ("rows_by_path", "faiss_rows_by_reason"):
                d_ = S.setdefault(key, {})
                for kx, v in st[key].items():
                    d_[kx] = d_.get(kx, 0) + v

        def _call0(self, name, *a, **kw):
            self._start()
            diff = self._diff()
            r = self._ask([("call", name, a, kw, diff)] + [None] * (len(self.devices) - 1))[0]
            self.last_stats = r[2]
            return r[1]

        def range_search(self, x, thresh):
            return self._call0("range_search", np.ascontiguousarray(x, dtype="float32"), thresh)

        def self_join(self, thresholds, nq=None, symmetric=True, stats=None):
            return self._call0("self_join", thresholds, nq=nq, symmetric=symmetric)

        def worker_state(self, k):
            """per worker: its run-time decisions for k (TDTR choice, whole-batch state, dispatch floor)"""
            self._start()
            r = self._ask([("state", k)] * len(self.devices))
            return [r[i][1] for i in range(len(self.devices))]

    return GpuIndexFlatIPMP
