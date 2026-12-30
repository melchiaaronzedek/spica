"""Worker for the single-node loss-recovery experiment."""
import os
import time
import traceback


def run(conn, gpu, method, base, query, nq):
    visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    os.environ["CUDA_VISIBLE_DEVICES"] = visible[gpu]
    import numpy as np
    import spica
    import torch
    from vectors import read_rows
    torch.backends.cuda.matmul.allow_tf32 = False
    info = {"gpu": gpu, "method": method, "name": torch.cuda.get_device_name(0)}
    tf = spica.load("canonical")
    Q = read_rows(query, 0, nq)
    d = Q.shape[1]
    path = base
    idx = {}
    conn.send(("ready", info))
    while True:
        msg = conn.recv()
        try:
            if msg[0] == "quit":
                break
            if msg[0] == "reset":                   # drop every piece (coalesce strategy: one new contiguous piece)
                idx.clear(); ix = None
                import gc
                gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
                conn.send(("ok", {"free_gib": torch.cuda.mem_get_info()[0] / 2**30}))
                continue
            if msg[0] == "add":
                t0 = time.perf_counter()
                tread = 0.0
                for (r0, r1) in msg[1]:
                    ta = time.perf_counter()
                    X = np.ascontiguousarray(read_rows(path, r0, r1), dtype=np.float32)
                    tread += time.perf_counter() - ta
                    host = tf.IndexFlatIP(d)
                    ix = tf.index_cpu_to_all_gpus(host, ngpu=1)
                    ix.add(X)
                    idx[r0] = (r1, ix)
                    del X
                torch.cuda.synchronize()
                conn.send(("ok", {"build_s": time.perf_counter() - t0, "read_s": tread,
                                  "free_gib": torch.cuda.mem_get_info()[0] / 2**30}))
            elif msg[0] == "search":
                k, which = msg[1], msg[2]
                out = {}
                t0 = time.perf_counter()
                for r0 in sorted(idx if which is None else which):
                    r1, ix = idx[r0]
                    D, I = ix.search(Q, k)
                    I = np.where(I >= 0, I + r0, I).astype(np.int64)
                    out[r0] = (np.ascontiguousarray(D, np.float32), I)
                conn.send(("ok", {"res": out, "search_s": time.perf_counter() - t0}))
            elif msg[0] == "info":
                conn.send(("ok", info))
        except Exception as e:  # noqa: BLE001
            conn.send(("err", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))
    conn.close()
