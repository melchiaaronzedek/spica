"""Self-join on a TwinFlat index (experimental; C1 + C2 of lit/HIGHK_SPEED_RESEARCH.md section 6).

    out = self_join(gpu_index, [0.9, 0.95, 0.99], nq=None, symmetric=True)
    lims, D, I = out[0.9]

For every threshold t, out[t] is byte for byte what gpu_index.range_search(X[:nq], t) returns, where X is the
index's own fp32 array (queries = the first nq index rows): every pair (i, j) with FAISS-GPU-bit score >= t
(float64 comparison), rows in order, inside a row best first, equal scores by ascending id.

C1 (multi-threshold): one pass at t_min = min(t). Each batch's exact pairs (>= t_min) are sorted once; the pairs
    >= t are an order-preserving subset of them (same scores, same order), so every threshold is served by a filter.
C2 (upper triangle): the exact score is the sequential FMA chain acc = fma(q_k, x_k, acc) (calibrate() checks that
    this is FAISS's bit pattern on the GPU: fma_ok). fma is commutative in its multiplicands (one rounding of the
    exact product a*b = b*a), so chain(x_i, x_j) == chain(x_j, x_i) bit for bit, and for i, j < nq the pair (j, i)
    is in the answer exactly when (i, j) is, with the same score. Query batch [b0, b1) is therefore scored only
    against columns [b0, N): the diagonal block [b0, b1)^2 directly in both orientations, columns >= nq directly,
    and every pair (i, j) with b1 <= j < nq is mirrored to (j, i) for j's batch (a later batch, which does not score
    columns < its own b0). The low-precision prefilter is certified per row and orientation, so the upper pass
    finds every pair; the mirror never decides membership. Without fma_ok (re-score by SGEMM), or with a ragged last
    column tile that calibrate() did not verify (its pairs take FAISS's own bits there), symmetric=False.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .core import order_pairs

FUSED_MAX_PAIRS_PER_ROW = 4096  # THR_KERNEL = "auto": self_join uses the fused filter (warp compaction) below this
                                # estimated pairs/row (measured faster than cuBLAS at 121-294 pairs/row, d = 96 / 512)
MIRROR_GPU_BYTES = 40 << 30      # mirrored pairs kept on the GPU up to this many bytes, then on the host
COPY_THREADS = 16                # host threads for the final concatenation (numpy copies release the GIL)


def _concat(pieces, dtype, total):
    """np.concatenate(pieces).astype(dtype) with a parallel copy into one preallocated array"""
    out = np.empty(total, dtype)
    offs = np.zeros(len(pieces) + 1, np.int64)
    np.cumsum([len(p) for p in pieces], out=offs[1:])

    def cp(i):
        out[offs[i]:offs[i + 1]] = pieces[i]
    with ThreadPoolExecutor(COPY_THREADS) as ex:
        list(ex.map(cp, range(len(pieces))))
    return out


def self_join(gi, thresholds, nq=None, symmetric=True, stats=None):
    tf = sys.modules[__package__]               # the package this module belongs to (settings are read live)
    ts = sorted({float(t) for t in thresholds})
    tmin = ts[0]
    shards = gi._ready(1)
    if shards is None:
        raise RuntimeError("self_join needs the TwinFlat path")
    sh = shards[0]
    X = gi._array()
    N = len(X)
    nq = N if nq is None else int(nq)
    Q = X[:nq]
    if symmetric and not (sh.fma_ok and tf.RESCORE in ("auto", "fma")):
        symmetric = False                       # re-score by SGEMM: symmetry of the bits is not established
    if symmetric and not sh.col_tail_ok and sh.col_tail < sh.N:
        symmetric = False                       # unverified ragged tile: its pairs take FAISS's bits (search()), which
                                                # the mirror would copy to the transposed pairs (whose tile is verified)
    B = tf.BATCH
    nb = -(-nq // B)
    thr_kernel_saved = tf.THR_KERNEL
    if tf.THR_KERNEL == "auto" and nq:
        dens = gi._pairs_per_row(Q[:min(nq, 256)], tmin, shards)
        if dens < FUSED_MAX_PAIRS_PER_ROW:
            tf.THR_KERNEL = "triton"
    try:
        return _join(tf, sh, Q, N, nq, ts, tmin, symmetric, B, nb, stats)
    finally:
        tf.THR_KERNEL = thr_kernel_saved


def _join(tf, sh, Q, N, nq, ts, tmin, symmetric, B, nb, stats):
    st = {}
    t_start = time.perf_counter()
    pieces = {t: ([], [], []) for t in ts}      # per t: per-batch row counts, columns (int32), scores
    mirror = [[] for _ in range(nb)]            # per destination batch: (row int32 global, col int32, s fp32)
    mbytes = 0
    n_mirrored = 0
    ph = {"search": 0.0, "mirror": 0.0, "merge_sort": 0.0, "d2h": 0.0, "concat": 0.0}
    with torch.cuda.device(sh.dev):
        for bi in range(nb):
            b0, b1 = bi * B, min((bi + 1) * B, nq)
            t0 = time.perf_counter()
            r, c, s, bad = sh.search(Q[b0:b1], 1, tmin, st, want_pairs=True, col0=b0 if symmetric else 0,
                                     sort=False)
            if bool(bad.any()):
                raise ValueError("non-finite or out-of-range query rows")
            if tf.PROFILE:
                torch.cuda.synchronize(sh.dev)
            t1 = time.perf_counter(); ph["search"] += t1 - t0
            if symmetric:
                m = (c >= b1) & (c < nq)
                if bool(m.any()):
                    mr, mc, ms = c[m], r[m] + b0, s[m]          # (j, i, s)
                    o = torch.argsort(mr)
                    mr, mc, ms = mr[o].int(), mc[o].int(), ms[o]
                    dest = torch.arange(bi + 1, nb + 1, device=sh.dev, dtype=torch.int32) * B
                    cut = torch.searchsorted(mr, dest).tolist()
                    keep_gpu = mbytes + 12 * len(mr) <= MIRROR_GPU_BYTES
                    if not keep_gpu:
                        mr, mc, ms = mr.cpu(), mc.cpu(), ms.cpu()
                    mbytes += 12 * len(mr) if keep_gpu else 0
                    n_mirrored += len(mr)
                    lo = cut[0]                                 # == 0: every mirrored row is >= b1
                    for di in range(bi + 1, nb):                # destination batch di holds rows [di*B, (di+1)*B)
                        hi = cut[di - bi]
                        if hi > lo:
                            mirror[di].append((mr[lo:hi], mc[lo:hi], ms[lo:hi]))
                        lo = hi
                if mirror[bi]:
                    inc = mirror[bi]
                    rr = torch.cat([x[0].to(sh.dev, non_blocking=True) for x in inc]).long() - b0
                    cc = torch.cat([x[1].to(sh.dev, non_blocking=True) for x in inc]).long()
                    ss = torch.cat([x[2].to(sh.dev, non_blocking=True) for x in inc])
                    mbytes -= sum(12 * len(x[0]) for x in inc if x[0].is_cuda)
                    mirror[bi] = None
                    r, c, s = torch.cat([r, rr]), torch.cat([c, cc]), torch.cat([s, ss])
                else:
                    mirror[bi] = None
            if tf.PROFILE:
                torch.cuda.synchronize(sh.dev)
            t2 = time.perf_counter(); ph["mirror"] += t2 - t1
            o = order_pairs(r, c, s)
            r, c, s = r[o], c[o], s[o]
            if tf.PROFILE:
                torch.cuda.synchronize(sh.dev)
            t3 = time.perf_counter(); ph["merge_sort"] += t3 - t2
            for t in ts:
                if t == tmin:
                    rt, ct, stt = r, c, s
                else:
                    k = s.double() >= t                          # the contract's comparison, as range_search
                    rt, ct, stt = r[k], c[k], s[k]
                cnt = torch.bincount(rt, minlength=b1 - b0)
                pieces[t][0].append(cnt.cpu().numpy())
                pieces[t][1].append(ct.int().cpu().numpy())
                pieces[t][2].append(stt.cpu().numpy())
            ph["d2h"] += time.perf_counter() - t3
            del r, c, s
    t4 = time.perf_counter()
    out = {}
    for t in ts:
        cnts, cols, scs = pieces[t]
        lims = np.zeros(nq + 1, np.int64)
        np.cumsum(np.concatenate(cnts) if cnts else np.zeros(0, np.int64), out=lims[1:])
        total = int(lims[-1])
        out[t] = (lims, _concat(scs, np.float32, total), _concat(cols, np.int64, total))
        pieces[t] = None
    ph["concat"] = time.perf_counter() - t4
    if stats is not None:
        stats.update(st)
        stats.update(phases_wall=ph, symmetric=symmetric, thresholds=ts, nq=nq, n=N, batch=B,
                     mirrored_pairs=int(n_mirrored), wall_s=time.perf_counter() - t_start,
                     compact=str(tf.COMPACT), compact_default=tf.COMPACT_DEFAULT, thr_kernel=tf.THR_KERNEL,
                     fma_ok=bool(sh.fma_ok))
    return out
