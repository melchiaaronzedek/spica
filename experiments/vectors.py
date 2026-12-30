"""Readers for the study's float32 and byte matrices, plus NumPy arrays."""
from pathlib import Path
import numpy as np


def matrix(filename):
    path = Path(filename)
    if path.suffix == ".npy":
        a = np.load(path, mmap_mode="r", allow_pickle=False)
    else:
        if path.suffix not in {".u8bin", ".fbin", ".f32bin"}:
            raise ValueError("Expected .npy, .fbin, .f32bin or .u8bin")
        dtype = np.dtype("u1" if path.suffix == ".u8bin" else "<f4")
        n, d = map(int, np.fromfile(path, dtype="<u4", count=2))
        if path.stat().st_size != 8 + n*d*dtype.itemsize:
            raise ValueError("Binary header and file size disagree")
        a = np.memmap(path, dtype=dtype, mode="r", offset=8, shape=(n, d))
    if a.ndim != 2 or min(a.shape) == 0 or a.dtype not in (np.float32, np.uint8):
        raise ValueError("Use a nonempty two-dimensional float32 or uint8 matrix")
    return a


def read_rows(path, a, b):
    m = matrix(path)
    if not 0 <= a < b <= len(m):
        raise ValueError("Requested rows outside the matrix")
    return np.array(m[a:b], dtype=np.float32, order="C", copy=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Write a deterministic synthetic input with cross-tile ties.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--metric", choices=["ip", "l2"], default="ip")
    parser.add_argument("--n", type=int, default=1048576)
    parser.add_argument("--nq", type=int, default=512)
    args = parser.parse_args()
    if not 1 <= args.nq <= args.n // 2:
        parser.error("Need at least two base rows per query")
    args.output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    d = 96 if args.metric == "ip" else 128
    x = np.lib.format.open_memmap(args.output/"base.npy", mode="w+", shape=(args.n, d),
                                 dtype=np.float32 if args.metric == "ip" else np.uint8)
    for i in range(0, len(x), 65536):
        block = x[i:i+65536]
        if args.metric == "ip":
            # Signed binary coordinates give exact unit-scale dot products and tied maxima.
            block[:] = (2*rng.integers(0, 2, block.shape, dtype=np.int16)-1)/16
        else:
            block[:] = rng.integers(0, 256, block.shape, dtype=np.uint8)
    x[-args.nq:] = x[:args.nq]
    x.flush()
    np.save(args.output/"queries.npy", x[:args.nq])
