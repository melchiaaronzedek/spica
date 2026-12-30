"""Compare ordered answers from the oracle, library example or distributed driver."""
import argparse
import numpy as np


def read(path):
    with np.load(path, allow_pickle=False) as z:
        d, i = z["D"], z["I"]
    if d.ndim != 2 or min(d.shape) == 0 or d.shape != i.shape:
        raise ValueError(f"{path} must contain nonempty, equally shaped D and I matrices")
    if d.dtype != np.float32 or i.dtype != np.int64:
        raise ValueError(f"{path} needs float32 scores and int64 identifiers")
    return d, i


def compare(left, right, prefix=None):
    d, i = read(left)
    f, j = read(right)
    if prefix is None and d.shape != f.shape:
        raise ValueError("Different shapes. Supply --prefix only for an intentional subset")
    if d.shape[1] != f.shape[1] or (prefix is not None and not 1 <= prefix <= min(len(d),len(f))):
        raise ValueError("Check K and prefix length")
    scores = (d[:prefix].view(np.uint32) == f[:prefix].view(np.uint32)).all(axis=1)
    ids = (i[:prefix] == j[:prefix]).all(axis=1)
    return scores, ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument("--prefix", type=int, help="Compare only the first N queries")
    args = parser.parse_args()
    scores, ids = compare(args.left, args.right, args.prefix)
    equal = scores & ids
    print("Prefix" if args.prefix else "Full comparison", len(equal), "queries")
    print("Equal score rows", scores.sum(), "equal identifier rows", ids.sum(), "both", equal.sum())
    if not equal.all():
        print("First differing row (zero-based)", np.flatnonzero(~equal)[0])
        raise SystemExit(1)
