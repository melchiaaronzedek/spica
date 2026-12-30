"""Search a pair of NumPy matrices. Time warm host-to-host calls on allocated GPUs."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import spica


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("queries", type=Path)
    parser.add_argument("--metric", choices=["ip","l2"], default="ip")
    parser.add_argument("--order", choices=["canonical","compat"], default="canonical")
    parser.add_argument("--gpus", default="0", help="Comma-separated local GPU ordinals")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--warm", type=int, default=7)
    parser.add_argument("--reps", type=int, default=7)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".npz":
        parser.error("Choose a new .npz file")
    x,q = [np.load(f,allow_pickle=False,mmap_mode="r") for f in (args.base,args.queries)]
    if x.ndim!=2 or q.ndim!=2 or x.shape[1]!=q.shape[1] or not len(q):
        parser.error("Expected two matrices with the same number of columns")
    if not 0 < args.k <= len(x) or args.reps < 1 or args.warm < 0:
        parser.error("Check K, warm-ups and repeats")
    index = spica.Index(x.shape[1],metric=args.metric,order=args.order,
                        gpus=[int(i) for i in args.gpus.split(",")])
    index.add(x)
    t = perf_counter()
    scores,ids = index.search(q,args.k)
    print(f"First search {perf_counter()-t:.6f} s")
    for _ in range(args.warm):
        index.search(q,args.k)
    times = []
    for _ in range(args.reps):
        t = perf_counter()
        d,i = index.search(q,args.k)
        times.append(perf_counter()-t)
        if d.tobytes()!=scores.tobytes() or i.tobytes()!=ids.tobytes():
            raise RuntimeError("A repeat differed from the first result")
    np.savez(args.out,D=scores,I=ids,seconds=np.array(times))
    print(f"Median {median(times)*1000:.3f} ms per batch of {len(q)} queries")
    print("First query",list(zip(ids[0,:5].tolist(),scores[0,:5].tolist())))
    print("Worker statistics",index.last_stats)


if __name__=="__main__":
    main()
