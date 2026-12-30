"""Re-rank the Spica and FAISS candidate union in fp64 and retain differing row numbers."""
import argparse
import json
from pathlib import Path
import numpy as np
from vectors import matrix


def check(x, q, answer, reference, metric, device="cpu"):
    import torch
    rows, k = answer.shape
    if rows != len(q) or reference.shape != (rows,k+8) or min(rows,k) < 1:
        raise ValueError("Supply Spica K and FAISS K+8 identifiers for the same queries")
    if x.shape[1] != q.shape[1] or metric not in ("ip","l2"):
        raise ValueError("Check metric and dimensions")
    for ids in (answer,reference):
        if ids.dtype.kind != "i" or ids.min() < 0 or ids.max() >= len(x):
            raise ValueError("Expected complete, zero-based identifier arrays")
    different, tied, reordered = [], [], []
    for start in range(0,rows,256):
        end = min(start+256,rows)
        ids = np.concatenate([answer[start:end],reference[start:end]],axis=1)
        base = torch.as_tensor(x[ids],device=device,dtype=torch.float64)
        query = torch.tensor(q[start:end],device=device,dtype=torch.float64)[:,None,:]
        keys = (base-query).square().sum(-1) if metric == "l2" else -(base*query).sum(-1)
        keys = keys.cpu().numpy()
        if not np.isfinite(keys).all():
            raise ValueError("Nonfinite score")
        for offset,(ii,values) in enumerate(zip(ids,keys)):
            row = start+offset
            positions = np.unique(ii,return_index=True)[1]
            order = positions[np.lexsort((ii[positions],values[positions]))]
            if len(order) < k+1:
                raise ValueError("Too few distinct candidates")
            ranked = ii[order[:k]]
            if values[order[k]] - values[order[k-1]] <= 1e-12:
                tied.append(row)
            elif set(ranked) != set(answer[row]):
                different.append(row)
            if not np.array_equal(ranked,answer[row]):
                reordered.append(row)
    return dict(rows=rows, k=k, metric=metric, device=device, excluded_boundary=tied,
                changed_set=different, changed_list=reordered)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base","queries","spica","faiss","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--metric",choices=("ip","l2"),required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    with np.load(a.spica,allow_pickle=False) as mine, np.load(a.faiss,allow_pickle=False) as ref:
        result = check(matrix(a.base),matrix(a.queries),mine["I"],ref["I"],a.metric,a.device)
    with a.out.open("x") as f:
        json.dump(result,f,indent=2)
    for name,values in result.items():
        print(name,len(values) if isinstance(values,list) else values)
