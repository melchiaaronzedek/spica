"""Merge two canonical shard results on a CPU. Only NumPy and Spica are needed."""
import numpy as np
from spica import merge

# Worker A owns rows 0 and 1. Worker B owns rows 2 and 3.
a = (np.array([[1, 0]], dtype="float32"), np.array([[0, 1]], dtype="int64"))
b = (np.array([[1, 0]], dtype="float32"), np.array([[2, 3]], dtype="int64"))
for parts in ([a,b], [b,a]):
    scores, ids = merge(parts, 2, "ip")
    assert scores.tolist() == [[1.0, 1.0]]
    assert ids.tolist() == [[0, 2]]
print("Both shard orders produce", scores.tolist(), ids.tolist())
