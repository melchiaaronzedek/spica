"""python examples/quickstart.py"""
import numpy as np

import spica

rng = np.random.default_rng(0)
x = rng.standard_normal((1_000_000, 128), np.float32)
q = rng.standard_normal((16, 128), np.float32)

index = spica.Index(128, metric="ip")          # gpus=[0, 1] splits the vectors over two GPUs
index.add(x)
D, I = index.search(q, 10)                     # the first search compiles the kernels and runs the start-up probes
print(I[0], D[0])
