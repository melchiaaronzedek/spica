# Search with Spica

Run the examples from the repository root. For canonical search on Linux, install the package in a Python 3.10–3.12 environment with an NVIDIA GPU. The [engine guide](engine.md) gives the pinned FAISS installation for compatibility order.

```bash
python -m pip install .
python examples/merge_cpu.py
python examples/quickstart.py
```

The first example runs on a CPU and returns identifiers 0 and 2 in either shard order. The second uses CUDA. To try only the merge with NumPy already installed, run `PYTHONPATH=src python examples/merge_cpu.py`.

## Add vectors and query the index

```python
import numpy as np
import spica

x = np.array([[1, 0], [0, 1], [1, 0]], dtype=np.float32)
q = np.array([[1, 0]], dtype=np.float32)
index = spica.Index(d=2, metric="ip", order="canonical", gpus=[0])
index.add(x)
scores, ids = index.search(q, k=2)
assert ids.tolist() == [[0, 2]]
index.add(np.array([[2, 0]], dtype=np.float32))
scores, ids = index.search(q, k=2)
assert index.ntotal == 4 and ids.tolist() == [[3, 0]]
print(scores, ids, index.last_stats)
index.reset()
```

Use one row per vector and the same dimension for the base and query arrays. The library copies the inputs as float32 and assigns consecutive identifiers from zero. Inner product (`ip`) ranks larger scores first. Squared Euclidean distance (`l2`) ranks smaller scores first. Canonical order breaks ties by increasing identifier.

The return values are two arrays of shape `(queries, k)`. Scores use float32 and identifiers use int64. Ignore identifiers of −1 when fewer than K neighbours exist. A call to `add` invalidates the device copies, so the next search rebuilds them. The [append study](experiments.md) measures a separate implementation that searches segments.

## Time your own data

Save the matrices with `np.save` or generate a pair with repeated vectors. The default example creates 1,048,576 rows of dimension 96 and 512 queries. Allow about 385 MiB on disk.

```bash
python experiments/vectors.py reproduced/ties --metric ip
python examples/search_arrays.py reproduced/ties/base.npy reproduced/ties/queries.npy \
  --metric ip --k 10 --gpus 0 --out reproduced/one.npz
```

The first call includes setup. The script then warms the index, reports the median of seven whole batches and checks that the scores and identifiers repeat byte for byte. The NPZ file holds `D` (scores), `I` (identifiers) and `seconds` (one time per batch). Check `last_stats` before attributing a speed-up to a particular kernel. The tiny example above tests tie handling and can use a fallback.

With two allocated GPUs, change the split and compare both results.

```bash
python examples/search_arrays.py reproduced/ties/base.npy reproduced/ties/queries.npy \
  --metric ip --k 10 --gpus 0,1 --out reproduced/two.npz
python experiments/compare.py reproduced/one.npz reproduced/two.npz
```

Expect 512 equal rows in both columns. Device numbers refer to the GPUs visible to the process. The local wrapper merges canonical answers on the host. To combine your own shard results, convert local identifiers to global identifiers before calling [spica.merge](../examples/merge_cpu.py). Preserve −1 for missing entries.

## Match a FAISS deployment

Use the [editable installation](engine.md#compatibility-order) and pass `order="compat"` to the index or `--order compat --gpus 0` to the timing script. Set `SPICA_FAISS=require` before importing Spica. Use the [distributed driver](distributed.md) for tile-preserving splits across GPUs. Compare compatibility answers with the pinned FAISS reference. Canonical answers can differ on ties and rounding boundaries.

If an import fails, check the active interpreter with `python -c 'import spica; print(spica.__file__)'`. If the GPU runs out of memory, reduce the vector count or split the canonical index. Allow space for host copies, about six bytes per coordinate on the GPU, and additional workspace for selection and output.
