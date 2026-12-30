# Spica

Spica searches a collection of vectors on NVIDIA GPUs and returns the top K neighbours in a fixed order. Two vectors can have the same score even when their identifiers differ. The order in which workers merge those vectors can then change the answer. Spica gives callers a choice of how to resolve ties.

| Order | Use it when | Result |
| --- | --- | --- |
| Canonical | The same query must give the same bytes across splits | Round the exact score once to float32, then prefer the smaller identifier on ties |
| Compatibility | Stored results must agree with an existing FAISS index | Reproduce the pinned FAISS 1.8.0 selection order under the [reference conditions](docs/engine.md) |

Spica uses a tensor-core scan to find candidates. A bound on the score error keeps all candidates that can reach the top K, including ties at the boundary. Spica then computes the scores of those candidates at the required precision.

This repository accompanies *Spica: Split-Invariant Exact Nearest-Neighbour Search at Tensor-Core Speed*. It contains the search package, a portable reference, static checks of the selector and measurements from the study.

## Check the paper results on a CPU

Use Python 3.10 or later. These commands need only the standard library and read the measurements in this checkout.

```bash
git clone https://github.com/melchiaaronzedek/spica.git
cd spica
python3 artifact/reference.py
python3 artifact/test_replay.py
python3 artifact/replay.py --out reproduced
python3 artifact/plot.py reproduced/scaling.svg
```

The [reproduction guide](docs/reproduction.md) maps the nine CSV files to the paper and explains how to verify the numbers. The first example shows why rounding can change which neighbour wins. The [measurement notes](docs/measurements.md) explain the two FAISS baselines, the large-K timings and the comparison with Sirius.

![Time for 10,000 Deep queries at K = 100 and 1,000, with 125 million vectors total or 41.7 million per GPU](docs/scaling.svg)

## Search on a GPU

Use Linux with Python 3.10 to 3.12. The canonical package pins PyTorch 2.6.0 and Triton 3.2.0. Install it in a fresh environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/quickstart.py
```

The example below puts two identical vectors on opposite sides of another vector. The inner products tie, so canonical order returns identifiers 0 and 2.

```python
import numpy as np
import spica

x = np.array([[1, 0], [0, 1], [1, 0]], dtype=np.float32)
q = np.array([[1, 0]], dtype=np.float32)
index = spica.Index(2, metric="ip")
index.add(x)
scores, ids = index.search(q, 2)
assert ids.tolist() == [[0, 2]]
assert scores.tolist() == [[1.0, 1.0]]
```

Use `metric="l2"` for squared Euclidean distance. The first search compiles kernels and tests the arithmetic conditions on the GPU. The [engine guide](docs/engine.md) covers compatibility mode, multiple GPUs, memory use and installation checks.

## What the release covers

The Python interface supports canonical search on one or more local GPUs and compatibility search on one GPU. It packages the search engine from the scaling study with local import and library handling. The multi-node measurements come from a separate distributed harness. The repository includes the measurements and analysis for those experiments. It omits cluster launchers, the distributed harness and the original vector collections.

- [Run the selector checks](docs/engine.md#selector-checks) with a CPU and the CUDA 12.4 compiler.
- [Inspect the measured results](artifact/data) or [read the analysis](artifact/replay.py).
- [Cite the software](CITATION.cff). The [MIT license](LICENSE) and [third-party notices](NOTICE) cover the implementation and its dependencies as described there.

Spica 0.1.1 corresponds to engine snapshot `e03d95087a23634d`. See the [release notes](CHANGELOG.md) for the differences between the packaged code and the experiments.
