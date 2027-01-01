# Spica

[![Zenodo DOI 10.5281/zenodo.25794172](https://zenodo.org/badge/DOI/10.5281/zenodo.25794172.svg)](https://doi.org/10.5281/zenodo.25794172) · [Cite Spica](#cite-spica) · [Download the research artifact](https://zenodo.org/records/25794172)

Spica uses NVIDIA tensor cores to accelerate exact nearest-neighbour search. On one H200, the median speed-up over FAISS across eight collections was **24.6× in canonical order** and **13.4× in FAISS compatibility order**. The test used 512 queries for the ten nearest neighbours.

![Speed-up over FAISS on eight collections, from 13.4× to 31.8× in canonical order and 6.6× to 20.8× in compatibility order](docs/speed.svg)

[Use the Python library](docs/library.md) · [Reproduce the paper](docs/reviewer.md) · [Run distributed search](docs/distributed.md) · [View all eight measurements](artifact/data/breadth.json)

## Search time on multiple GPUs

On eight H200 GPUs, Spica searched **one billion Deep vectors** for the 100 nearest neighbours of 10,000 queries. In canonical order, the batch took **0.706 seconds**, 21.4× faster than sharded FAISS. In compatibility order, Spica was **17.0× faster** than sharded FAISS and reproduced the scores and ordered identifiers from matched FAISS on all 10,000 queries.

| Deep vectors | H200 GPUs | Neighbours | Canonical | Compatibility | Matched FAISS | Sharded FAISS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 billion | 8 | 100 | **706.47 ms** | 893.37 ms | 15,210.11 ms | 15,150.02 ms |
| 125 million | 16 | 100 | **46.99 ms** | 130.74 ms | 1,034.31 ms | 1,044.96 ms |
| 125 million | 16 | 1,000 | **231.86 ms** | 512.00 ms | 2,226.35 ms | 3,822.68 ms |

Times cover the full batch of 10,000 queries, including host transfers, with the index already in GPU memory. Matched FAISS runs the same tile searches and the reference merge. Sharded FAISS searches one index per GPU and merges the local answers.

The [distributed driver](experiments/distributed.py) uses one process per GPU. The Python library also runs on a single machine. The [one-billion-vector results](artifact/data/layouts.json), [scaling results](artifact/data/scaling.json) and [timing breakdown](docs/measurements.md) let you check the comparisons without a cluster.

## How Spica saves work

Spica scans the vectors on tensor cores and uses a bound on the score error to discard candidates that cannot reach the top K. It recomputes the remaining scores at the required precision. The bound keeps ties at the cutoff, so the caller can choose how to order them.

| Order | Use it when | Result |
| --- | --- | --- |
| Canonical | The same query must give the same bytes across splits | Round the exact score once to float32, then prefer the smaller identifier on ties |
| Compatibility | Stored results must agree with an existing FAISS index | Reproduce the pinned FAISS 1.8.0 selection order under the [reference conditions](docs/engine.md) |

This repository accompanies *Spica: Split-Invariant Exact Nearest-Neighbour Search at Tensor-Core Speed*. The [reviewer guide](docs/reviewer.md) maps the experiments to all 14 figures and 19 tables, with separate instructions for checking archived results and running new searches.

## Check the paper results on a CPU

Use Python 3.10 or later. These commands need only the standard library and read the measurements in this checkout.

```bash
git clone https://github.com/melchiaaronzedek/spica.git
cd spica
python3 artifact/review.py
```

This command verifies the files and writes 15 CSVs and two charts under `reproduced/`. Look for **49 of 51** correct precision choices and **72 of 72** recovery trials with identical answers. The [reviewer guide](docs/reviewer.md) explains how to recompute the cost model, draw the paper figures and check new results against the independent oracle. The [measurement notes](docs/measurements.md) explain the two FAISS baselines, the large-K timings and the comparison with Sirius.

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

Use `metric="l2"` for squared Euclidean distance. To search your own arrays, time a batch or add new vectors, follow the [library examples](docs/library.md). The first search compiles kernels and tests the arithmetic conditions on the GPU. The [engine guide](docs/engine.md) covers compatibility mode, multiple GPUs, memory use and installation checks.

## What the release covers

The Python interface supports canonical search on one or more local GPUs and compatibility search on one GPU. It packages the search engine from the scaling study with local import and library handling. The checkout adds [torchrun experiments](docs/distributed.md) for both orders and FAISS, plus [drivers for recovery, appends and precision](docs/experiments.md). The wheel contains the canonical library. Supply your own vector collections and third-party baselines for fresh measurements. The archived timings and validation counts support offline review without those dependencies.

- [Run the selector checks](docs/engine.md#selector-checks) with a CPU and the CUDA 12.4 compiler.
- [Inspect the measured results](artifact/data) or [read the analysis](artifact/replay.py).
- The [MIT license](LICENSE) and [third-party notices](NOTICE) cover the implementation and its dependencies as described there.

Spica 0.1.1 corresponds to engine snapshot `e03d95087a23634d`. See the [release notes](CHANGELOG.md) for the differences between the packaged code and the experiments.

## Cite Spica

For the code and measurements used in the study, cite the [Zenodo research artifact](https://doi.org/10.5281/zenodo.25794172). GitHub’s **Cite this repository** button uses the same five authors and DOI from [CITATION.cff](CITATION.cff).

> Melchi Aaron Zedek Kukkala, Aritra Das, Suvadeep Das, Ajay Kumar, and Pankaj Kumar Dalela. *Spica: Split-Invariant Exact Nearest-Neighbour Search at Tensor-Core Speed — Research Artifact*. Version 1.0.0, Zenodo, 2026. [doi:10.5281/zenodo.25794172](https://doi.org/10.5281/zenodo.25794172)

The archive bundles Python package **0.1.1** with the measurements, start-up analysis and Deep1B verification files. See [how to replay the archived results](docs/reviewer.md#zenodo-archive). If you use a later GitHub revision, record its commit alongside the DOI.
