# Spica

Spica is an exact top-K search engine for NVIDIA GPUs. It compares every query with every vector, like
`faiss.IndexFlatIP` and `faiss.IndexFlatL2`, and returns its results in a fixed order.

**Canonical order** is the default. It rounds the exact score once to float32 and breaks ties by the smaller identifier.
The result depends on the vectors, the queries and K alone, so the bytes are the same for any batch size, any split over
GPUs and any supported GPU model.

**Compatibility order** returns the bytes of FAISS 1.8.0 on the same GPU. It needs that FAISS build.

Most of the arithmetic runs in fp16 on the tensor cores. A proven error margin decides which vectors can still reach the
top K, and only these are scored again exactly.

## Install

You need Linux, an NVIDIA GPU of the Hopper (H100, H200) or Ampere (RTX A6000) generation and Python 3.10 to 3.12.

For canonical order, pip is enough:

```
git clone <this repository> spica && cd spica
pip install .
```

For both orders, use conda for FAISS and install the repository in place, because the CUDA libraries of compatibility
order are not part of the pip package:

```
conda env create -f environment.yml
conda activate spica
pip install --no-deps -e .
```

## Use

```python
import spica

index = spica.Index(d, metric="ip")     # or metric="l2" for squared Euclidean distance
index.add(x)                            # float32 array of shape (n, d), any number of calls
D, I = index.search(q, k)               # scores and identifiers, best first
```

`spica.Index(d, gpus=[0, 1])` splits the vectors over two GPUs and returns the same bytes. `spica.Index(d, order="compat")`
selects compatibility order.

The first search of an index compiles kernels and runs probes that check the error margin on your GPU. This takes from ten
seconds to a few minutes. If a probe fails, Spica answers with a slower fp64 search that gives the same result.
`index.last_stats` shows which path answered.

`spica.load("compat")` returns the engine with the interface of the faiss module, for programs that already use FAISS:

```python
faiss = spica.load("compat")
index = faiss.index_cpu_to_all_gpus(faiss.IndexFlatIP(d), ngpu=1)
```

## Check your installation

```
spica-check                    # one GPU
spica-check --gpus 0,1         # the same data split over two GPUs
```

The program compares canonical order with `canon_portable.py`, a separate program in plain PyTorch, and compatibility
order with FAISS if it is installed. It uses random data in which one row in ten is an exact duplicate, or your own files
with `--x` and `--q`. It prints `EQUAL` or `DIFFER` for each configuration.

The tests run with `pytest`. Those that need a GPU are skipped without one.

## Limits

- Inputs are converted to float32. Rows with NaN or infinite entries are outside both contracts, and
  `last_stats` counts them.
- Fast squared L2 needs integers from 0 to 255 and at most 128 dimensions. Other data take the certified fp16 path, or
  the fp64 path if that one cannot run.
- The package pins `torch==2.6.0` and `triton==3.2.0`, the versions it was tested with.
- The index keeps an fp32 and an fp16 copy of the vectors on the GPU, 6 bytes per element.

## The selector check

`bash selector_check/run_all.sh` repeats the static check of the 56 selection and merge kernels that compatibility order
relies on. It runs on the CPU, takes the CUDA 12.4 compiler from `CUDA_HOME` and writes its reports to
`selector_check/out`. `python3 tools/summary.py`, run inside `selector_check`, prints the counts. The four `FAIL` lines
in `out/h3_check.txt` belong to FAISS's kernels for K=1, which also compare identifiers.

## Contents

| Folder | Content |
|---|---|
| `src/spica` | the Python package, the check program and the reference program |
| `src/spica/_engine/twinflat` | the search engine, under its working name |
| `src/spica/_engine/addon`, `probes`, `theory` | the start-up probes and the error bounds |
| `src/spica/_engine/tieemu`, `faissprops` | compatibility order: emulator of FAISS's selection, with FAISS's headers |
| `selector_check` | the static check of the selection kernels |
| `tests`, `examples` | tests and a short example |

`environment.yml` creates the environment for both orders. To rebuild the CUDA libraries, or to build them for another
GPU, set `CUDA_HOME` and run `tieemu/build.sh`, `tieemu/build_l2.sh` and `twinflat/build_tdtr.sh` in `src/spica/_engine`.
On Ampere, set `TIEEMU_ARCH=86` and `TDTR_ARCH=86`. The engine checks the MD5 digests in `twinflat/_pins.py` when it
loads, so a rebuilt library needs its new digest there. `MANIFEST.sha256` lists the digest of all files.

## Licence

MIT, see `LICENSE`. `NOTICE` lists the parts that come from FAISS.
