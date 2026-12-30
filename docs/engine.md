# Search and validation

## Inputs and outputs

Pass two-dimensional arrays with one vector per row. The index converts coordinates to float32. Use finite inputs and scores within the representable range. A call to `add` appends vectors, numbered from zero in insertion order. The next search builds the GPU copies. Scores have type float32 and identifiers have type int64. Both arrays have shape `(number_of_queries, k)`. A missing neighbour has identifier −1 and score −∞ for inner product or +∞ for squared L2.

Canonical order sorts by descending inner product or ascending squared distance, then by ascending identifier. The fast integer L2 path uses values from 0 to 255 in up to 128 dimensions. Real-valued L2 uses a separate path. Allow space for the fp32 and fp16 copies of the index, about six bytes per coordinate, plus workspaces, output and runtime allocations. The first call includes compilation and calibration. Inspect `index.last_stats` after a search to see which path ran.

To split an index across two local GPUs, use `spica.Index(d, metric="ip", gpus=[0, 1])`. The wrapper searches contiguous ranges and merges the results on the host. A caller who uses `spica.merge` directly must supply global identifiers.

## Compatibility order

The wheel contains the canonical package. Use an editable install from a trusted checkout for compatibility order. The checkout includes compiled libraries and their sources. Compare the checkout with the [manifest](../MANIFEST.sha256) before loading those libraries.

```bash
sha256sum -c --quiet MANIFEST.sha256
conda env create -f environment.yml
conda activate spica
python -m pip install --no-deps -e .
SPICA_FAISS=require python -c 'import spica; print(spica.has_compat())'
```

Set `SPICA_FAISS` before importing the engine. The value `off` disables FAISS, `auto` detects the libraries and `require` fails on a missing dependency. Use `spica.Index(d, metric="ip", order="compat")` with a single GPU. The high-level wrapper rejects a list of multiple GPUs for this order.

The reference uses GPU FAISS 1.8.0 with fixed arithmetic and tile geometry. The paper covers inner products and integer squared L2 within the stated exact accumulation bounds. A distributed split must keep whole tiles on workers of one GPU type and software stack. The arithmetic probes apply to the tested shapes and hardware. A different build needs its own checks.

For K = 1, a thread keeps its first maximum, the warp compares pairs and the block keeps the first winning warp. The merge preserves the original lane positions. The winning key must beat the empty sentinel, and tied winning keys must have identical bits. For integer L2, the merge negates both distance and identifier. [The scalar example](../artifact/reference.py) models the merge after the correct tile winners have been restored.

## Installation checks

Run these commands in the installed environment. The CPU suite checks loading, pinned files, ties, unequal splits and output bytes. The GPU suite needs an allocated GPU. Two-device cases skip when the second GPU is unavailable.

```bash
python -m pip install pytest
CUDA_VISIBLE_DEVICES="" SPICA_FAISS=off python -m pytest -q tests
python -m pytest -q -m gpu tests
spica-check --n 100000 --nq 128 --ks 1,10,100 --json check.json
spica-check --gpus 0,1 --ks 1,10,100
```

The command compares canonical results with the portable PyTorch implementation. It also compares compatibility results with FAISS on the first GPU when available. Use `SPICA_FAISS=require` to insist on that comparison. A mismatch gives exit status 1. The optional `--require-fast` flag also treats a slow path as a failure. The checker supports inner product and byte-valued integer L2. Its synthetic inputs include duplicates.

The portable program also accepts local NumPy arrays. Use `--metric l2int` for integer squared L2. Its JSON includes local filenames and machine metadata. Review it before sharing.

```bash
python -m spica.canon_portable --device cpu --metric ip --x base.npy --q queries.npy --ks 1,10 --out reference.json
```

## Selector checks

Use Linux, Python with NumPy, and the CUDA 12.4 toolkit with `nvcc` and `cuobjdump`. Set `CUDA_HOME` to its installation directory. The script compiles PTX and performs static analysis on the CPU. It runs the stages in sequence and stops on failure.

```bash
bash selector_check/run_all.sh
(cd selector_check && python3 tools/summary.py)
```

The final check covers 42 FAISS kernels and 14 Spica merges for K ≥ 2. It checks all 336 planted faults, the L2 operand test, the warp networks and three negative controls. The four K = 1 FAISS specializations compare identifiers. The verifier expects those four exceptions in `selector_check/out/h3_check.txt`. The unmodified L2 analysis is a diagnostic. The analysis used for the count allows the addition that forms the distance key and checks its two operands independently.

The CUDA libraries target the original build. To compile for a different target, inspect `src/spica/_engine/tieemu/build.sh`, `build_l2.sh` in the same folder and `src/spica/_engine/twinflat/build_tdtr.sh`. The original build uses architecture 90. For an RTX A6000 use `TIEEMU_ARCH=86` and `TDTR_ARCH=86`. A rebuild changes the library digests. Validate the build and review the corresponding entries in `twinflat/_pins.py` before use. Keep the original release for comparison.
