# Run a distributed search

[distributed.py](../experiments/distributed.py) accepts torchrun ranks on one or more nodes. It loads contiguous shards, runs searches, records per-rank times and writes answer arrays on rank 0. The study used homogeneous H200 GPUs. Start with two GPUs and deterministic input before moving to the full collections.

## Prepare the inputs

Run from the checkout root. These two commands require NumPy and run on the CPU. If you already created `reproduced/ties` in the [library example](library.md), reuse it and skip the first command.

```bash
python experiments/vectors.py reproduced/ties --metric ip
python experiments/distributed.py --base reproduced/ties/base.npy \
  --queries reproduced/ties/queries.npy --metric ip --nq 512 --ks 10,100 \
  --role canonical --out reproduced/trial --validate-only
```

The last line should read `canonical ip 1048576 512 96 [10, 100]`. Validation checks the input shape and requested counts. A GPU run also checks tile geometry, software versions and device support.

Supply row-major `.npy` arrays or use binary matrices with a little-endian uint32 row count and dimension followed by row-major values. Use `.fbin` or `.f32bin` for float32 inner products and `.u8bin` for integer squared L2. To test L2, generate a separate directory with `--metric l2`, then change both input paths and the metric below. The distributed L2 test uses uint8 coordinates in up to 128 dimensions. For real-valued L2 use the canonical library.

## Run the four methods

Use the [editable FAISS installation](engine.md#compatibility-order) with GPU FAISS 1.8.0, PyTorch 2.6.0, Triton 3.2.0 and NCCL. Run the following Bash block inside an allocation with two visible GPUs. Use a new output directory for a different input, split or repetition.

```bash
set -e
trial=reproduced/trial
inputs=(--base reproduced/ties/base.npy --queries reproduced/ties/queries.npy
        --metric ip --nq 512 --ks 10,100 --out "$trial")
for role in sharded matched compat canonical
do
  torchrun --standalone --nproc-per-node=2 experiments/distributed.py \
    "${inputs[@]}" --role "$role"
done
for k in 10 100
do
  python experiments/compare.py "$trial/answers/faissb_k$k.npz" \
    "$trial/answers/twinb_k$k.npz"
done
```

Expect 512 equal rows for both K values. The compatibility role checks the warm and timed calls against the matched reference, so run `matched` first. Each NPZ contains float32 scores in `D` and int64 identifiers in `I`. The filename tokens follow the experimental code.

| Role | Calculation | Answer file for K = 100 |
| --- | --- | --- |
| `sharded` | A FAISS index per GPU followed by a merge | `shards/k100.npz` |
| `matched` | FAISS searches on reference tiles followed by the pinned selection merge | `answers/faissb_k100.npz` |
| `compat` | Spica in compatibility order | `answers/twinb_k100.npz` |
| `canonical` | Spica with a single rounding and identifier tie-break | `answers/twinc_k100.npz` |
| `direct` | A single FAISS index on one GPU | `answers/single_um_k100_all.npz` |

For a small index that fits in device memory, add the direct check in the same shell.

```bash
torchrun --standalone --nproc-per-node=1 experiments/distributed.py \
  "${inputs[@]}" --role direct
python experiments/compare.py "$trial/answers/faissb_k100.npz" \
  "$trial/answers/single_um_k100_all.npz"
```

The direct role needs space for the full index. Use a separate directory for a prefix trial and pass `--prefix 2048` to the comparator only when the first 2,048 queries agree in identity and order. The comparator fails on a changed score bit, a changed identifier or an unexpected shape. Test canonical results against [the independent oracle](experiments.md) or another canonical split. A different FAISS tie order can be valid.

## Recreate the study design

* For Figure 8, use the first 10,000 public Deep queries, `--ks 10,100,1000` and W = 1, 2, 4, 8, 16 GPUs. Strong scaling uses `--n 125000000`. Weak scaling uses `--n $((125000000 * W / 3))` with W set in Bash. Use the matched series for the figure.
* For Tables 4 and S8, use Deep1B with `--metric ip` or BIGANN 1B with `--metric l2` and `--n 1000000000`. The layouts are one node with eight GPUs, two with four apiece and three with four apiece. The canonical L2 query batch defaults to 2,500. Set `V21_BATCH` to record an alternative.
* For uneven partitions, use a positive weight per rank, for example `--tile-split 1,2` for two ranks. Keep at least one tile on every rank. Apply the same weights to the matched and compatibility runs. For the older compatibility path, add `--two-pass` to `compat` in a fresh trial after running the reference there.
* Run three independent trials. Inspect `cells[].e2e.median_s` in the JSON for the role and take the median of the three values. The default includes seven timed calls after warm-up. Some compatibility paths extend warm-up to settle the selection policy. Keep the host-to-host timings separate from GPU-resident measurements.

For two nodes with four allocated GPUs apiece, give both nodes the same checkout, input paths and shared output directory. Set `MASTER_ADDR` and `MASTER_PORT` to the rendezvous address and port, and `NODE_RANK` to 0 or 1. Run the command once per node for the same role, waiting for both to finish before advancing. This example assumes the input paths point to the Deep collection.

```bash
torchrun --nnodes=2 --nproc-per-node=4 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  experiments/distributed.py --base "$BASE" --queries "$QUERIES" \
  --metric ip --n 125000000 --nq 10000 --ks 10,100,1000 \
  --role matched --out "$TRIAL"
```

Keep GPU allocations and visibility under the control of your scheduler. Large runs need space for the resident shards, scratch buffers, answer arrays and the accumulated reference files. Compare the measured hardware, input counts and software versions in the JSON before comparing times with [the saved study](reproduction.md).
