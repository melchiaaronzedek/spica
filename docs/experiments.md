# Independent checks and additional experiments

Use the [source installation](engine.md#compatibility-order) from the repository root. The independent CPU test uses NumPy and PyTorch. The remaining examples need allocated GPUs. Use a fresh output directory for a new input or trial.

## Check the canonical answer

```bash
python experiments/oracle/test_crafted.py reproduced/oracle-test --dev cpu
```

This creates six queries with ties and near ties, scans 3,001 vectors and checks K = 10 and 50 against an exhaustive rational calculation. The last line should end in `ALL OK`. The [oracle](../experiments/oracle/oracle1b.py) makes an independent pass over the base vectors and resolves uncertain scores with [exact arithmetic](../experiments/oracle/exact.py).

For an independent check on your data, set `BASE` and `QUERIES` to float32 binary files as described in the [distributed guide](distributed.md). The Bash example uses the first million vectors and first 512 queries. For integer L2, supply byte files and change the metric to `l2`.

```bash
common=(--base "$BASE" --query "$QUERIES" --metric ip --n 1000000 --nq 512 --K 100)
python experiments/oracle/oracle1b.py scan "${common[@]}" \
  --out reproduced/scan --dev cuda
python experiments/oracle/oracle1b.py finalize "${common[@]}" \
  --shards reproduced/scan --outdir reproduced/oracle --name sample --ks 10 100
```

For larger collections, split the scan into disjoint, contiguous `--r0` and `--r1` intervals covering the base exactly once. Give each interval a separate directory, then list all of them after `--shards`. Scan files support resumption, so reusing a directory for different inputs can invalidate the calculation. For a smaller CPU check, use `--dev cpu` and reduce the number of rows.

Run the canonical role with the same files, N, queries and K. Set `TRIAL` to that output directory and check both the scores and the ordering.

```bash
python experiments/compare.py reproduced/oracle/sample_canon_k100.npz \
  "$TRIAL/answers/twinc_k100.npz"
```

## Check a pooled ranking in fp64

Use the [DBpedia split and normalization](measurements.md) for the join study. Prepare answer files for the same query rows with Spica at K and FAISS at K + 8. For example, use K = 100 and 108. Both NPZ files must contain the ordered identifiers in `I`. The query file must contain exactly the probed rows.

```bash
python experiments/check_pool_cases.py
python experiments/pool_check.py --base "$BASE" --queries "$QUERIES" --metric ip \
  --spica spica100.npz --faiss faiss108.npz --out pooled.json
```

The first command checks synthetic examples of changed order, changed membership and a tied cutoff. The second uses PyTorch on a CPU by default. Use `--device cuda` to evaluate the reductions on a GPU as in the study. The checker removes duplicate identifiers and breaks ties by increasing identifier. It excludes gaps of at most 10⁻¹² from the membership count and retains the zero-based row numbers for review. The changed-list count includes membership changes. The comparator examines the candidate pool only. It cannot reconstruct the nine original rows from aggregate counts.

## Precision, appends and range search

For the following inner-product examples use 10 million Deep vectors. The query file must contain at least 6,144 rows because the batch starts at offset 5,632. Use `--qoff 0` if you supply an already extracted batch. The operators also accept local NumPy matrices.

```bash
data=(--base "$BASE" --queries "$QUERIES" --n 10000000 --nq 512 --qoff 5632)
python experiments/append.py "${data[@]}" --ks 10,100 --small screen --out reproduced/appends
python experiments/extensions.py ladder "${data[@]}" --ks 1,10,100,1000 \
  --precs fp16,bf16,tf32,int8,fp8 --out reproduced/ladder
python experiments/extensions.py fp64 "${data[@]}" --ks 10,100 \
  --precs fp16,tf32,fp32 --out reproduced/fp64
python experiments/extensions.py range "${data[@]}" --precs fp16,int8,bf16 --out reproduced/range
python experiments/extensions.py ident "${data[@]}" --ks 1,10,100,1000 --out reproduced/identity
```

* The append driver compares two halves, ten segments and a large base with four small additions against a rebuilt index. Look for `BYTES_EQUAL_REBUILD` and check `append.json`.
* The ladder compares screening precisions with canonical output. Inspect the recorded probe, equality and oracle fields, including errors and rejected settings, before using a time. The fp64 experiment normalizes the original vectors in double precision. Its DGEMM comparison uses a different accumulation order.
* Range search takes the median score of the hundredth neighbour as its threshold. The JSON gives the result counts and the sampled oracle checks. This experiment is separate from the four Sirius thresholds.
* The identity test compares the portable and device implementations. Run on another device with the same inputs to compare digests.
* For the graph experiment, run `python experiments/extensions.py knng --base "$BASE" --queries "$QUERIES" --n 1000000 --nq 512 --qoff 0 --ks 10 --out reproduced/graph`. Use this first on a small prefix because the work grows quadratically. The driver searches the base against itself for K + 1 entries and times GPU FAISS on the same rows.

## Recovery from worker loss

The [recovery test](../experiments/recovery.py) terminates selected child processes that it creates during a call. Use a dedicated allocation and the scheduler's existing `CUDA_VISIBLE_DEVICES`. The example needs four devices, the first 100 million Deep vectors and 10,000 queries. The single-device reference must fit on one GPU.

```bash
mkdir -p reproduced
for strategy in rehome coalesce
do
  python experiments/recovery.py --inject-worker-loss --strategy "$strategy" \
    --gpus 0,1,2,3 --lose 1,2,3 --n 100000000 --nq 10000 --ks 10,100 \
    --base "$BASE" --queries "$QUERIES" --out "reproduced/$strategy.json"
done
```

The numbers after `--lose` are counts of failed workers in separate tests. For eight GPUs, use local indices 0 through 7 and loss counts 1, 2 and 4. Partial reload (`rehome`) moves missing pieces to survivors. Full reload (`coalesce`) builds contiguous ranges and repeats the call. Check `passed` and `all_identical_to_ref` before reading the timing fields. Three independent repetitions of both layouts, strategies, K values and loss schedules give 72 trials.
