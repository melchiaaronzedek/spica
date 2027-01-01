# Reproducing the results

The analysis uses archived timings and validation counts. It runs offline with Python 3.10 or later. Start with [the reviewer guide](reviewer.md) for a single command covering both analysis scripts, the cost model and the figures. For fresh searches, use the [library](library.md) or the [distributed driver](distributed.md).

## Checks from a clean checkout

Run these commands from the repository root on Linux.

```bash
sha256sum -c --quiet MANIFEST.sha256
python3 artifact/reference.py
python3 artifact/test_replay.py
python3 artifact/replay.py --out reproduced
python3 artifact/speed.py reproduced/speed.svg
cmp docs/speed.svg reproduced/speed.svg
python3 artifact/plot.py reproduced/scaling.svg
cmp docs/scaling.svg reproduced/scaling.svg
```

The checksum command and `cmp` finish silently on success. The manifest lists tracked files other than itself. Cite [Spica research artifact v1.0.0](https://doi.org/10.5281/zenodo.25794172) for the archived results. For a Git checkout, also record the revision with `git rev-parse HEAD`.

The scalar example shows two exact products, 1 and 1 + 2⁻²⁶. The second wins before rounding. Both round to 1 in binary32, so identifier 0 wins in canonical order. The example also follows the single-neighbour reduction across four tied slots. The test suite enumerates 13,122 small selector cases and includes gaps and partial final steps at the actual warp width.

The core script `replay.py` prints the main comparisons and writes nine CSV files. The [extended analysis](../artifact/studies.py) adds six CSV files and an optional model audit. Run it without `--out` to check the inputs without writing files. The data files contain numeric measurements and public study labels. They omit vector coordinates, per-query answers, machine identifiers and scheduler records.

## Paper to data map

| Paper location | Input in [artifact/data](../artifact/data) | What the replay computes |
| --- | --- | --- |
| Abstract and Table S10 | `breadth.json` | Median of eight collection speed-ups at K = 10, printed to the terminal and shown with all eight collections in the README chart |
| Sections 9.2 and 9.5, Tables 4 and S8 | `layouts.json` | Median time for four methods, speed-up against both FAISS baselines and fraction of list entries sent on the billion-vector collections |
| Section 9.3 | `paired.json` | Same-job Zarc comparisons and number of jobs won |
| Section 9.4, Table 3 | `ablation.json` | BIGANN 1B with the one-scan path on and off at K = 1,000 |
| Section 9.5, Figure 8 and Table S9 | `scaling.json` | Strong efficiency, weak time ratio and repeat ranges for both output orders and both baselines |
| Sections 9.5 and S8 | `phases.json` | Timers for K = 100 and 1,000, including the time outside the canonical phase timers |
| Section 9.6, Table S15 | `recovery.json` | Detection, recovery and later calls grouped by lost workers, strategy and K |
| Section 9.7, Tables S6 and S7 | `precision.json` | Predicted choice, fastest observed screen and gain over fixed fp16 |
| Table S13 and Section S8 | `joins.json` and `thresholds.json` | Top-K and threshold comparisons with Sirius |

For these nine outputs, CSV names match the inputs. Times are seconds unless a field ends in `_ms`. Ratios are dimensionless. The precision CSV reports the chosen and observed fastest screen. The JSON contains predictions and measurements for the accepted alternatives. The 196 accepted settings give a median absolute relative error of 4.5%. The model chose the fastest screen in 49 of 51 configurations.

## Measurement protocol

The main timing uses a host-to-host call with the index in GPU memory. The study used H200 SXM GPUs, NVLink within nodes and InfiniBand with GPUDirect RDMA across nodes. The main comparisons use at least seven warm-ups, seven timed calls and three repeats. The files retain the seven observations for a repeat. Take the median within repeats, then the median of those three medians. Compute the ratios before rounding. The one-GPU Spica scaling measurements used three processes in one job. The other scaling points used three jobs.

- **Scaling.** Figure 8 plots K = 100. The README chart also shows K = 1,000. The CSV includes K = 10 as well. The bars span the smallest and largest repeat median. Strong scaling uses 125 million vectors in total. Weak scaling uses the integer part of 125 million times the GPU count divided by three.
- **Layouts.** The layout 2x4 means two nodes with four GPUs apiece. The matched reference runs the tile searches and the reference merge. Sharded FAISS searches one index per GPU and merges the local answers. The Deep1B comparison at K = 100 used matched FAISS on 10,000 queries and direct single-GPU FAISS on the first 2,048. Those queries form a subset. The replay checks the stored counts and timings. The byte comparisons used the archived arrays before export.
- **Paired comparison.** Zarc used three warm-ups and Spica used eight, followed by seven timed calls apiece. These jobs are separate from the layout study. At K = 10 on Deep1B, Spica won two of three jobs. The ratio of median times was 1.05.
- **Recovery.** The files record agreement with the uninterrupted output and three jobs per configuration. Detection and recovery have separate clocks. Later calls use the median of three searches after recovery.
- **Precision.** These kernels used GPU-resident data, three warm-ups and seven timed calls. The three entries for a screen are repeat summaries. The same kernel with a fixed fp16 screen is the baseline.
- **Joins.** A single job compared 13 top-K configurations. A second job compared four thresholds. The [measurement notes](measurements.md) give the filter choices and the validation rule.

The archived study used several engine builds. The current source corresponds to the scaling build. The earlier join, paired baseline and ablation experiments retain their own timings. Replaying a summary checks the arithmetic and coverage of the saved data. The [distributed driver](distributed.md) adapts the scaling code for torchrun. Historical timings depend on the original hardware, datasets and software builds. The [coverage map](reviewer.md) identifies the comparisons available only as recorded results.
