# Reproducing the Spica study

Use the Zenodo archive to check the published measurements or follow [the checkout instructions](#1-check-the-measurements-on-a-cpu) to work with the current source. Both CPU checks run offline after download. Fresh GPU measurements require the input vectors.

## Zenodo archive

Download `Spica-TPDS-1.0.0.zip` from [Zenodo](https://doi.org/10.5281/zenodo.25794172) and extract it. On Linux with Python 3.10 or later, run these commands from the directory containing the extracted folder.

```bash
cd Spica-TPDS-1.0.0
bash run --out results/quick
cat results/quick/SUMMARY.md
```

The archive checks its own files and writes 16 CSVs and two charts. Its extra CSV, `startup.csv`, estimates how many calls recover the initial compilation and probe costs. The guide in `review/deep1b/` explains how to check the first 2,048 queries against saved FAISS digests. Choose a new output directory for each replay.

The archive includes the code and measurements from [commit 7d59e0a](https://github.com/melchiaaronzedek/spica/commit/7d59e0ad3718b75d447e55c2b9a9a11922d543f3) under `spica/`. The commands below run from that subdirectory or from a Git checkout.

## 1. Check the measurements on a CPU

Run from a clean checkout with Python 3.10 or later. Keep Python assertions enabled.

```bash
git rev-parse HEAD
python3 artifact/review.py
```

The command checks [file digests](../MANIFEST.sha256), rounding, K = 1 selection, fp64 certificates and the recorded measurements. It writes 15 CSV files and two SVG charts to `reproduced/` and compares both charts byte for byte with the README. Use `--out` to select a separate output directory. The final line begins with `Checks passed`.

| Check | Expected result | Where to look |
| --- | --- | --- |
| One H200, eight collections, 512 queries, K = 10 | Median speed-ups of 24.6× canonical and 13.4× compatibility over FAISS | `one_gpu.csv` |
| Deep1B, eight H200s, K = 100 | 706.47 ms canonical and 893.37 ms compatibility for 10,000 queries | `layouts.csv`, row `deep1B,1x8,100` |
| Deep 125M, 16 GPUs, K = 1,000 | 9.60× and 4.35× over matched FAISS, 16.49× and 7.47× over sharded FAISS | `scaling.csv`, strong scaling |
| One scan on BIGANN 1B, eight GPUs, K = 1,000 | 10.4 s falls to 1.51 s | `ablation.csv` |
| Recovery and appends | 72 successful recovery trials and three append plans with identical answers | `recovery.csv`, `appends.csv` |
| Precision choice | Fastest screen in 49 of 51 configurations | `precision.csv` |

The [measurement protocol](reproduction.md) gives the aggregation rules. Read [the baseline definitions](measurements.md) before comparing the ratios. At K = 1,000 the two speed-ups over matched FAISS use the 16-GPU reference. Parallel efficiency instead uses the one-GPU time of the same method and comes to 21.71% and 22.23%.

## 2. Recompute the model and draw the figures

In a Python 3.12 environment, install the plotting dependencies. The plots use Liberation Sans. The four diagrams require Tectonic on the command path and its TeX bundle. Tectonic may download missing packages on first use.

```bash
python -m pip install numpy==1.26.4 matplotlib==3.9.2
python artifact/review.py --numpy --figures
python artifact/review.py --numpy --figures --diagrams
```

The second command produces ten plots. The last adds the four diagrams, so you can run it directly if Tectonic is available. The PDFs appear in `reproduced/figures/`. PDF metadata and font versions can change the bytes. The plot for Figure 8 labels the series **Matched FAISS**, consistent with the timing records and Table S9.

The `--numpy` option evaluates [the cost model](../artifact/cost_model.py) on saved features and calibration coefficients. It writes `model.csv` with all 255 screen decisions, including 59 refusals. The configuration key includes the vector count, dimension, query count and K. Three different workloads would otherwise share a collection name and K with other rows. The replay tests the fitted model without fitting it again.

## 3. Locate a claim

The [table directory](../artifact/tables) contains all four main and 15 supplementary tables as tab-separated reference copies. Blank cells preserve grouped headers. Some cells retain mathematical notation. These files record what the paper reports. The scripts compute results from [measurement files](../artifact/data) independently of these table copies.

| Paper item | Evidence and procedure |
| --- | --- |
| Figures 1 and 5 | The [plotter](../artifact/figures/render.py) reads the archived trade-off points and candidate scores in [the figure directory](../artifact/figures). |
| Figures 2, 3, 4 and S1 | Compile the four [TikZ sources](../artifact/figures/diagrams). These are explanatory drawings. |
| Figures 6 and S3, Tables S10 and S11 | `one_gpu_ms.json` supplies 36 comparisons. [studies.py](../artifact/studies.py) checks the plotted ratios against the timings. |
| Figures 7 and S4, Table S12 | `certified.csv` distinguishes CertEx, the best Zarc setting and Zarc in the same job. The separate paired study is in `paired.csv`. |
| Figure 8 and Table S9 | `scaling.csv` gives medians, ranges and efficiencies for all four methods, at K = 10, 100 and 1,000. Figure 8 plots K = 100. |
| Figure 9 and Table S15 | `recovery.csv` groups detection, recovery and later calls by strategy and lost workers. The chart also uses the archived uninterrupted times. |
| Figure 10 and Tables S6 and S7 | `precision.csv`, `model.csv` and [calibration coefficients](../artifact/data/calibration.json) cover model choice, prediction and timing. |
| Figure S2 and Table S5 | `deep_phases.csv` aggregates the Deep1B timers across three layouts. `phases.csv` covers the separate scaling experiment in Section S8. |
| Tables 1, S1, S4 and S14 | Collection descriptions, notation, arithmetic assumptions and scope are reference material. The original collection tie counts are tabulated. |
| Table 2 | `layouts.csv` records changed rows on both billion-vector collections. The DataComp counts are in [Table 2](../artifact/tables/2.tsv). |
| Table 3 | `ablation.csv` covers one-scan timing. The [table](../artifact/tables/3.tsv) records the other kernel and cache ablations. |
| Tables 4 and S8 | `layouts.csv` gives the same Spica calls relative to sharded and matched FAISS respectively. |
| Tables S2 and S3 | Run the [selector checks](engine.md#selector-checks) for S2. The cross-device outcomes in S3 are recorded observations. Compare fresh NPZ outputs with [compare.py](../experiments/compare.py). |
| Table S13 and Section S8 | `joins.csv` and `thresholds.csv` cover top-K and threshold comparisons. |
| Sections 9.6–9.7 and supplementary studies | `appends.csv`, `extensions.csv` and `energy.csv` give segment costs, precision and graph or range timings, and joules per query. |

## 4. Verify answers independently

Use the [library tutorial](library.md) to search arrays and compare splits, the [distributed guide](distributed.md) for FAISS comparisons and the [experiment guide](experiments.md) for the independent oracle, appends, worker loss and precision. The [engine guide](engine.md) covers the package tests and static selector analysis.

On Deep1B at K = 100, the recorded compatibility comparison covers 10,000 matched-FAISS rows. Direct single-GPU FAISS covered the first 2,048 of those queries. The two counts overlap. The archived records report the comparisons, while a fresh byte check requires the input vectors and new answer arrays.

The pooled fp64 check covers 760,000 comparisons across 13 configurations. Nine sets changed and 354 lists changed only in order. The aggregate records cannot identify which original rows changed or why. The separate threshold check agrees for three filters at four thresholds.

## What a fresh experiment requires

The checkout includes the engine, test inputs generated from a fixed seed, portable study drivers and numerical summaries. The drivers adapt the research code for user-supplied files and torchrun. The CPU checks cover the readers, comparison logic, recovery plans, oracle examples and saved results. The adapted distributed GPU path needs validation on the target installation.

The original vector collections, individual answer arrays, scheduler records, historical builds and external comparison systems are outside this release. Obtain the same data and query split before comparing absolute times. A synthetic run tests the procedure. It does not reproduce a paper speed-up. Fresh comparisons with Sirius, Zarc, CertEx or cuVS require those systems and their original settings. The recorded timings remain available without them.
