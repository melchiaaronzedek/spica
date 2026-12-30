# Reading the measurements

## Scaling at K = 1,000

For 10,000 queries on 125 million Deep vectors, a result contains ten million scores and ten million identifiers. A float32 score and an int64 identifier take 12 bytes per neighbour, so the result occupies 120 MB. At K = 100 it occupies 12 MB. The output size stays fixed when the scan moves from eight GPUs to sixteen.

| Method | 8 GPUs (ms) | 16 GPUs (ms) | 16-GPU efficiency |
| --- | ---: | ---: | ---: |
| Canonical | 255.81 | 231.86 | 21.71% |
| Compatibility | 668.69 | 512.00 | 22.23% |
| Matched FAISS | 4,237.61 | 2,226.35 | 94.18% |
| Sharded FAISS | 5,032.20 | 3,822.68 | 53.66% |

The 90 scaling points in the paper use matched FAISS as the FAISS series. The archive also includes 30 points for sharded FAISS from the same jobs. At 16 GPUs, dividing the matched time by the two Spica times gives 9.60× and 4.35×. Using the sharded time gives 16.49× and 7.47×. For efficiency, divide the one-GPU time of the same method by 16 times its 16-GPU time.

### Where the call spends time

| GPUs | Slowest local canonical search (ms) | Canonical residual on rank 0 (ms) | Compatibility final stage on rank 0 (ms) |
| ---: | ---: | ---: | ---: |
| 2 | 415.07 | 106.77 | 58.84 |
| 4 | 228.85 | 105.95 | 59.00 |
| 8 | 147.38 | 107.04 | 58.66 |
| 16 | 116.12 | 105.79 | 60.95 |

The canonical residual subtracts local search, exchange, merge and collection from the total on rank 0 within the same call. The remaining interval includes communication setup, staging local results back to the GPU, adjusting identifiers and copying the final results to host arrays. The timers cannot separate those costs. The residual at 16 GPUs rose from 3.55 ms at K = 100 to 105.79 ms at K = 1,000.

In compatibility order the final stage includes packing, gathering, restoring query order and copying results to the host. The preceding stage includes the scan, candidate lists, communication and tie handling. Its median time on rank 0 fell from 610.06 ms to 451.31 ms between eight and sixteen GPUs. The inner scan timer overlaps this stage. The two orders use different timing boundaries.

The file [phases.json](../artifact/data/phases.json) holds 672 call records. Fields beginning with `slowest_` take the maximum over workers within a call. Other fields refer to rank 0. A median of differences can differ from a difference of medians. Summing the slowest phases across workers would mix different timelines.

## Sirius joins

The workload uses the DBpedia 3-large embeddings from `Qdrant/dbpedia-entities-openai3-text-embedding-3-large-3072-1M`. The study selected 100,000 probe indices with NumPy's default generator, seed 1105, without replacement. It sorted the indices and used the remaining 900,000 rows as the corpus. The smaller probe set takes the first 10,000 probes. Rows were normalized in fp64 and stored in fp32. The 1,024-dimensional variant takes the leading coordinates of those stored rows and normalizes them again.

The study used [Sirius](https://github.com/ducndh/sirius/tree/da9099e). It selected the fastest median of three warm joins for the fp16, int8 and cost-chosen filters. Spica used the median of five calls including host copies. The top-K speed-up ranges from 1.54× to 2.95×. For threshold joins, all three filter configurations returned the same pair sets as Spica at 0.6, 0.7, 0.8 and 0.9.

### What the nine differences count

The checker formed a candidate union from the engine's identifiers and the first K + 8 FAISS identifiers. It recomputed scores in fp64, sorted by score and identifier, removed repeated identifiers and compared the top K. It tested membership when the boundary gap exceeded 10⁻¹² and compared order for the full set of rows. No row triggered the small-gap exclusion.

| Metric | Probes | K | Different sets | Same set in another order |
| --- | ---: | ---: | ---: | ---: |
| Inner product | 100,000 | 10 | 1 | 1 |
| Inner product | 100,000 | 100 | 1 | 131 |
| Squared L2 | 10,000 | 100 | 1 | 14 |
| Squared L2 | 100,000 | 100 | 6 | 195 |

The table lists the four configurations with a membership difference. All four use 1,024 dimensions. Across all 13 configurations, 759,991 of 760,000 sets and 759,637 ordered lists agreed. The 363 different lists include nine different sets and 354 changes of order within the same set. The probe sets overlap, so the denominator counts comparisons.

These counts compare Spica with the fp64 ranking of its candidate union. The comparison does not directly measure disagreement with Sirius or count violations of the canonical fp32 rule. Rounding can turn distinct fp64 values into equal fp32 scores, as [the example](../artifact/reference.py) illustrates. The retained counters lack the identifiers and scores needed to determine the cause in the nine rows. The candidate union also cannot establish completeness over the full corpus.
