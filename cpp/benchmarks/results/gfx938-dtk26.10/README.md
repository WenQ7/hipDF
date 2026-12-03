# BW1101 sorting and GroupBy measurements

This compares the gfx938 port at `255db0f` with the optimization commits in this PR on one BW1101 using DTK 26.10, Clang 17 and wave64. The H200 reference ran the same C++ workloads on CUDA 12.9 and preinstalled cuDF 25.02. The hipDF code derives from cuDF 26.06, so differences between the two cards also include library, driver and toolchain differences.

## End-to-end timings

Each fresh process used one warm-up and five synchronized wall-clock measurements. Inputs were already on the GPU. The table gives the median of the process medians across matched baseline/candidate runs. GroupBy constructs the GroupBy object and aggregates in the measured interval. The default allocation policy was unchanged.

| Workload | BW1101 baseline | BW1101 PR | Speedup | H200 reference |
|---|---:|---:|---:|---:|
| Stable INT32 order, 1,048,576 rows | 1.569 ms | 0.689 ms | 2.28× | 0.509 ms |
| Stable INT32 order, 4,194,304 rows | 3.515 ms | 1.549 ms | 2.27× | 0.652 ms |
| One FP64 SUM group, 100,000,000 rows | 241.481 ms | 73.044 ms | 3.31× | 17.399 ms |
| Presorted INT64 SUM, 544,000,000 rows and 101 groups | 479.491 ms | 466.554 ms | 1.03× | 32.513 ms |

Sorting used eight paired runs. At 4M rows the candidate was faster in seven of eight pairs. Both builds had two timing clusters: baseline 2.318–2.341 and 3.507–3.553 ms, candidate 1.543–1.555 and 2.772–2.786 ms. The separate 65-workload sweep landed in opposite clusters for this size (2.345 → 2.782 ms). GroupBy used three paired runs; the presorted input contains approximately 10% null values. The H200 column is the median from a separate, unprofiled five-sample run.

[All 65 configurations](workloads.csv) include a separate unprofiled sweep of each build and the original BW1101/H200 profiling measurements. The profiler columns describe the two baselines. Kernel time is the sum of GPU kernel durations per measured operation. Free time excludes overlap with recorded GPU kernels, copies and memory sets. Driver work inside a free call is not separately observable.

## Kernel and allocation evidence

* **Stable sort.** At 1M rows, hipprof showed 22 baseline kernel launches and six with the tuned radix path; summed kernel time fell from 0.401 to 0.184 ms. H200 used CUB OneSweep with 0.077 ms of total kernel time. At 4M rows both cards used OneSweep. The main BW1101 OneSweep kernel took 0.359 ms in both traces; removing the materialized row indices eliminated a temporary allocation and its initialization. BW1101 free time outside recorded GPU activity fell from 2.630 to 0.686 ms.
* **One FP64 group.** The original shared-memory aggregation kernel took 154.806 ms on BW1101 and 6.599 ms on H200. Once the hash table reports a single populated group, an eligible SUM can use a whole-column reduction. The candidate's two device reduction launches totaled approximately 0.441 ms. Total BW1101 kernel time fell from 170.303 to 15.914 ms. Inputs with excluded keys, compound aggregations and other ineligible requests retain the existing path.
* **Presorted keys.** Group boundaries already index the input rows. Generating identity indices for 544M rows requires 2.176 GB of temporary storage. Using the row positions directly reduced the partition kernel from 32.301 to 19.232 ms and total kernel time from 95.859 to 82.629 ms. Roughly 362 ms per operation still fell inside hipFree with no overlap with recorded device activity, compared with 3.808 ms in the H200 cudaFree trace.

A separate allocator control used a 1 GiB initial, growable pool and two fresh processes per build. The presorted workload measured 96.075 → 82.908 ms on BW1101 and 20.933 ms on H200. The single FP64 group measured 165.842 → 16.331 ms on BW1101 and 10.826 ms on H200. Pool setup was outside the timed operation. The PR leaves allocator selection to the caller.

hipprof and Nsight Systems traces were matched by API correlation IDs and event-record boundaries. For each of the 65 configurations on each card, only the five measured samples contributed to the profile. For example, with 4M rows of JSONL input the original BW1101/H200 traces spent 47.93/8.97 ms in kernels and 87.34/5.85 ms in free calls outside recorded device activity. These are different optimization opportunities from string-statistics ORC writing, which spent 76.26/22.69 ms in kernels at 1M rows.
