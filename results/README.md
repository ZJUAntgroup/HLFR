# Training results

[Home](../README.md) · [All 18 matched comparisons (CSV)](layouts.csv)

## Pretraining and evaluation

The 96-expert model took **1.64% less time per step** with HLFR over steps 14–6,704.
The equal-assignment comparison covers steps 14–1,500. In that window the mean times were
6,025.83 ms for ALF-LB, 5,937.97 ms for HLFR and 5,836.41 ms for forced equal routing.
HLFR closed (6025.83 − 5937.97) / (6025.83 − 5836.41) = **46.4%** of this measured gap.

| Model | ALF-LB | HLFR | Difference (pp) |
|---|---:|---:|---:|
| 64 experts | 33.52 | 34.29 | +0.77 |
| 96 experts | 42.49 | 43.34 | +0.85 |
| 256 experts | 41.14 | 42.12 | +0.98 |

Each value is mean zero-shot accuracy (%) across ARC-Easy, ARC-Challenge, HellaSwag,
PIQA, OpenBookQA and BoolQ with length-normalized answer scores. The first row averages
two runs. The others use one run per method. BoolQ accounts for most of the difference.
The 16-GPU example below uses a separate training configuration.

## Early training on 16 Hopper GPUs

The reference is a Qwen-style text decoder with 64 routed experts, grouped Top-8,
four pipeline stages (PP4), two virtual stages (VPP2), and four devices per expert
parallel group (EP4). Global batch size is 32, microbatch size is one, and context
length is 8,192. Each row changes only the listed settings. Each pair uses the same
card group, seed, and data order for E10 and HLFR.

Numbers are percent step time saved, computed as 100 × (1 − HLFR time / E10 time).
The first pair of columns covers steps 11–300. The second covers all 600 steps.
Both windows omit the first ten steps, load and validation samples, and the step
after each such sample. Values are rounded to two decimal places.

| Configuration | Early 1234 | Early 4321 | Full 1234 | Full 4321 |
|---|---:|---:|---:|---:|
| Reference | 0.42 | 0.57 | 0.28 | 0.32 |
| 32 experts | 0.71 | 0.62 | 0.43 | 0.39 |
| 128 experts | 0.44 | 0.94 | 0.27 | 0.65 |
| Top-4 | 0.17 | 0.16 | 0.18 | 0.24 |
| EP2 | 0.48 | 0.29 | 0.25 | 0.10 |
| Microbatch 2 | 0.46 | 0.65 | 0.15 | 0.34 |
| VPP1 | 0.55 | 0.36 | 0.21 | 0.18 |
| PP2 | 0.52 | 0.78 | 0.33 | 0.21 |
| PP2/EP8 | 1.46 | 1.05 | 0.96 | 0.59 |

## Limits of the comparison

E10 and HLFR share the same expert rate of 0.001. Across the 18 pairs above,
HLFR saved time in both windows. Each configuration has two seeds. The individual
steps in a run are correlated and should not be counted as independent replications.

A different, 12,000-step study at global batch 16 compared HLFR with E20, which doubles
the expert rate to 0.002. HLFR had lower early GPU P95 but took 0.46% and 0.32% longer
over the full clean window for seeds 1234 and 4321. Compare against a tuned expert
baseline when choosing a production policy.

These aggregate measurements come from distributed training. The CPU examples do
not reproduce these timings. This release omits training corpora, model checkpoints,
cluster-specific launchers and raw traces.
