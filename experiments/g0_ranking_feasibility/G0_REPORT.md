# G0 report (2026-12-12)

Data: 27 runs, 2,070 request records (see `PROVENANCE.md`). Tables: `results/G0_results.md`. Unit of resampling: the prompt (the same prompts for every config, so comparisons are paired). 2,000 bootstrap resamples. Tau is Kendall's rank correlation between two rankings of the configs inside one (model, dataset) cell. The number of configs per cell is 4 or 5, so tau takes few values and its interval is coarse.

## 1. Do rankings by accuracy, length, truncation and efficiency differ?

| Pair of rankings | MATH, 1.5B | MATH, 7B | AIME, 1.5B | AIME, 7B | GSM8K |
|---|---|---|---|---|---|
| accuracy vs E_tok (correct per 1k tokens) | tau 0.80 [0.50, 1.00] | 1.00 [0.67, 1.00] | 0.90 [0.70, 1.00] | 1.00 [0.83, 1.00] | all configs tie |
| accuracy vs E_kv (memory-time proxy) | **-1.00 [-1.00, -0.30]** | **-1.00 [-1.00, -0.33]** | 0.30 [0.10, 0.70] | 0.00 [-0.67, 0.67] | all configs tie |
| E_kv vs E_kv with unchanged lengths | 0.80 [0.60, 1.00] | 1.00 [0.67, 1.00] | 0.90 [0.70, 1.00] | 1.00 [0.33, 1.00] | all configs tie |

- **Result 1 (positive, but mechanical).** On MATH the ranking by E_kv is the reverse of the ranking by accuracy. A smaller budget gives lower accuracy and a lower memory-time cost per request. In the pairwise table 7 of 32 non-GSM8K pairs are discordant with both intervals excluding zero (for example 7B MATH, full cache against R-KV 512: accuracy +0.13, E_kv -0.195). This follows from the proxy's own assumption (a capped cache holds less memory over time). It is the known trade-off between memory and accuracy. I do **not** count it as a finding about metrics.
- **Result 2 (negative).** Length inflation changes the *size* of E_kv (10% to 35% lower than with unchanged lengths on MATH) but not the *ranking* (tau 0.8 to 1.0). Accuracy and length therefore already give the ranking. In this dataset the proxy adds no ordering information beyond accuracy, budget and length.
- **Result 3 (inconclusive).** On AIME (30 prompts, accuracies 0% to 53%) most pairwise E_kv intervals include zero.
- **GSM8K (uninformative).** The cache rarely filled: R-KV changed 0 or 1 of 100 outputs at budgets 1,024 and 2,048, and 12 to 14 at budget 512, so accuracy is identical in every config.

## 2. Paired truncation (non-termination) differences
Count of prompts truncated under one config only. Exact McNemar test, two-sided, uncorrected. 18 comparisons per table, so use Holm: only the first row below survives (0.002 × 18 = 0.036); the second does not (0.006 × 17 = 0.10).

| Cell | A vs B | trunc A | trunc B | A only | B only | p |
|---|---|---|---|---|---|---|
| 7B MATH | full cache vs R-KV 1024 | 1% | 11% | 0 | 10 | 0.002 |
| 7B MATH | full cache vs R-KV 512 | 1% | 10% | 1 | 10 | 0.012 |
| 1.5B AIME | R-KV 1024 vs importance-only 1024 | 27% | 60% | 1 | 11 | 0.006 |
| 1.5B MATH | full cache vs R-KV 512 | 5% | 13% | 2 | 10 | 0.039 |

- **Result 4 (suggestive).** Non-termination rises with eviction and differs between two policies at the same budget. The share of KV-token-steps spent in truncated requests is 25% to 87% on AIME and 15% to 62% on MATH, so most capacity-time goes to requests that never stop in some configs (importance-only, 1.5B AIME: 87%). This matches the mechanism reported by other papers. It rests on one sample per prompt. The effect of a policy and ordinary sampling divergence cannot be separated here.

## 3. Cap sensitivity (the same generations re-scored under a shorter cap)
- Accuracy rankings at caps of 8,192 and above agree with the ranking at the longest cap (tau 0.90 to 1.00).
- At a cap of 4,096 they mostly agree (tau 0.67 to 0.90).
- At a cap of 2,048 they do not: 7B MATH tau 0.17 [-0.83, 0.50]; 1.5B MATH 0.80 [-0.10, 0.90]; AIME collapses (accuracy near 0 for all configs, so rankings are ties or noise).
- **Result 5 (inconclusive).** Accuracy rankings are cap-sensitive at short caps (2,048 is used by some papers). The differences between configs at those caps are 1 to 4 points on 100 prompts, within sampling noise. The result is a prompt for a real test, not a finding.

## 4. Measured wall time versus the proxy
In the source benchmark engine (FlashInfer paged-KV, page size 1, one H100, batch size not recorded in `harvest.json`) correct answers per 100 seconds are highest for the full cache on 7B MATH (6.11 against 2.64 to 3.96 for R-KV) and on 1.5B MATH (5.12 against 3.52 to 4.83). The memory-time proxy ranks them the other way. The difference is plausible: that benchmark is probably not memory bound at its batch size, and R-KV's compaction and longer outputs cost time. The comparison shows that a proxy benefit exists only in a memory-bound regime, which these records cannot establish. EpiKV and Zipage describe the same dependence.

## 5. Does the proposed metric add information?
- **Beyond accuracy and length:** no, for the offline proxy, in this data (Result 2).
- **What did add information:** the truncation rate and the occupancy share of truncated runs (Results 4), and the cap (Result 5). Both are plain measurements. Neither needs a new composite metric.
- **Not answerable here:** whether a policy that wins on tokens per second loses on correct-answer throughput under load (R1's central hypothesis). That needs measured serving runs.

## 6. Limits
Single seed. One sample per prompt. 30 or 100 prompts per cell. Two models of one family. Two policies. A grader that is 2 to 3 points below the source evaluator on MATH. Single-GPU harness. No arrival process. The proxy assumes saturation, a fixed pool and equal step time. No queueing effect or cross-request interference is inferred anywhere in this report.

## 7. Verdict for R1
- **Passes** the narrow gate "accuracy and a correctness-aware proxy can rank configs differently", but only through a mechanical effect.
- **Fails** the stronger gate "the proxy carries information beyond accuracy, budget and length".
- **Supports** a weaker R1: eviction policies differ in non-termination and in the share of capacity spent on runs that never stop, and short caps can reorder accuracy comparisons.
- **Does not refute** R1. The data cannot test its central claim (rank reversal in measured serving).
