# G0: exploratory feasibility study for R1

Question: using released per-request records of eviction runs, do rankings by accuracy, length, truncation and a correctness-aware efficiency proxy differ, and does the proxy add information?

Status: exploratory. Not registered. Not a basis for a claim. The R1 direction is **not** frozen.

| File | Content |
|---|---|
| `PROVENANCE.md` | Source, commit, licence, size, fields, limits of the data |
| `fetch_and_verify.sh`, `RAW_MANIFEST.sha256` | Re-download the raw records and check their hashes |
| `analyze_g0.py` | Analysis. Standard library plus numpy. About 40 s on one core. Run with `nice -n 19`. |
| `results/G0_results.md` | All tables, generated |
| `results/per_request.csv` | Derived per-request numbers (no problem text, no model output) |
| `G0_REPORT.md` | Interpretation, including negative and inconclusive results |

Run: `sh fetch_and_verify.sh ./data_raw && nice -n 19 python3 analyze_g0.py ./data_raw ./results`

## Quantities computed (all offline proxies)
- **acc**: share of prompts with a correct answer and a stop token before the cap.
- **trunc**: share of prompts that reached the cap (`finish_reason = length`).
- **E_tok**: correct answers per 1,000 generated tokens.
- **E_kv**: correct answers per million *KV-token-steps*. A KV-token-step is one live cached token held for one decode step. For the full cache the live count grows with length. For R-KV it stops growing at budget + 128. This is a capacity proxy that assumes a memory-bound, saturated engine with a fixed pool. It assumes nothing about queues, arrival times, step time or other requests.
- **E_kv if lengths were unchanged**: the same proxy computed with the full-cache run's lengths. The difference between the two shows what eviction-induced length change does to the proxy.
- **waste**: share of KV-token-steps spent on requests that are not correct. **KV share in truncated runs**: share spent on requests that hit the cap.
- **Measured wall time**: `gen_wall_s` from the source run. A measurement of the source repository's FlashInfer paged-KV benchmark engine (page size 1), not of serving.
Metric names and the counting rules for truncated and unfinished requests follow `research/METRICS.md`. Here "unfinished" does not occur (every request ended by stop or cap) and "timed out" is not defined (no deadline).

## What these records cannot show
- Queueing, arrival-rate effects, tail latency, or any effect of one request on another. No arrival times exist.
- Whether eviction raises or lowers serving throughput. Step time is unknown.
- A policy ranking: only one pair of policies at one budget exists (R-KV and an importance-only variant, 1.5B).
- Any sampling-noise floor: there is one seed.
