# G1 protocol: retention traces of existing eviction policies on a reasoning model

Status: **approved 2026-12-12 as a bounded exploratory experiment. Prepared. Queued. Not run.** No authorized GPU exists yet. This file is frozen before any G1 data exists. Changes after the first run must be listed at the end of this file with a date and a reason.

R1 and R2 are **not** frozen as the paper direction. Preferred provisional direction (from the owner): the empirical interaction between KV-cache eviction policies, physical memory allocation, block granularity, reclamation and reasoning-generation budgets. G1 tests whether that direction has real evidence behind it. G1 introduces no new algorithm.

## 1. Questions, answered after the run (owner's list)
1. Do real retention patterns support the R2 simulation?
2. Do block size and reclamation materially interact with policy behaviour?
3. Are these effects already established in published work?
4. Does Mini-vLLM provide a meaningful experimental instrument?
5. Is there enough evidence to pursue a full empirical paper?
6. Which directions should be retired?

## 2. Matrix (fixed; it must not grow)
| Item | Value |
|---|---|
| Model | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`. bf16. 28 layers, 2 KV heads. |
| Prompts | First 100 prompts of `HuggingFace/data/math.jsonl` in the R-KV repository (same prompts as the G0 records). |
| Configs | (a) full cache, (b) R-KV, budget 1,024, buffer 128, window 8, `mix_lambda` 0.1, (c) StreamingLLM, budget 1,024, 4 sink tokens. |
| Compaction cadence | Every 128 generated tokens for both policies (R-KV code, `divide_method step_length`). |
| Sampling | Temperature 0.6, top-p 0.95, seed 42. Chat template on. |
| Length cap | `max_length` 8,192 tokens (prompt plus output). This is lower than the 16,384 of the G0 records. It saves GPU time. Re-scoring to lower caps stays valid. |
| Batch | 25 prompts per static batch (4 batches), HuggingFace `generate`, SDPA attention. |
| Extra seeds | 43 and 44 for (a) and (b) only, and only if the GPU budget allows (section 6). |
| Code | R-KV repository at commit `bdf3e06a45ae40473119d9f2aba2a326728daf63` (Apache-2.0) plus `rkv_trace.patch` (two read-only lines). |

### Why StreamingLLM, and why not H2O or SnapKV
- The pinned repository has `H2O` and `SnapKV` classes. **H2O does not run in decode**: it averages scores over the heads, which removes the head dimension, and the next line fails (reproduced on CPU with random tensors, 2026-12-12: `expanded size of the tensor (-1) isn't allowed in a leading, non-existing dimension`). Repairing it would change the policy, so I do not use it.
- `SnapKV` is R-KV with `mix_lambda` 1.0 in all but name (same window, same max-pool, same top-k). It is not distinct from R-KV. G0 already used that variant.
- StreamingLLM is a published, genuinely distinct policy: position-based, no attention scores, the sink plus the newest tokens. Its retained set is contiguous. R-KV's set is score-based and scattered. The pair spans both ends of the retention-structure question.
- Running R-KV code paths for both policies keeps compaction cadence, prompts, sampling and harness identical.

## 3. What is recorded (owner's list mapped to files)
| Required record | Where | Label |
|---|---|---|
| Retained-token positions and keep masks | `traces/reqNNN.npz`, `kept[event, layer, kv_head, slot]`, absolute positions, left padding removed | M |
| Layer-level and head-level patterns | same array (28 layers, 2 KV heads); section 3 of `G1_results.md`: union over heads, head-to-head and layer-to-layer Jaccard | M |
| Eviction events | `event_total_len` (tokens seen at each compaction) | M |
| Logical cache occupancy over generation | derived in `replay_traces.logical_len` from the events and the budget | M (derived) |
| Physical block occupancy under different allocation assumptions | `replay_traces.demand`: shared table or per-head table, reclamation mask, empty, repack, block sizes 8, 16, 64, 256 | S (rules are A) |
| Retained-token spatial clustering | evicted-run lengths, block utilisation, share of evicted tokens in runs shorter than the block (section 3) | M |
| Generation length and termination reason | `gen_ids.jsonl` (`n_gen`, `stopped`) | M |
| Accuracy | `outputs.jsonl` graded with the frozen grader in `grader.py` | M |
| Cap-hit rate | share of requests with no end-of-sequence token | M |
| Occupancy attributable to unsuccessful generations | section 4 of `G1_results.md`: logical and block-step shares, not correct and cap-hit | M and S |

Size: one event is 28 x 2 x 1,024 positions in int16, about 115 KB. About 25 events per request. About 3 MB per request before compression. Raw traces stay in a local `data/` folder inside this directory (git ignores it). A SHA-256 manifest and the derived tables are committed. The traces contain every number needed to replay any allocator configuration. The model does not run again.

## 4. Instrumentation and non-interference
- `rkv_trace.patch` adds one line to `r1_kv.py`: `self._g1_last = (indices.detach(), kv_cache_len)`, after the top-k. Nothing reads it except the recorder.
- `trace_recorder.py` wraps `update_kv` of each layer. It maps kept slots to absolute positions. StreamingLLM needs no hook: its kept set is a closed-form function of the cache.
- **CPU test, done before the GPU run** (`test_recorder.py`, passes): with the real R-KV class and random tensors, outputs with and without the recorder are bit-identical; the recorded positions equal the positions that R-KV's own `record_kept_token_indices` code stores; the newest window is kept; no duplicates. For StreamingLLM the positions equal the closed form.
- **CPU test** (`test_demand.py`, passes on synthetic traces): block demand equals a brute-force count over live positions at every step, for both views, three block sizes, two reclamation rules.
- **GPU test, first step of the run:** 10 prompts, greedy decoding, original tree without recorder against patched tree with recorder. Pass rule: all token ids identical, and no trace consistency error (`verify_noninterference.py`). If it fails, stop. Do not start the main runs.
- In sampling mode (seed 42) the main runs use the patched tree. A sampled comparison against the original tree is optional and is not a pass condition because GPU kernels can change sampled tokens between runs.

## 5. Analysis (all CPU, minutes) and pre-declared criteria
`analyze_g1.py` produces `results/G1_results.md`. It replays the measured traces through Mini-vLLM's real `BlockManager` and scheduler rules (the R2 replay loop) and puts the R2 synthetic assumptions on the same requests next to them.

**Q1. Real patterns support the R2 simulation if all of these hold for R-KV:**
- the median evicted-run length is below the block size 16 (R2's scattered assumption, run 1) **or** at least 32 (R2's clustered assumption), so one of the two assumed liveness models describes it; and
- the measured gain (BlockManager replay, `empty` reclamation) is within 25% of the matching assumed row at B = 16 and B = 256 for both pools.
If the median run length lies between 16 and 32, or the gains differ by more than 25%, the R2 simulation is **not** supported and its numbers are retired.

**Q2. Block size and reclamation interact materially** if, for at least one of the two policies and one pool, in the measured rows: (a) the gain at B = 8 and at B = 256 differ by more than 10%, or (b) `repack` raises the gain over `empty` by more than 15%, or (c) the order of R-KV and StreamingLLM in correct answers per 1,000 steps changes between two block sizes. Seed noise of the replay is about 3%, so a 10% limit is above noise.

**Q3. Published work.** Compare each material interaction to the table in section 7. An effect counts as "beyond published" only if it concerns (i) measured retention structure of policies on reasoning traces, (ii) the effect of a shared block table (union over heads) on physical savings, or (iii) the interaction of reclamation with termination and with the occupancy of unsuccessful generations. One targeted literature check on (ii) is allowed at report time (KV-Compress already uses per-head block tables). No broad new review.

**Q4. Mini-vLLM as an instrument** is meaningful only if the replay through its `BlockManager` gave a result that a simple formula could not (for example, preemption effects at the pool limit) **and** the effects need an allocator, not only a count of blocks. The engine did not run a model in G1. Physical allocation in a real engine is **not** measured in G1. Every block number is S.

**Q5. Enough for a full empirical paper** only if Q2 is yes, Q3 has at least one "beyond published" item, termination or occupancy differences between policies are present in the main run and (when seeds 43 and 44 exist) are not explained by seed noise, and a real-engine measurement (vLLM or Mini-vLLM GPU path) is feasible within a plan of at most 40 GPU hours. If seeds 43 and 44 do not exist, termination differences count as suggestive only.

**Q6. Retire** a direction when its pre-declared criterion fails: R1 composite-metric headline (already failed in G0), the R2 synthetic liveness numbers if Q1 fails, the block-size study if Q2 fails, the whole R2/R1 pair as a paper topic if Q5 fails. If Q5 fails, the report must **reconsider the topic**. It will not propose another feasibility study of the same question.

## 6. GPU budget and stop rules
- Target 3 hours. Hard cap 4 hours of wall-clock on the authorized GPU, counted from the first command of `run_all.sh` (it writes `gpu_clock.txt`).
- Planned use: tests and pilot about 30 minutes; main runs three configs about 70 to 90 minutes; seeds 43 and 44 for full cache and R-KV about 50 minutes each, started only if the used time is below 2 hours 10 minutes.
- A static batch runs until its longest request ends or the cap is reached. A batch with any cap-hit costs about 8,192 steps. The pilot measures this. If the projected main time for 100 prompts exceeds 2 hours 24 minutes, `run_all.sh` reduces the prompt count to a multiple of 25 (same prompts for all configs). The model, dataset and config matrix does not change.
- `run_g1.py --deadline_s` stops after the current batch when the remaining budget is short. The hard cap leaves 4 minutes for shutdown.
- The run does not touch the replica-diversity jobs, their hosts, their scheduler or their outputs. See `QUEUE.md`.

## 7. What published work already establishes (from `research/topic_selection/FULLTEXT_REVIEW_2026-12-12.md`)
| Effect | Already established (R) | Open for G1 |
|---|---|---|
| Token-level eviction leaves low-utilisation blocks; reclamation recovers capacity | vToken (7B and 8B chat models, H2O, Scissorhands, Random, block size 16, fixed output lengths) | Retention structure of **reasoning** traces; R-KV and StreamingLLM; block sizes 8 to 256 |
| Contiguous blocks per head make compression physical | KV-Compress (per-head rates, output fixed at 500 tokens) | Shared table versus per-head table for **reasoning** policies; union effect |
| Whole-block eviction keeps accuracy and cuts latency | PagedEviction (LongBench, page size 8 to 32) | Whole-block eviction on reasoning traces: **not tested in G1** (it needs a model run with that policy) |
| Loops and cap hits drive accuracy loss under eviction | EpiKV (greedy, two R1-distilled models) | Occupancy cost of unsuccessful generations in blocks |
| Compression in a paged engine raises concurrency for reasoning | Zipage, GrowPage (nano-vLLM, block size 256, makespan TPS) | Dependence on block size and reclamation |

## 8. Run and analyse
On the authorized machine: `sh setup_env.sh WORKDIR` then `sh run_all.sh WORKDIR OUTDIR`. Copy `OUTDIR` into `data/runs/` here. On the CPU (niced, one thread): `nice -n 19 python3 -I analyze_g1.py data/runs results`. Then write `G1_REPORT.md` with the six answers, using only the criteria above.

## 9. Known limits
- HuggingFace batched generation pads on the left. Pad slots sit in the cache and may be kept. The analysis drops them from positions; the engine under test is not vLLM.
- One model, one budget, one seed (three for two configs at most), 100 prompts.
- Traces come from HuggingFace code, so block numbers say what an allocator **would** do for these retention patterns. No real engine allocated them.
- Step time is assumed equal and recompute is free in the replay (A).
- Whole-block and other granularities that change which tokens are kept need a policy run. G1 does not test their effect on quality.

## Change log
Operational entries only. None of them changes the matrix, the criteria or the budget.
- 2026-12-12: Execution environment confirmed by the owner: server alias `digixlt`, one RTX 5000 Ada (32 GB), workspace `shlok/mini_vllm_compute/`, hard cap 4 h. Isolated venv with pinned `torch==2.7.1`, `transformers==4.55.4`, `accelerate==1.10.1`, `numpy==2.2.6` (full list in `requirements.lock`). Model snapshot pinned to revision `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`, loaded from a local folder, offline. `setup_env.sh` and `run_all.sh` updated for this (pins, local model path, `OMP_NUM_THREADS=1`, `nice -n 19`).
- 2026-12-13 (operational, no change of design): the run used 25 prompts through the predeclared reduction rule, batch 25, three runs in parallel, no pilot stage, no extra seeds. Details: `G1_REPORT.md` section 6.
