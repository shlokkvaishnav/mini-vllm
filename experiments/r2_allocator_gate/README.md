# R2 feasibility gate: allocator configuration and physical capacity

Question: does the physical capacity obtained from an eviction policy depend materially on the allocator configuration (block size, reclamation rule, eviction granularity), and does that change the relative effectiveness of existing policies?

Status: exploratory CPU-only replay. Label **S** (simulated) for every number. Not registered. R2 is **not** frozen as a research direction. No new eviction policy is proposed.

| File | Content |
|---|---|
| `replay.py` | Replay engine. Uses Mini-vLLM's real `BlockManager` and the scheduler's admission and LIFO-preemption rules. No model, no GPU. |
| `test_replay.py` | Checks. Full-cache replay equals the real `Scheduler` + `BlockManager` + `Sequence` loop (same steps, same preemptions) on 6 configurations. A fragmentation sanity check. |
| `run_gate.py` | The grid (about 4 minutes on one niced core) |
| `summarize_gate.py` | Builds `R2_results.md` |
| `noise_check.py`, `noise_check.md` | Seed noise of the replay |
| `results_grid.json`, `R2_results.md` | Raw and summarised results |
| `R2_REPORT.md` | Interpretation, limits and verdict |

Run: `nice -n 19 python3 -I test_replay.py && nice -n 19 python3 -I run_gate.py ../g0_ranking_feasibility/results/per_request.csv results_grid.json && python3 summarize_gate.py results_grid.json` (needs numpy; the repository root is found from the script path).

## What is real and what is assumed
| Item | Status |
|---|---|
| Request prompt and output lengths, correctness, truncation | Real. From the released R-KV records (7B and 1.5B, MATH, 100 prompts, repeated 4 times in a seeded shuffle). Lengths include the length change caused by eviction. |
| Block allocation, free list, admission, preemption | Real Mini-vLLM code (`BlockManager`), and the scheduler's rules re-implemented in `replay.py` and checked against the real `Scheduler`. |
| Which tokens an eviction policy keeps | **Assumed.** The records have no token-level data. Modes: *token, no reclaim* (a block is freed only when it holds no live token; evicted runs have length 1 or 32), *token + repack* (live tokens are compacted into fewer blocks), *block-evict* (whole blocks are evicted). Real policies may differ. |
| Compaction rule | R-KV's: compaction when live tokens reach budget + 128, down to the budget; last 8 tokens protected. |
| Step time | **Assumed** equal for every step (one token per running request). Attention cost, compaction cost and re-prefill time are not charged. Preemption therefore costs only lost residency. Recomputed tokens are counted separately. |
| Arrival process | Closed batch (400 requests queued at step 0). Not open loop. |
| Engine change | None. `release_blocks` in `replay.py` frees single blocks by touching `BlockManager`'s private free list, because the class can only free a whole sequence. |

Capacity measure: while requests wait, the mean number of running requests ("conc"), and correct answers per 1,000 steps in that saturated phase, divided by the same number for the full cache at the same block size ("gain"). All runs use the same KV pool in tokens (32k or 64k), so blocks = pool / block size.
