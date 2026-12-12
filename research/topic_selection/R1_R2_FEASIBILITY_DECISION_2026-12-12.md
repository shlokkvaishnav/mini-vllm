# R1 and R2 after the feasibility gates (2026-12-12)

Status: evidence and a provisional recommendation. **No direction is frozen.** Inputs: [`../../experiments/g0_ranking_feasibility/G0_REPORT.md`](../../experiments/g0_ranking_feasibility/G0_REPORT.md) and [`../../experiments/r2_allocator_gate/R2_REPORT.md`](../../experiments/r2_allocator_gate/R2_REPORT.md). Both gates ran on one niced CPU core for under 10 minutes in total, while the replica-diversity jobs kept running. No GPU run. No model download. No engine change. A single null or weak result on one exploratory dataset was not used as a reason to drop a direction.

## What the gates showed

| | R1 (ranking under a correctness-aware, cap-aware, open-loop metric) | R2 (allocator, granularity, physical capacity) |
|---|---|---|
| Test | Released R-KV records: 27 runs, 2,070 requests, two models, three datasets, one seed | CPU replay of recorded lengths through Mini-vLLM's real `BlockManager`, with LIFO preemption |
| Strongest positive | Non-termination differs by config (7B MATH: 1% full cache against 11% R-KV 1024; 1.5B AIME: 27% against 60% at the same budget). 25% to 87% of KV-token-steps in some configs go to requests that never stop. | Reclamation and block size change capacity by 1.17 to 3.33 times at a fixed budget. At equal logical budget, scattered and clustered eviction differ by up to 3.3 times without reclamation, and tie with it. |
| Strongest negative | The correctness-aware memory-time proxy adds no ordering information beyond accuracy, budget and length. Its disagreement with accuracy is mechanical. | Ranking of budgets within one policy never changes with block size (0 of 12). The main effect is predictable from vToken and KV-Compress. |
| Inconclusive | Cap sensitivity of accuracy rankings at a 2,048 cap. Everything about AIME (30 prompts). | Real token-liveness structure of reasoning policies. Effect of granularity on accuracy and termination. |
| Cannot be tested with this input | Rank reversal in measured serving. Queueing. Cross-request interference. A policy ranking (one same-budget pair only). | Anything about quality. Time cost of compaction and re-prefill. Open-loop load. |

## Comparison

Scores are my judgement from 1 (weak) to 5 (strong), with the reason.

| Criterion | R1 | R2 | Reason |
|---|---|---|---|
| Scientific significance if the hypothesis holds | 4 | 3 | R1 would change how eviction papers report results. R2 would change how engines are configured for compression. |
| Evidence so far for the specific claim | 2 | 3 | G0 did not support R1's metric claim. R2's physical effects are shown in simulation, but they are expected from earlier work. |
| Novelty after the literature check | 3 | 2 | R1's gap is unverified and the proxy is weak. R2's mechanism is covered by vToken and KV-Compress. Only liveness structure on reasoning traces and granularity effects on termination are open. |
| Empirical feasibility | 3 | 4 | R1 needs about 30 to 45 GPU hours for one model family. R2's accounting part is CPU-only and done. Its remaining part needs a few GPU hours. |
| Meaningful use of Mini-vLLM | 1 | 4 | R1 does not need the engine. R2 used its block manager and scheduler directly. |
| Risk of a null result that still publishes | 3 | 2 | A null on R1 ("accuracy ranking suffices") is a clean result. A null on R2 is "known effects". |
| Total | 16 | 18 | The totals are close. They do not support a final choice. |

## What the evidence supports
- **Neither direction is supported as a final topic.**
- **R2's accounting question is answered in simulation.** It does not justify a paper on its own, since the effect is expected from published work.
- **R1's strong form is not supported by offline records.** Its weaker form is: policies differ in non-termination and in the capacity spent on runs that never stop; short caps can reorder accuracy comparisons. A paper on that needs measured serving or at least replicated runs, not proxies.
- **The two directions meet in one missing measurement.** Both depend on what existing policies actually keep and how often runs fail to stop, on a reasoning model, in a paged engine.

## Recommended next step (not run): G1, a small trace-collection run
- **What.** On one reasoning model (the 1.5B distilled model suffices), run two existing policies (R-KV and one other) and the full cache on about 100 MATH prompts. Record per-compaction keep masks (positions retained per layer, or per head if feasible), the outputs, and stop or cap status. Use released code only. Do not write a new policy.
- **Why.** It measures the one assumption that drives R2's results (run length of evicted tokens) and gives a replicated termination measurement for R1's weaker form.
- **Cost.** About 2 to 4 GPU hours on one A100 or H100 by my estimate. The source harness needed about 25 minutes per config for 100 MATH prompts on 1.5B. Mask logging adds overhead I cannot estimate.
- **Update (same day).** The owner approved G1 as a bounded run. The design changed after I read the code: the second policy is StreamingLLM (the pinned H2O baseline does not run in decode and SnapKV equals R-KV with `mix_lambda` 1.0), and the cap is 8,192 tokens. See `../../experiments/g1_trace_collection/PROTOCOL.md`. It is prepared and queued. It has not run, because no authorized GPU exists.

## Provisional recommendation (revisable)
1. Keep both candidates alive. Do not freeze.
2. Lead with R2 as the measurement thread and treat R1's weak form (termination and occupancy reporting, cap sensitivity) as its second half, because R2 has the stronger tie to Mini-vLLM and the cheaper path. This is a plan to measure, not a claim of a paper.
3. Run G1 when a GPU is available. Decide after G1 using the rules below.

### Decision rules after G1
| G1 outcome | Decision |
|---|---|
| Real policies evict scattered tokens (runs well below the block size) and common engines do not reclaim | R2 is practical. Plan the physical-capacity study with termination reported. |
| Real policies evict in runs at or above typical block sizes, or reclamation is already standard | R2 loses its main effect. Drop R2 as a topic. Keep the allocator replay as a tool. |
| Termination differs across policies at equal budget in replicated runs, with at least 3 seeds | R1's weak form stands. Plan a cap-aware, occupancy-aware measurement. |
| Termination does not differ beyond seed noise | Drop R1's weak form. Report the null. |

## Abandon conditions (both)
- A published study already reports measured physical capacity or correct-answer throughput of eviction policies on reasoning traces under open-loop or realistic load (repeat the search first).
- GPU access cannot be arranged for any measured run. Then only the accounting replay stands, and it is a tool, not a paper.
- Mini-vLLM's GPU path fails verification and no other engine can host the granular-eviction test.

## Mini-vLLM's role (as of now)
- **Done.** A real-code allocator and scheduler replay (`experiments/r2_allocator_gate/`). It exposed one gap: `BlockManager` cannot free single blocks and has no token-level eviction.
- **Possible, not started.** A small API (`release_blocks`) and eviction hooks, so that a patched Mini-vLLM can run whole-block eviction. This must be cross-checked in vLLM before any claim.
- **Not needed.** G1, R1 and any throughput claim. Use released code and standard engines.
