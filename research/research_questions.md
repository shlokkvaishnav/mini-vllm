# Research questions

Status: C1 is the owner's provisional working direction (2026-12-12). The final contribution is not frozen. See `topic_selection/RECOMMENDATION.md` and `topic_selection/FOCUSED_LITERATURE_2026-12-12.md`.

## Previous direction
Mini-vLLM was a standalone engineering project (paged KV cache, continuous batching, Triton kernel). It had no research claim. Earlier preparation (E2, Q2, Q3) studied KV eviction, generation caps and scheduling with external tools, not with the engine.

## Working direction
Update 2026-12-13: G1 is done. Its pre-declared criteria say retire the R1/R2 pair as a full paper and reconsider the topic: `../experiments/g1_trace_collection/G1_REPORT.md`.

Update 2026-12-12 (feasibility gates): see [`topic_selection/R1_R2_FEASIBILITY_DECISION_2026-12-12.md`](topic_selection/R1_R2_FEASIBILITY_DECISION_2026-12-12.md). G0 (R1) did not support the proxy-metric claim but showed that policies differ in non-termination. The R2 replay showed a material dependence of physical capacity on allocator and liveness assumptions. Neither direction is frozen. G1 (trace collection, needs a GPU) is approved, prepared and queued: `../experiments/g1_trace_collection/PROTOCOL.md`. Its pre-declared criteria decide, after the run, whether to pursue a full empirical paper or to reconsider the topic.

Update 2026-12-12 (full-text review): the narrowed question is R1 in [`topic_selection/RANKED_QUESTIONS_2026-12-12.md`](topic_selection/RANKED_QUESTIONS_2026-12-12.md). R1 starts with a CPU-only gate (G0). R2 (block size, granularity, physical capacity) is the only question that uses Mini-vLLM, and is conditional. R3 (do closed-batch speedups survive open loop) is a companion. Nothing is frozen.

Working title: *Beyond Memory Savings: Interactions Between KV-Cache Eviction, Generation Budgets, and Reasoning Goodput.* "Goodput" in the title means CAT as defined in [`METRICS.md`](METRICS.md). The work studies existing eviction policies. It does not propose a new one.

**Scientific question.** Can KV-cache compression lower memory per request, yet raise generation length, truncation, non-termination or resource occupancy enough to cancel its serving benefit?

**Narrowest open question (Q-core).** For existing policies on a reasoning model at fixed GPU and memory, does the policy ranking change with the generation cap, and does the ranking by accuracy differ from the ranking by CAT under an open-loop arrival process? Literature check: [`topic_selection/FOCUSED_LITERATURE_2026-12-12.md`](topic_selection/FOCUSED_LITERATURE_2026-12-12.md).

**Conditional question (Q-block).** On long reasoning traces, at equal logical budget and with physical reclamation, does eviction granularity change termination and CAT? Asked only after Stage A shows policy effects and a full-text check of vToken, PagedEviction and KV-Compress leaves it open.

An empirical study of interactions between KV-cache compression, generation budgets and serving load for reasoning models.

**Central question.** At fixed GPU, memory and offered load, how do eviction policy, cache budget and generation cap together set correct-answer throughput? Does the ranking of policies by tokens per second survive when the metric counts only correct, completed answers?

**Hypotheses (to register before data).**
- H1: Some policy that raises tokens per second at a fixed budget does not raise correct-answer throughput, because of longer traces or cap hits.
- H2: The ranking of policies by accuracy changes with the generation cap.
- H3: Below a generation length or load, compression lowers correct-answer throughput (a crossover exists).
Each is two-sided in the SPEC. Negative outcomes are reported.

## Stages
Each stage can end in its own paper or in a negative result. Do not assume one paper. The evidence decides.
| Stage | Question | Equals | Possible standalone result |
|---|---|---|---|
| A | Cap x policy x budget accuracy and termination (censoring-aware) | C2 / E2 | Yes: ranking stability across caps |
| B | Mechanism: why runs do not stop (restoration, random controls, hold-time) | Q2 | Only if A shows an effect |
| C | Engine cost curves and CAT under open-loop load | C1 | Yes, if ranking reversal or crossover |
| D | Cross-engine validation (second engine, and Mini-vLLM block ablation if Q-block is open) | Validation | Supports C or stands as a small systems note |

## Relation to the engine
The headline experiments use external engines and libraries (R-KV, kvpress, vLLM). Mini-vLLM stays an engineering instrument and is not required. Its only possible scientific role is Q-block (controlled block-size and granularity ablation with exact block accounting), and only with cross-engine validation. Its GPU path is unverified. Do not claim that any experiment used it unless it did.

## Evidence map
| Evidence | Location | Status |
|---|---|---|
| Masking apparatus checks, screening, HF diagnostics | `experiments/e2_kv_eviction/` | Local, 1.5B model. Feasibility only. No eviction run. |
| E2 GPU specification | `experiments/e2_kv_eviction/E2_GPU_SPEC.md` | Design. Not launched. |
| Q3 simulations | `experiments/q3_joint_scheduling/` | Exploratory. Assumed engine timings. |
| Censoring rates from E1 | `experiments/e2_kv_eviction/KICKOFF_BRIEF_E2_extract.md` | Descriptive, from another repository's pilot. |

## Retired or obsolete
- Q2 mechanism study (why eviction breaks termination): deferred until Stage A shows an effect.
- Q3 as a stand-alone direction: its simulation found only classical effects. Its simulator is reused for Stage C.
- Using Mini-vLLM as the experimental instrument: not recommended by the Q2 design and not needed.
