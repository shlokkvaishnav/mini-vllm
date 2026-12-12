# Research questions

Status: proposed. Pending selection by the owner. See `topic_selection/RECOMMENDATION.md`.

## Previous direction
Mini-vLLM was a standalone engineering project (paged KV cache, continuous batching, Triton kernel). It had no research claim. Earlier preparation (E2, Q2, Q3) studied KV eviction, generation caps and scheduling with external tools, not with the engine.

## Proposed direction
An empirical study of interactions between KV-cache compression, generation budgets and serving load for reasoning models.

**Central question.** At fixed GPU, memory and offered load, how do eviction policy, cache budget and generation cap together set correct-answer throughput? Does the ranking of policies by tokens per second survive when the metric counts only correct, completed answers?

**Hypotheses (to register before data).**
- H1: Some policy that raises tokens per second at a fixed budget does not raise correct-answer throughput, because of longer traces or cap hits.
- H2: The ranking of policies by accuracy changes with the generation cap.
- H3: Below a generation length or load, compression lowers correct-answer throughput (a crossover exists).
Each is two-sided in the SPEC. Negative outcomes are reported.

## Stages
| Stage | Question | Equals |
|---|---|---|
| A | Cap x policy x budget accuracy and termination (censoring-aware) | Candidate C2 / E2 |
| B | Engine cost curves with compression active | Calibration |
| C | Correct-answer throughput under offered load | Candidate C1 |

## Relation to the engine
The headline experiments use external engines and libraries (R-KV, kvpress, vLLM). Mini-vLLM stays an engineering instrument and is not required. Do not claim that any experiment used it unless it did.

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
