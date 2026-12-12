# Empirical roadmap

Proposed. C1 is a working direction, not frozen. Nothing is launched. No GPU work, model download or heavy computation while the replica-diversity experiments run. Each step needs a registered SPEC and the owner's approval of compute. No research group has approved it. Resource figures are assumptions unless marked measured.

| # | Step | Purpose | GPU estimate | Gate |
|---|---|---|---|---|
| 0b | Done 2026-12-12: G0 and the R2 CPU gate. See `topic_selection/R1_R2_FEASIBILITY_DECISION_2026-12-12.md`. Next gate G1: trace collection. Approved by the owner 2026-12-12 (3 h target, 4 h hard cap). Prepared and queued in `experiments/g1_trace_collection/`; waits for an authorized GPU. | Decide R1 versus R2 by the rules in that file. | 2 to 4 h | Owner go-ahead |
| 0a | (done) Gate G0 (CPU only): from released per-request records, test if accuracy and CAT rankings can differ. See `topic_selection/RANKED_QUESTIONS_2026-12-12.md`. | Stop early if they never differ. | none | Owner approval to download small data |
| 0 | Read in full the papers listed in `FOCUSED_LITERATURE_2026-12-12.md` (vToken, EpiKV, PagedEviction, KV-Compress, R-KV, others). Repeat the search for "open-loop" and correct-answer metrics. Register the CAT definition. | Fix what is known. Narrow Q-core. Decide if Q-block is open. | none | Owner review of the gap table |
| 1 | Stage 0: reproduce one published eviction row; all-visible control; throughput at several batch sizes. | Validate the setup. | about 3 to 13 h, A100-class | Registered SPEC |
| 2 | Stage A: policy x budget x cap accuracy and termination. | Candidate C2. Needed for C1. | about 8 to 43 h per model | Stage 0 passes |
| 3 | Stage B (mechanism): restoration and random-token controls. Measure hold time and blocks held by non-terminating runs. Classify 30 cap-hit runs per policy family. | Explain an effect found in Stage A. | not estimated | Effect found in A |
| 4 | Stage C1: decode-step time against batch size and live KV, with compression active, in vLLM. Label M. | Calibrate the load model. | a few hours | Stage A decision |
| 5 | Stage C2: CAT under Poisson and bursty open-loop arrivals. Real runs at about 3 load points (label M). A calibrated simulator fills the rest (label S, validation error reported). | Candidate C1. | about 10 to 20 h | Stage C1 |
| 6 | Stage D: cross-engine validation. Repeat the decisive contrast in a second engine. Optional: Mini-vLLM block-size ablation if Q-block is open. | Test engine dependence. | not estimated | Decisive effect in C |
| 7 | Decision. The evidence picks the paper: A alone, A+B, C, or a negative result. Do not plan one paper for all stages. | | | |

## Design card: Stage C
- **Question.** Does the policy ranking by tokens per second equal the ranking by correct-answer throughput under load?
- **Variables.** Policy, budget, cap, arrival rate, arrival shape. Dependent: CAT, p50 and p99 latency, SLO attainment, cap-hit rate, preemptions.
- **Confounders.** Kernel and scoring overhead differences between policies. Prompt-length mix. Preemption. Handle by using one engine and reporting overhead separately.
- **Sample size.** Set from Stage A variance. The estimate for the accuracy part is 500 prompts x 3 seeds.
- **Metrics and tests.** Rank correlation of rankings with a prompt-clustered bootstrap. Paired differences of CAT. Holm over a declared family.
- **Ablations.** No compression overhead (simulated zero cost). Cap sizes. Admission limit.
- **Failure cases.** Classify 30 cap-hit generations per policy family.
- **Interpretation.** Positive: a ranking reversal with an interval excluding no change, or a crossover. Negative: rankings agree within the interval. Inconclusive: simulator error exceeds the effect.
- **Reproducibility.** Seeds, versions, arrival traces and the simulator validation error.

## Not planned
A new eviction policy or scheduler. Reconsider only if a specific failure is found that existing methods cannot address.

## Design card: Q-block (conditional)
- **Question.** At equal logical budget, with physical reclamation, does granularity (token versus block) or block size change termination rate and CAT on long reasoning traces?
- **Variables.** Granularity, block size (8, 16, 32, 64), budget, cap. Dependent: termination rate, accuracy, allocated blocks, fragmentation factor, achieved capacity, CAT.
- **Confounders.** Policy scoring overhead, repacking cost, kernel differences between engines, prompt mix.
- **Baselines.** Token-level eviction without reclamation (logical only), token-level with repacking (vToken style), block-level eviction.
- **Sample size.** Set from Stage A variance. At least 3 seeds.
- **Uncertainty and tests.** Prompt-clustered bootstrap, paired differences, Holm over the declared family.
- **Ablations and failure cases.** Block size sweep. Classify 30 cap-hit runs per arm.
- **Interpretation.** Positive: a difference in termination or CAT that an interval excludes from zero at equal logical budget. Negative: granularity changes only the memory side. Inconclusive: engine differences exceed the effect.
- **Gate.** Full-text check shows the question is open. Mini-vLLM GPU path verified. Owner approval of any engine change.
