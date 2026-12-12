# Empirical roadmap

Proposed. Nothing is launched. Each step needs a registered SPEC and the owner's approval of compute. No research group has approved it. Resource figures are assumptions unless marked measured.

| # | Step | Purpose | GPU estimate | Gate |
|---|---|---|---|---|
| 0 | Owner selects the topic. Repeat the literature search for the four gaps. | Avoid wasted work and scooping. | none | Owner decision |
| 1 | Stage 0: reproduce one published eviction row; all-visible control; throughput at several batch sizes. | Validate the setup. | about 3 to 13 h, A100-class | Registered SPEC |
| 2 | Stage A: policy x budget x cap accuracy and termination. | Candidate C2. Needed for C1. | about 8 to 43 h per model | Stage 0 passes |
| 3 | Stage B: decode-step time against batch size and live KV, with compression active, in vLLM. | Calibrate the load model. | a few hours | Stage A decision |
| 4 | Stage C: simulate correct-answer throughput under Poisson and bursty arrivals. Validate at about 3 real load points. | Candidate C1. | about 10 to 20 h | Stage B |
| 5 | Decision. Write C1 if a ranking reversal or crossover exists. Otherwise write C2 and report the negative result. | | | |
| 6 | Optional: Q2 mechanism (restoration, random controls). | Explain an effect found in Stage A. | not estimated | Effect found |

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
