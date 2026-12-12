# Kickoff brief extract: E2

Provenance: section E2 of `CMU_KICKOFF_BRIEFS_E1_S1_E2.md` (2026-12-11), copied without edits. The E1 numbers in it come from the E1 pilot in the scaffold-equivalence-audit repository. That pilot used vLLM, not Mini-vLLM. The brief was prepared for a possible discussion on 2026-12-21. No research group approved it.

## E2. KV-cache eviction x budget x generation cap (prepared, not launched)
**Question.** Does the generation cap change the ranking of KV-eviction policies, and how much non-termination is only unfinished reasoning (right-censoring)?
**Design.** Established implementations (R-KV, H2O, SnapKV-D, full cache), budgets 256 to 2048, one long run per question censored to shorter caps afterwards, three seeds, MATH-500. Specification: `E2_GPU_SPEC.md`.
**What E1 adds.** In E1, R1-Distill-Qwen-1.5B on MATH questions did not finish within a cap in a large share of generations: 76.6% at 1,024 tokens, 45.3% at 2,048, 30.0% at 3,072 and 19.4% at 4,096 (a generation counts as unfinished when it is longer than the cap or truncated at 4,096). So termination is strongly right-censored at the caps in the E2 plan, and the censoring-aware analysis is needed. This supports the E2 question as asked; it does not show an effect of any eviction policy.
**Feasibility update.** E2's earlier estimate assumed a mean generation of 4k tokens at 1.5B. E1 measured a mean of at least 2.2k tokens under a 4,096 cap (the true mean is higher because 19.4% were cut), so 4k is plausible and not refuted. E1 measured throughput only for full-cache vLLM on a T4 (387 to 604 tokens/s). E2 needs different decoding code (the compression repositories) and an A100-class GPU, so these numbers do not transfer. If the throughput were 600 tokens/s, the 1.5B part of Stage 1 (19,500 generations, 43M to 78M tokens at a mean of 2.2k to 4k tokens) would take about 20 to 36 hours. Stage 0 must still measure real throughput first, as the specification says.
**Status.** Unlaunched. Needs GPU access and your decision.


