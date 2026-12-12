# From research preparation to papers

This file lists what is missing before each direction could become a paper. It does not predict that a paper will result. Mini-vLLM is an engineering instrument. A paper's contribution must come from its experiments.

## E2 / Q2: KV eviction, budget and generation cap

| Step | What is required | Status |
|---|---|---|
| 1. Group decision | The research group chooses a question. No group has approved this one. | Open |
| 2. Literature check | A targeted search for the four gaps in `RECORD_E2_kv_eviction.md` section 4. Read the main papers (R-KV, EpiKV, VaSE, KV-Rescue, AvoKV-E) in full text, not only to 40k characters. | Open |
| 3. Compute | One A100-class or 48 GB GPU for Stage 0 (an estimated 2 to 13 GPU hours). Stage 1 is an estimated 8 to 43 GPU hours per model, depending on throughput, which is not measured. Ask before reducing the design. | Not available |
| 4. Environment | Two separate environments, because the `transformers` pins of R-KV and the kvpress fork conflict. Check versions and flags on the GPU machine. | Open |
| 5. Registration | Write the specification and the analysis rules. Freeze the analysis script by hash before any outcome is seen. | Open |
| 6. Stage 0 gates | R-KV reproduction within sampling error. All-visible control equals full cache. Full-cache seed spread smaller than any policy effect. | Not run |
| 7. Stage 1 | The comparison in `experiments/e2_kv_eviction/E2_GPU_SPEC.md`. Report all cells, including failed and censored ones. | Not run |
| 8. Mechanism (only if Stage 1 shows an effect) | Q2 arms: random controls, category eviction, restoration forks. Use an established implementation. The local masking apparatus needs a fp32 replicate and a large-set restoration check first. | Not run |
| 9. Second model family | Needed before a general claim. | Open |
| 10. Writing | Figures: survival curves by policy and budget, policy x cap interaction, termination classes. Limits: censoring, selection of prompts, one benchmark. | Open |

Possible direction: an analysis or empirical-study paper on caps and eviction budgets. A mechanism section only if Q2 finds a separating set. A venue is not chosen.

## Q3: joint reasoning and serving

| Step | What is required |
|---|---|
| 1 | Measure decode latency curves on real hardware (vLLM metrics or Mini-vLLM instrumentation). |
| 2 | Read Finkelstein et al. and the Weitzman and knapsack-bandit literature. Stop if they answer the question. |
| 3 | Search for scheduling with parallel samples and early stopping. |
| 4 | Build the one-state example for a state-dependent stop threshold. |
| 5 | Rebuild the simulator on measured curves. Apply the abandon rule (less than 2 percent gain). |

Q3 is not ready for a paper. It may end as a note or be dropped.

## What Mini-vLLM could contribute

- Measured decode-step latency against batch size and KV load for Q3 (requires a GPU).
- A physical-eviction path in the block manager, as a later serving-realism step for E2. This is not in the source plans. It is a possibility only.
Neither has been built or run.
