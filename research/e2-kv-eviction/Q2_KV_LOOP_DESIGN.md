# Q2: causal design for eviction-induced non-termination (2026-12-11, private, design only; nothing run)

## Question
What information does KV eviction remove that turns a trajectory which terminates under the full cache into one that does not?
Competing explanations (none assumed):
- H1 large-norm value states are lost (VaSE 2606.03928; disputed by EpiKV 2606.26472 Appendix E.3, which I know only from search snippets).
- H2 evidence that the solution is complete is lost (final-answer statement, summary sentences).
- H3 the record of what was already said is lost, so the model cannot tell it is repeating (anti-repetition memory).
- H4 attention-sink or positional disruption: any large perturbation raises loop risk, whatever is removed.
- H5 problem-statement tokens are lost and the model drifts.
H4 predicts random eviction at matched budget harms about as much as a score-based policy. H1 to H3 predict chosen sets differ from random sets.

## Pre-specified definitions (fixed before any run)
- Reference run: full cache, greedy decoding, cap L_max = 8192 new tokens. A prompt enters the study set B only if the reference run emits EOS within L_max/2 and contains a boxed final answer. This removes cap artefacts and "legitimately long" cases. (Lesson from the Q1 traces: a cap can dominate results. Report the fraction of prompts dropped.)
- Termination failure (TF): no EOS by L_max under the intervention.
- Loop: the generated suffix contains an exact span of at least 16 tokens repeated at least 3 consecutive times with a fixed period of at most 512 tokens, and the repetition persists to the end of the run or for at least 512 further tokens. Loop onset is the first position where the span of the first repeated block ends. Second, softer detector for sensitivity: windowed gzip ratio and mean entropy (as in KV-Rescue; thresholds fitted on reference runs only).
- TF classes, assigned in this order:
  1. loop (above);
  2. completed-but-unstopped: the gold answer appears in a boxed expression before L_max and no loop follows (failure to recognise completion);
  3. incoherent: mean NLL of the generated text under the full-cache model is above the 99th percentile of reference-run text;
  4. rambling: none of the above (non-repeating and unfinished). A manual spot check of 30 rambling cases is reported.
- Legitimate continuation is handled by design: B excludes prompts whose reference length exceeds L_max/2, and intervention runs are compared to their own reference on the same prompt.

## Implementation: mask, do not delete
Keep the full KV tensors. Implement eviction as an additive attention mask over cache positions. Positions and RoPE stay unchanged. Restoration is unmasking. This gives paired, exactly reproducible forks from identical prefixes and needs no model change.
Required sanity checks before any result: (1) all-visible mask reproduces the reference logits; (2) masked-out entries equal physical removal on a short test (logit agreement); (3) greedy decoding is repeatable run to run on the same hardware, otherwise measure the non-determinism floor and report it.
Note: later tokens' K/V were computed while the evicted set was masked. Restoring entries later does not recompute those. This matches what a real offload-and-restore system would do. A separate upper-bound arm recomputes the whole prefix with full cache and continues.

## Arms (all from identical prefixes, paired by prompt)
- E0 full cache.
- E1 score-based policy at budget B (one published policy, for example an R-KV-style or SnapKV-style rule; sink tokens and a recent window always kept).
- E2 random eviction, same budget, same protected sink and recent window, same per-step eviction count. Several seeds per prompt.
- E3 category eviction at matched count with matched-count random controls: (a) reflection markers ("wait", "hmm", "alternatively"), (b) sentences stating intermediate or final results, (c) problem-statement tokens, (d) top value-norm tokens, (e) top attention-sink-like tokens, (f) most recent N evicted tokens.
- R restoration, forked at the same prefix: unmask set X at step t_r. X types: the evicted set of category (d), (b), (c); the most recent evicted tokens; and a random set of the same size. Restoration before loop onset: t_r = onset − Δ (from E1 runs that later loop). Restoration after onset: t_r = onset + Δ. Δ in {128, 512}.
- Outcomes per fork: TF within the next H = 2048 tokens, loop status, classes above, whether the final answer is correct.

## Decisive comparisons
1. E1 vs E2 on TF rate at equal budget. If equal within noise, H4 (generic perturbation) is favoured and the "which tokens" question is moot.
2. E3 chosen category vs matched random control. A category with a larger effect than its control names the missing information.
3. R: restoring X versus restoring a random set of the same size, before onset. If only a specific X prevents loops, that X carries the needed information. If restoring after onset does not reverse looping, the loop is an absorbing state (a mechanism fact, and a reason to detect early).
4. Onset predictability: in E1 runs, can a score computed before onset (attention entropy, repeated-n-gram probability, KL between masked and full-cache next-token distribution on the same prefix) predict onset with lead time? Evaluate with prompt-level splits.

Statistics: unit is the prompt. Paired McNemar for TF; paired bootstrap over prompts for rates and onsets. Planned n = 200 prompts in B. Report power as the smallest detectable paired difference before running.

## Expected outcomes
- Positive: a category or a restore set that separates from its random control. This gives a protective rule (never evict category c; restore X on a loop-precursor signal). Next step is a mitigation and a test across two models.
- Negative (E1 equals E2, restore controls equal): generic-perturbation account. The contribution becomes the loop-onset predictor and the absorbing-state result. Smaller, but still a mechanism claim with data.
- Abandon if: the baseline TF rate under E1 is below 5% at all feasible budgets on the chosen model (nothing to explain), or the non-determinism floor exceeds the effects of interest.

## Resources (estimates, not measured)
- Local machine: Apple M5, 16 GB, no CUDA, no torch or transformers installed, no model weights cached. A pilot with Qwen3-0.6B or DeepSeek-R1-Distill-Qwen-1.5B (about 3 GB in bf16; KV per token about 29 KB for the 1.5B, so 8k tokens is about 0.24 GB) fits in memory under PyTorch MPS. Generation speed on MPS is unmeasured. A guess of 15 to 25 tokens per second unbatched would make the full study impractical locally.
- Full study cost estimate: 200 prompts × about 4k tokens × about 12 arms is about 10M generated tokens. A single T4 or L4 with batching might reach a few hundred tokens per second, so on the order of 10 hours of GPU. Guess only. Earlier work used two T4s on Kaggle.
- Substantial compute decision: this needs the user's approval before any large run. A pilot (20 prompts, arms E0 to E2 only) is small.
- Software: Hugging Face transformers with a custom 4D mask during decode. Optional reference code: public repositories of R-KV and kvpress (not checked here). 
- Mini-vLLM: no advantage for this study. It is built around CUDA paged attention (Triton) and physical block eviction, while the experiment needs reversible masking and paired forks, which HF gives directly. I did not test its CPU path. Not recommended.

## Risks
- Chat-template and prompt-format differences can produce loops without eviction. The reference-run filter controls this.
- Greedy decoding loops more than sampling. Run a smaller sampled replicate.
- One model family. A second family is needed before any claim.
