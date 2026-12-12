# Research record: KV-cache eviction, cache budget and generation cap (E2 and Q2)

Status: proposal and design. Nothing in this record is a completed experiment, unless the text says "measured". Written 2026-12-12 from the files in `experiments/e2_kv_eviction/`. Not approved by any research group.

## 1. Research problem
Eviction policies for the KV cache cut memory during long reasoning generations. Published reports say much of the accuracy loss under eviction comes from generations that never stop (they hit the generation cap). Two things are not clear:
- How policy, cache budget and generation cap interact. A cap that is too short can look like an eviction failure.
- Which information, once evicted, turns a generation that stops under the full cache into one that does not.

## 2. Research questions
- **E2 (comparison).** Across established eviction implementations, how do accuracy and termination change with policy x cache budget x generation cap, when termination is treated as a right-censored outcome? Pre-declared primary question: does the policy ranking by accuracy at a 2k cap equal the ranking at a 16k cap (policy x cap interaction)?
- **Q2 (mechanism).** What does eviction remove that stops a terminating trajectory from terminating? Candidate causes: H1 large-norm value states; H2 evidence that the solution is complete; H3 the record of what was already said; H4 any large perturbation (attention sink or position disruption); H5 problem-statement tokens. Q2 asks for set-level comparisons of chosen sets against random sets of equal size, and for restoring evicted entries.

## 3. Closest prior work
From `literature/inference_efficiency_notes.md` (reading levels are stated there; most papers were read to about 40k characters):
- R-KV (Zefan-Cai) and a kvpress fork (minghui-liu): implementations of decoding-time eviction. NVIDIA kvpress: experimental decoding support.
- EpiKV 2606.26472: eviction loss is mostly non-terminating generations (MATH-500, K=1024). It reports that protecting large-range value states changes neither loops nor accuracy.
- VaSE 2606.03928: proposes that large-range value states cause loops. EpiKV disagrees.
- KV-Rescue 2608.15797: names two runaway modes (repetition, incoherence) and gives a detector. No restore test and no random-versus-chosen test.
- AvoKV-E 2610.03007: a hand-built risk score. No random baseline and no restore test.
- Related serving and reliability work is in `literature/inference_efficiency_notes.md`, sections 3 and 4.

## 4. Defensible novelty (not yet a claim)
In the papers read, no paper:
- gives a mechanism for eviction-induced loops;
- tests set-level chosen-versus-random eviction against termination;
- tests restoring evicted entries;
- reports the policy x budget x cap interaction with termination handled as censored.
This rests on one search plus the reads listed in the notes. It is not an exhaustive check. Do not call it novel before a targeted search.

## 5. Proposed contribution
- E2: a controlled comparison in established implementations, with censoring-aware analysis and a cap-by-policy interaction test. An empirical-study contribution.
- Q2: if a category or a restore set separates from its random control, a protective rule and a loop-onset predictor. If not, a generic-perturbation account with an onset predictor. Both outcomes are reported in the design.

## 6. Existing empirical evidence
All items were measured on 2026-12-11 on an Apple M5 with `DeepSeek-R1-Distill-Qwen-1.5B`. No eviction run was made. No GPU run was made.
- Masking apparatus checks (`experiments/e2_kv_eviction/Q2_PILOT_REPORT.md`): repeated greedy runs are deterministic; an all-visible mask equals the unmodified path; a mask equals physical removal to a logit difference of 1.6e-5 in fp32. In bf16, argmax agreement is 98.3 percent. Restoration of a large set after a long run is not validated.
- Full-cache screening (`pilot/screening_log.jsonl`): screening v2 was stopped after 5 prompts with 0 inclusions. 0 of 10 full-cache runs ended within the cap (greedy and sampled, cap 2048).
- Diagnostic with Hugging Face `generate()`: 5 of 8 runs ended at 1011 to 2178 tokens. The non-terminating runs were unfinished reasoning, not loops. Termination depends strongly on the seed (prompt q246: 2 of 5 seeds).
- Conclusion of the pilot report: a bounded local pilot is not feasible. A clean "terminates under full cache" population needs many full-cache runs per prompt first.

## 7. Negative and inconclusive findings
- fp16 gives NaN logits on this model. The first apparatus test passed vacuously because the argmax of NaN is a fixed token. A NaN check was added and bf16 was used.
- Greedy full-cache references did not stop. Two greedy run files were deleted by mistake. Only the log numbers remain.
- The local decode loop and Hugging Face may differ in termination rate (0 of 4 against 3 of 6 on comparable runs). The difference is not established with these counts. It was not resolved. The decision was to use an established implementation for any later eviction run.
- Mini-vLLM is not recommended as the instrument for Q2: it uses physical block eviction on CUDA, while Q2 needs reversible masking and paired forks.

## 8. Experimental methodology (proposed)
- **E2 Stage 0 (setup validation).** Reproduce one published R-KV row (R1-Distill-Llama-8B, MATH-500, budget 1024, cap 16,384, 8 samples per question) with a full-cache run. Check that the all-visible control equals full cache in distribution. Measure throughput at several batch sizes.
- **E2 Stage 1.** Models R1-Distill-Qwen-1.5B and R1-Distill-Llama-8B. MATH-500 with levels as strata. Policies full, H2O, SnapKV-D, R-KV. Budgets 256, 512, 1024, 2048. One run at a 16k cap. Shorter caps by censoring the same trajectories. Three seeds per compressed cell. Clustered bootstrap, mixed-effects models for termination, Holm correction over a declared family.
- **Q2 arms** (paired by prompt, from identical prefixes): full cache; score policy; random eviction at the same budget; category eviction with matched random controls; restoration forks. Outcome: termination within 2048 further tokens, loop status, answer correctness. Planned n = 200 prompts.
- Details, definitions of loop and termination failure, and the estimated resource use are in `experiments/e2_kv_eviction/E2_GPU_SPEC.md` and `experiments/e2_kv_eviction/Q2_KV_LOOP_DESIGN.md`. The resource figures are assumptions. They were not measured.

## 9. Required remaining validation
- Register the design and the analysis before any run. Freeze the analysis script by hash.
- Verify implementation versions and flags on the GPU machine. The R-KV and kvpress details came from READMEs read through a fetch tool. They were not run.
- Check that the paper numbers used for Stage 0 (full about 82.4, R-KV at 1024 about 81.3) are correct. They are unverified.
- Run a targeted literature search for the four gaps in section 4.
- Measure the non-determinism floor on the target hardware.
- Use a second model family before any general claim.

## 10. Potential publication direction
An analysis or empirical-study paper on how generation caps and eviction budgets interact, with a mechanism section only if Q2 finds a separating set. A venue is not chosen. See `PAPER_PLAN.md`.
