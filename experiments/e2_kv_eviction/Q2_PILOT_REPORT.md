# Q2 pilot report (2026-12-11, private; feasibility only; eviction is simulated by attention masking)
Masking removes access to KV entries. It does not free memory and shows nothing about serving efficiency. A 20-prompt pilot is a feasibility check, not confirmatory evidence.

## Environment (measured)
- Apple M5, 16 GB, PyTorch 2.15 MPS, transformers 5.27, scratch venv `prep/kv_pilot/.venv`, weights in `prep/kv_pilot/hf_cache` (3.3 GB). No project environment touched.
- Model: DeepSeek-R1-Distill-Qwen-1.5B. Reasoning-capable, small, used by published eviction work (R1-distill family).
- Memory: 3.6 GB (bf16), 7.2 GB (fp32). Speed on MPS, eager attention: 19 tok/s (bf16, HF path), 28.7 tok/s (bf16, custom loop), 13 to 17 tok/s (fp32). Score arm (attention output each step) is slower.
- **fp16 produced NaN logits** (Qwen overflow). My first apparatus test passed vacuously because argmax of NaN is a fixed token. I caught it, added a NaN check, and switched to bf16. Both fp16 outputs are kept in `test_apparatus_fp16_output.txt`.

## Apparatus validation (prep/kv_pilot/test_apparatus.py; outputs test_apparatus_{bf16,fp32}_output.txt)
| Check | Result |
|---|---|
| Greedy run repeated is deterministic | identical tokens, logit diff 0 |
| All-visible mask equals unmodified HF path (100 steps) | tokens identical (bf16 and fp32) |
| Mask equals physical removal of cache entries (120 steps, 100 evictions, fresh entries appended every step) | fp32: max logit difference 1.6e-5, argmax agreement 100%. bf16: max difference 0.29, argmax agreement 98.3% (rounding at near-ties). Control (masked vs all-visible): 12 to 14. |
| Masked entries get zero attention; restored entries get nonzero attention | 0.000 on masked; up to 0.17 to 0.18 on restored. After unmasking all, logits equal the no-mask path (diff 0). |
| Paired fork with same seed and prefix | identical tokens and identical eviction schedule |
| Restore fork diverges only at or after the restore step | first differing token after the restore step (index 68 in fp32, 81 in bf16 for restore at step 60) |
Conclusion: the mask apparatus is correct in fp32 to 1e-5. In bf16 it matches within rounding but flips about 2% of near-tied argmaxes against physical removal. All pilot arms share the same dtype and code path, so the comparison is internally consistent. A dtype-sensitivity replicate in fp32 is a cheap follow-up if results look borderline.
Not yet validated: restoration of a large set after a long run; multi-head differences (eviction is global across layers and heads, not per head); the score arm's attention-score bookkeeping beyond the logic check (accumulated attention across steps is not independently verified).

## Policy definitions as implemented
- Score: H2O-style accumulated attention, averaged over layers and heads, taken from the new token's attention row at each step (prompt tokens start with the last prompt row's attention). Evict the lowest-score eligible entry whenever visible count exceeds the budget.
- Random: uniform over the same eligible set with the same budget. Three seeds per prompt.
- Protected: first 4 tokens (sinks) and the last 32 tokens. Prompt tokens are eligible for eviction.
- Budget: a fixed fraction of the prompt's own reference length (prompt plus full-cache generation). Greedy decoding. The reference run is the full-cache run of the same code.

## Preserved negative finding: greedy full-cache references
Two greedy full-cache reference runs I started first (q271 level 4, cap 3072; q225 level 3, cap 2048) did not emit EOS. The q225 trace showed repeated "Wait, so that's 111." cycles and re-checking, a rumination state without eviction. This shows the 1.5B model under greedy decoding is a poor baseline for "a terminating trajectory": many full-cache prompts do not terminate. I deleted those two run files when switching to sampling (my mistake: they should have been kept; the numbers above are from the log). The pilot therefore uses sampling (temperature 0.6, top-p 0.95, as the model authors recommend) with common random numbers: the same uniform draw per step index in every arm, so arms differ only through the distribution they induce. Pairing is exact only until the first step where the arms' next-token distributions differ enough to change the sampled token.

## Screening v2 interim (2026-12-11, before the screen finishes)
Criteria v2 (declared before any eviction run, never changed): MATH-500 levels 1-2, seeded shuffle 11, sampling T 0.6 top-p 0.95, two independent full-cache noise seeds, include only if both emit EOS within 1536 tokens and the first has >= 500 tokens. Decisions in `prep/kv_pilot/screening_log.jsonl`; run files read-only, indexed in `runs_index.jsonl`.
Interim: 4 of 4 level 1-2 prompts (q113, q121, q246, q350) did not emit EOS within 2048 tokens. Combined with the four earlier excluded level 2-3 prompts and the two earlier greedy references, 0 of 10 full-cache runs terminated within the cap.
Apparatus check on those traces: the prompt uses the model's chat template; p_eos is exactly 0.0000 throughout (max over 2048 steps), the text is still in the reasoning phase (no `</think>`, no `\boxed`), and the content is coherent but slow, with arithmetic self-doubt ("500*500 is 550,000? ... Wait"). I see no sign of a decoding or masking bug in the full-cache arm, but I have not run an independent reference (for example a different library) on these prompts. So the limitation is: the 1.5B model needs more than 2048 tokens even on easy MATH items. At 17 to 22 tok/s a 4000 to 8000-token run takes 3 to 7 minutes; 20 prompts x 7 runs would take about 7 to 16 hours of continuous MPS time. That is outside "bounded", so I have not done it.
Provisional reading (unchanged until the screen ends): gate C for this model/workload/machine combination, not a verdict on the phenomenon.

---
## Screening stopped early (2026-12-11, user-directed) and diagnostic study D1/D2
**Protocol stop.** Screening v2 was stopped after 5 prompts with 0 inclusions (q113, q121, q246, q350: no EOS in 2048 tokens; q265: EOS at 1607, above the 1536 limit). The planned 40 were not completed. Criteria were not changed. All run files are preserved read-only (`prep/kv_pilot/runs/`, `screening_log.jsonl` ends with a PROTOCOL_STOPPED_EARLY record).
**Diagnostic D1** (`prep/kv_pilot/diag_hf.py`, outputs in `diag/`). Standard Hugging Face `generate()` (sdpa attention, bf16, the model's own generation_config: T 0.6, top-p 0.95, default top-k 50), prompts fixed in advance, higher caps:
| prompt | seed | cap | result |
|---|---|---|---|
| q265 | 1 | 3000 | EOS at 1756 |
| q113 | 1 | 4096 | EOS at 2178 |
| q246 | 1 | 4096 | EOS at 1153 |
| q246 | 2 | 2500 | EOS at 1732 |
| q246 | 3, 4, 5 | 2500 | no EOS at the cap (3 of 3) |
| q350 | 1 | 4096 | EOS at 1703 |
| q121 | 1 | 4096 | EOS at 1011 |
One run (q246, cap 4096) first aborted with a Metal compiler error unrelated to the model; I reran it. 
Readings, narrowly:
- Template, EOS id, prefix: the template ends with `<think>\n`, EOS id 151643 equals generation_config's, p(EOS) reaches 1.0 at the final token of every terminating run. No configuration error found.
- **Right-censoring, not looping.** The 3 non-terminating HF runs (q246 seeds 3 to 5, cap 2500) have no periodic suffix by my definition, contain no `\boxed`, and p(EOS) is exactly 0 (float32, unrounded) in the last 200 steps: unfinished reasoning at the cap. Of 8 HF runs, 5 terminate at 1011 to 2178 tokens. Under the 2048 cap, q113 (2178) would have been censored too.
- **Seed dependence is large.** q246: 2 of 5 HF seeds terminate within 2500 tokens. A single baseline run therefore says little about a prompt; this supports the user's concern about selecting on one trajectory.
**Diagnostic D2** (`diag_rig.py`). (a) Teacher-forcing the HF traces through our decode loop gives per-token log-prob differences vs one parallel HF forward pass of mean 0.006 to 0.013 (p95 0.04 to 0.07, max 0.19), and an identical mean log-prob (-0.434 vs -0.434 on q246). The sampler matches HF's temperature + top-p distribution (total variation 0.003 on a synthetic logit vector; unit test only). (b) Our loop sampled with 2 noise seeds on q246 and q121 up to 1800 tokens: 0 of 4 terminated. HF terminated within 1800 on 3 of 6 comparable runs (q246: 1153, 1732 of 5 seeds; q121: 1011 of 1). With these counts the discrepancy is not established: for q246 alone, P(0 of 2 | rate 2/5) is 0.36. For q121, one HF run is not enough. I cannot rule out a subtle difference in our loop (eager attention with explicit mask vs sdpa; mean sampled-token surprisal is higher in our runs on both prompts, 0.49 to 0.50 vs 0.43; 0.33 vs 0.21) or that it comes from the different trajectories. **Resolution options:** (1) use an established implementation (kvpress, which hooks HF's own forward and cache) for any further eviction experiment; (2) one bounded diagnostic of ~8 more runs per implementation on the same two prompts with identical caps, ~25 minutes of local GPU. I did not run it because the user redirected the project toward established-implementation comparative studies.
**What this does to the pilot gate.** A, B, D cannot be assigned: no eviction run was made. C stands for this model, machine and 2048 cap: the model is not unsuitable for the phenomenon (it terminates, in 1.0 to 2.2k tokens, when it terminates), but a bounded local pilot is not feasible, because the termination rate at a cap depends on seed and cap, so a clean "terminates under full cache" population needs many full-cache runs per prompt first.
