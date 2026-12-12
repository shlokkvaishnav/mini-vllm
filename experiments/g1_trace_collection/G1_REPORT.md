# G1 report: retention traces of existing policies

Date: 2026-12-13. Status: exploratory result. No research group has approved any direction. Evidence labels: M measured, S simulated (BlockManager replay), A assumed. All tables are in `results/G1_results.md`.

## 1. What was run

- Host: the Nirma server (`digixlt`), RTX 5000 Ada 32 GB, driver 570.133.07, one free GPU, no foreign compute process, in a separate workspace `shlok/mini_vllm_compute/`. It is not the replica-diversity workspace. One CPU core per job, `nice -n 19`.
- Model `DeepSeek-R1-Distill-Qwen-1.5B`, revision `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`. R-KV at commit `bdf3e06a45ae40473119d9f2aba2a326728daf63`. torch 2.7.1, transformers 4.55.4. Full lists: `data/provenance/` (not on GitHub).
- Configurations: full cache, R-KV (budget 1024), StreamingLLM (budget 1024, 4 sink tokens). Same prompts, same seed 42, temperature 0.6, top-p 0.95, total length 8192. Compaction every 128 tokens.
- GPU time used: 3 h 13 min of the 4 h cap (counted from 17:36:48Z). About 17 min of this went to launch faults (see section 6).
- **Non-interference test (done first): PASS.** Greedy decoding, 10 prompts, original code against patched code with recording: 10 of 10 token sequences are identical (`data/noninterference_greedy.md`).
- **Memory and batch size:** the non-interference pair peaked at 4.1 GB (batch 10). Main runs at batch 25 peaked at 10.0 GB (full), 5.4 GB (R-KV), 5.0 GB (StreamingLLM). Batch 25 fit. The three main runs ran at the same time.
- **Prompt-count reduction rule applied.** Decode speed on this host was about 0.55 s per step (the host CPU is about 35 times slower than a laptop core on a Python loop test, and the host was loaded by other users' jobs). The 100-prompt projection was far above 8640 s. The pre-declared rule therefore cut the run to **25 prompts** (the first 25 MATH prompts, identical for all three configurations). Seeds 43 and 44 were **not run**: a run needs about 75 min and 46 min of cap remained.
- Results were copied to the Mac and checked by sha256 (78 of 78 files match). Then the server workspace was cleaned (only my own folder).

## 2. Results, short

| run | accuracy | cap-hit | mean length |
|---|---|---|---|
| full | 0.72 | 0.12 | 2554 |
| R-KV | 0.36 | 0.56 | 5049 |
| StreamingLLM | 0.60 | 0.24 | 2570 |

M. N = 25, one sample each, one seed. R-KV against full: accuracy -0.36 [-0.60, -0.16], cap-hit +0.44 [+0.20, +0.64], McNemar p = 0.003. StreamingLLM against full: -0.12 [-0.28, +0.00], p = 0.25.

R-KV keeps different tokens per head (M): the union over heads is 3.35 times the per-head budget. Evicted runs are short (median 3 tokens, p90 19). StreamingLLM keeps one shared set (union 1.00) and evicts one long contiguous run. With one shared block table and R-KV, the replay needs 4.3 times more block memory than live tokens at every block size. A table per head with repacking needs 1.0 to 1.3 times.

Unsuccessful generations hold most of the cache: 94% of R-KV token-steps belong to requests that were not correct, 88% to requests that hit the cap.

## 3. Answers to the six questions (pre-declared criteria only)

**Q1. Do real patterns support the R2 simulation? No.** R-KV median run length is 3 (below 16), so the first condition holds. The second fails: measured gain at B=16 is 0.17 to 0.21 (shared) against 0.64 and 0.77 for the assumed rows. The difference is far above 25%. The R2 synthetic numbers are retired. The measured rows are lower because real R-KV runs hit the cap often (56%) and so produce fewer correct answers per step.

**Q2. Do block size and reclamation interact materially? Yes by the letter of the criterion.** StreamingLLM, pool 32000: gain 6.41 at B=8 against 2.48 at B=256 (ratio 2.6). R-KV with a table per head: 1.9. Repack against empty for StreamingLLM at B=256 is +31%. For R-KV with a shared table the gain is flat (ratio 1.05) and stays far below 1. Caveats: StreamingLLM's liveness is a closed form (sink plus recent window), so its block behaviour is predictable without a replay. Pool 64000 gives `nan` for several StreamingLLM rows (the full cache baseline has zero correct answers per step at that point), so those rows carry no information. The effect is simulated (S) with assumed equal step time and free recompute (A).

**Q3. Is it established in published work? Mostly yes.** Reclamation at block level (vToken, PagedEviction) and per-head block tables (KV-Compress) are published. Of the three "beyond published" categories of `PROTOCOL.md`: (i) measured retention structure on reasoning traces: the union of 3.35 is a measurement I did not find in the section 7 table, but it is a descriptive result for one model and 25 prompts; (ii) shared table cost: follows directly from KV-Compress's argument for per-head tables; (iii) interaction with termination and unsuccessful generations: seen here (section 2), but from one seed. The allowed targeted literature check for (ii) was not run in this session. I do not claim a beyond-published item as established.

**Q4. Is Mini-vLLM a meaningful instrument? Not shown.** The replay through the real `BlockManager` showed preemption effects at the pool limit (for example the many `c` values near 7 to 9 for R-KV shared tables). Most of the numbers, however, a block-count formula would also give. No model ran in Mini-vLLM. All block numbers are S.

**Q5. Enough for a full empirical paper? No.** Q2 is yes, but: no item is shown as beyond published (Q3); seeds 43 and 44 do not exist, so termination differences count as suggestive only; the sample is 25 prompts on one 1.5B model; and no real-engine plan within 40 GPU hours was shown to be feasible (the host here decodes about 0.55 s per step, so a real-engine study on this host would not fit).

**Q6. What to retire.**
- R1 composite-metric headline: retired (G0).
- R2 synthetic liveness numbers: retired (Q1 fails).
- Block-size study as a stand-alone topic: the effect exists only in simulation and is largely published, so it is retired as a paper topic. It may stay as a short engineering note.
- The R1/R2 pair as a full empirical paper topic: **retired** (Q5 fails).

## 4. Recommendation

**Retire the proposed research direction as a full empirical paper. Do not start another feasibility study.** The evidence: the simulation assumptions fail against real traces (Q1), the remaining effects are simulated and mostly published (Q2, Q3), replication is absent (Q5), and the instrument value of Mini-vLLM is unproven (Q4).

What survives, for the owner to use or drop:
- One measured observation that is worth a short note and not a paper: R-KV retention differs per head (union 3.35 times the budget) while StreamingLLM retention is shared. A shared block table therefore wastes about 4 times the memory under R-KV.
- One observation with a clear caveat: at budget 1024 and cap 8192, R-KV had much lower accuracy and a higher cap-hit rate than the full cache in this run (0.36 against 0.72). Published R-KV results differ. A configuration difference in my HuggingFace run (batch 25 static batches, one seed, 25 prompts) cannot be excluded. Do not cite this as a finding about R-KV.
- Mini-vLLM stays an engineering project, with its engine unchanged.

Under the registered rule, the next step is to reconsider the topic. This report proposes no new study.

## 5. Limits

25 prompts, one model, one seed, one budget, closed static batches (not serving). Wall time reflects a loaded host. Block-level results are replay (S) with assumed equal step time and free recompute (A). The replay uses the trace of each request as measured, and it does not model the effect of a different allocator on generation.

## 6. Operational changes and faults (all recorded)

1. Two launch faults in `run_all.sh` (argument index; missing module path) cost about 17 min of the cap. No model work was lost.
2. The analysis helper `replay_traces.py` counted the live tokens of R-KV after compaction as the budget. In real traces left padding slots are marked -1 in the keep masks, so live tokens are now counted from the masks. The non-interference trace check now uses the padded length that triggers compaction. Both are corrections to my analysis code, made before any result was read, and they do not affect generation.
3. The non-interference pair ran at batch 10, the main runs at batch 25 (pre-declared).
4. A wall-clock stop (7 min before the cap) was added as a safety net. It did not trigger.
5. The main runs ran in parallel in three processes, not in sequence. The pilot stage was dropped (the non-interference runs gave the timing).
