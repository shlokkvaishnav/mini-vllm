# Three ranked empirical questions (2026-12-12)

Status: recommendation for the owner. Nothing is launched. C1 was not treated as a winner. This file follows [`FULLTEXT_REVIEW_2026-12-12.md`](FULLTEXT_REVIEW_2026-12-12.md). Compute figures are my estimates and are marked as assumptions. Metric names follow [`../METRICS.md`](../METRICS.md).

## What changed after the full-text read
- The sensitivity of **accuracy** to the cap has one null result (EpiKV, doubling 8k to 16k). That weakens "the ranking changes with the cap" as an accuracy claim. It strengthens a different claim: more cap does not buy accuracy, but it does cost capacity, because a looping request holds its blocks until the cap. The open question is about **serving cost**, not accuracy.
- Every eviction paper I read uses a closed or offline batch. Two of the closest (Zipage, GrowPage) define throughput as total tokens over the makespan, and report accuracy beside it.
- Physical reclamation is solved for non-reasoning tasks in vLLM (vToken, KV-Compress). Reasoning-specific block questions are open but narrower than I thought.
- Two reasoning-serving papers (Zipage, GrowPage) were built on nano-vLLM, a small engine like Mini-vLLM. Small engines are an accepted research vehicle, if results are cross-validated.

## Ranking

| Rank | Question | Why this rank |
|---|---|---|
| 1 | **R1.** Under fixed GPU memory and open-loop arrivals, does the ranking of existing eviction policies by correct-answer throughput (CAT) differ from the ranking by accuracy or by tokens per second, and how does the generation cap change it? | Changes how eviction papers are evaluated. Decisive, cheap first gate. Cap is a deployment lever. |
| 2 | **R2.** Do logical cache savings become physical capacity for reasoning traces, and how do eviction granularity, block size and reclamation change achieved concurrency, termination and CAT? | The only question where Mini-vLLM's own block manager matters. Weaker novelty (vToken, KV-Compress, Zipage). |
| 3 | **R3.** Do closed-batch speedups reported for eviction engines survive open-loop arrivals with a correctness-aware metric? | Re-evaluation of published claims. Cheap if code is released. Partly predictable from queueing theory. |

Interference of long or looping requests on other requests (your question 3) is a mechanism inside R1 and R3, measured as occupancy waste and tail latency. It is not a separate paper.

---

## R1. Does the policy ranking survive a correctness-aware, open-loop, cap-aware metric?

**Closest prior work and what it establishes.** EpiKV (loops dominate loss, one cap test, serving throughput with fixed 4,096-token decode). Hold Onto That Thought (policy accuracy and trace length, one cap, one request at a time). Zipage and GrowPage (accuracy and makespan TPS, closed batch). 2510.18672 (accuracy-aware serving evaluation under bursty load, no eviction). Random Attention (throughput ratio changes with generation length, closed system).

**What remains unresolved.** CAT for eviction policies under open-loop load. The cap as a factor for serving cost. Whether accuracy ranking and CAT ranking differ at all.

**Strongest argument for.**
- Every comparison I found reports accuracy and tokens per second apart, under closed batches. A policy that wins both could still lose on CAT, if its failures are loops that occupy blocks for thousands of steps.
- A cap value is an operator decision today, with no evidence base.
- A clear negative result is also publishable and useful: "accuracy ranking is enough".

**Strongest argument against.**
- CAT may be a deterministic function of accuracy, mean length and cap-hit rate. If so, the "new metric" adds nothing a careful reader could not compute from per-request records. The first gate tests exactly this.
- EpiKV found accuracy insensitive to the cap. Policies at equal accuracy may differ little in CAT. Reversals may need extreme budgets.
- New policies keep reducing loops (EpiKV, LoopGuard). The gap may close as methods improve.

**Practical significance.** If rankings reverse: papers should report CAT, loops and the cap beside accuracy, and deployments should set caps by policy. If not: operators can pick by accuracy and cap by a simple rule. Both outcomes change practice a little.

**Minimal decisive design.**
- *Gate G0 (no GPU).* Take per-request records that other papers released or that Stage A produces: outcome, length, loop flag, per policy. Compute CAT from a queueing model with fixed memory (label S, from released data). Ask: do rankings by accuracy and by CAT differ? If never, stop.
- *Stage A (GPU).* Policy (full cache, H2O or SnapKV-D, R-KV, one loop-aware policy such as EpiKV) x budget (3) x two model families x 500 prompts x 3 seeds. Under greedy or fixed-seed decoding, outcomes at shorter caps are prefixes of the longest run, so the cap factor (4k, 8k, 16k) costs no extra generation. Check this with one control. Record termination, length and loop flag per request.
- *Stage C (GPU).* Open-loop Poisson arrivals at 3 load points, 2 caps, full cache plus 2 policies at one budget, in vLLM (or nano-vLLM). CAT, tokens per second, p50 and p99 latency, occupancy waste. 2 repeats.
- *Variables, confounders, baselines.* As in `../roadmap.md`. Confounders: per-policy scoring overhead, prompt mix, preemption, engine version. Baseline: full cache at the same load; random eviction at the same budget.
- *Uncertainty.* Prompt-clustered bootstrap. Rank correlation (Kendall tau) with an interval. Holm over the declared family. Held-out prompts for any threshold.
- *Interpretation.* Positive: a rank reversal between accuracy and CAT, with the interval excluding no change, in at least one model family and confirmed in the second. Negative: rankings agree within the interval at every load and cap. Inconclusive: engine overhead differences exceed the effect.

**Compute (assumptions, not measured).**
- G0: CPU only, minutes to hours.
- Stage A: 500 prompts x about 6k to 8k tokens x 13 cells x 3 seeds is about 120M to 160M generated tokens per model. At an assumed 2,000 to 3,000 tokens per second in vLLM, that is about 15 to 25 GPU hours per model. In a slower harness (about 500 tokens per second) it is about 70 to 90 hours. This matches the earlier E2 estimate (8 to 43 h per model for a smaller design).
- Stage C: 3 policies x 3 loads x 2 caps x 2 repeats = 36 runs of about 20 to 30 minutes, about 12 to 18 GPU hours per model family.
- Total for one model family: about 30 to 45 GPU hours on an A100-class card, if vLLM ports exist. Needs an owner decision on hardware.

**Mini-vLLM's role.** None required. Use vLLM or nano-vLLM with released eviction code. Mini-vLLM could supply the exact occupancy accounting for the mechanism analysis only after its GPU path is verified, and any such result needs a vLLM repeat.

**Abandon if.**
- G0 shows accuracy and CAT rankings agree on every dataset and plausible load.
- A published study measures CAT or an equivalent for eviction under open loop (repeat the search before Stage A and before writing).
- Stage A shows no policy differs in termination from the others beyond seed noise.
- Hardware is unavailable for about 30 GPU hours.

---

## R2. Do logical savings become physical capacity on reasoning traces, and does block size or granularity matter?

**Closest prior work.** vToken (reclamation, non-reasoning, closed loop, block 16, fixed lengths). KV-Compress (block eviction per head, 500 output tokens). PagedEviction (block-wise eviction, LongBench, page sizes 8 to 32 for quality). Zipage and GrowPage (block 256 with a per-request block budget, reasoning, offline).

**What remains unresolved.** On reasoning traces: the effect of block size (8 to 256) and of granularity (token, block, per-request budget) on termination and on achieved concurrency, including preemption. All the memory results are for fixed-length or non-reasoning loads. Whether whole-block eviction raises loop rates is untested.

**Strongest argument for.**
- Block size is a free parameter that every engine fixes (16 or 256) with little evidence. Both extremes appear in the closest papers.
- Mini-vLLM has real control here. Its block manager and scheduler are small Python code. Liveness traces from a real run can be replayed through the allocator on a CPU with exact accounting.
- A deployer deciding whether to adopt a reclamation layer needs a measured capacity gain on reasoning traces.

**Strongest argument against.**
- vToken, KV-Compress and Zipage already show physical gains. The extra finding may be only "block size has a modest effect".
- Replay measures the allocator, not the model. If block-level eviction changes which tokens stay, replay is invalid, and real runs need an engine with eviction (which Mini-vLLM lacks).
- Mini-vLLM's throughput and GPU path are unverified. A reviewer may distrust a small-engine capacity claim.

**Practical significance.** A rule for choosing block size and reclamation mode for reasoning serving. Possibly a warning that whole-block eviction hurts termination.

**Minimal decisive design.**
- *Step 1 (CPU).* Replay recorded token-liveness traces from Stage A through allocators with token-level (no reclamation), repacking, and whole-block rules, at block sizes 8, 16, 32, 64, 256. Output: allocated blocks, fragmentation factor, achieved concurrency in a fixed pool, preemption count. Label S, with the allocator exact and the timing assumed.
- *Step 2 (GPU).* For the 2 or 3 settings that differ most, run real eviction in one engine (vLLM with vToken-style code, or a patched nano-vLLM or Mini-vLLM) and measure termination, accuracy, concurrency and CAT. Label M.
- *Analysis.* Paired comparison at equal logical budget. Prompt-clustered bootstrap. Holm.
- *Interpretation.* Positive: block size or granularity changes termination or achieved concurrency by an amount whose interval excludes zero, in the engine run. Negative: effects only in replay, or none. Inconclusive: engine difference exceeds the effect.

**Compute (assumptions).** Step 1: CPU, hours. Step 2: about 5 to 15 GPU hours per setting for termination and CAT on 200 to 500 prompts, so 15 to 45 GPU hours for 3 settings. Needs Stage A traces first.

**Mini-vLLM's role.** Real, but narrow: an instrumented allocator and scheduler for replay (Step 1) and possibly for Step 2 if eviction hooks are added and its GPU path is verified. It must be cross-checked in vLLM. This is the only question where the engine gives a genuine experimental advantage.

**Abandon if.**
- Replay shows no meaningful differences across block sizes (below about 5% in achieved concurrency).
- Full-text check of vToken's appendices or a newer paper already sweeps block size on reasoning traces.
- Mini-vLLM's GPU path cannot be verified (Triton kernel or real-model runner fails), and a patched vLLM or nano-vLLM would do the same work.

---

## R3. Do closed-batch speedups survive open-loop arrivals with a correctness-aware metric?

**Closest prior work.** Zipage (2.1x TPS at about 95% of full-KV accuracy, offline). GrowPage (+64.3% and +60.2% TPS, resident concurrency 121 versus 100, offline, makespan TPS). Random Attention (0.52x to 2.7x depending on generation length, closed). 2510.18672 (open-loop evaluation without eviction). Gao et al. (compression gains vanish when lengths grow).

**What remains unresolved.** Whether the headline speedups hold when requests arrive over time, queues form and tails matter, and when throughput counts only correct, in-time answers.

**Strongest argument for.**
- Makespan TPS is dominated by the slowest requests in a batch. An open-loop test removes that artifact. Code for Zipage is public, so the re-run is cheap and directly checkable.
- The result is easy to explain and will be read by practitioners.

**Strongest argument against.**
- Queueing theory predicts that a throughput gain at saturation becomes a latency gain at load. The expected result is "the gain shrinks but remains". That is less surprising.
- It is a re-evaluation paper. Venues may prefer a new finding. It depends on others' code and on released checkpoints.

**Practical significance.** Tells operators which published speedups to expect under real arrival patterns.

**Minimal decisive design.**
- Take the public Zipage engine and the Nano-vLLM baseline (same code base). Two models, AMC23 and GSM8K mix. Offline run reproduces the paper's TPS (gate). Then drive both with open-loop Poisson arrivals at 3 loads. Record CAT, p50 and p99 latency, goodput at a latency limit. 2 repeats.
- *Interpretation.* Positive: the speedup under open loop differs from the offline speedup by more than the run-to-run interval, in either direction. Negative: the same within the interval.

**Compute (assumptions).** Reproduction gate: about 3 to 6 GPU hours. Open-loop runs: 2 engines x 3 loads x 2 repeats x about 30 minutes, about 6 GPU hours per model. Total about 10 to 20 GPU hours per model on one A100.

**Mini-vLLM's role.** None. Zipage and nano-vLLM are the right baseline. Using Mini-vLLM would break comparability.

**Abandon if.** The reproduction gate fails (offline numbers not reproducible within 10%). Zipage code is unavailable. The open-loop result matches the offline result within the interval at all loads (then report as a short null result).

---

## Alternatives beyond eviction (checked, not recommended now)
Quick check of interactions among paged allocation, scheduling, batching and heterogeneity:
- Preemption policy under long reasoning decode (earlier C7). Zipage notes periodic throughput drops from preemption in nano-vLLM. No study found that isolates it, but the effect is classical queueing and recompute cost. I rate novelty low.
- Reasoning budget and scheduling under heterogeneity (C3). Covered in part by 2510.18672 and queueing analyses (2601.10274).
- Quantization x eviction (C4). Crowded (2510.10964 and others).
None beats R1 to R3 on evidence found so far. A targeted full-text check of 2510.18672 would be needed before dismissing a scheduling-centered question.

## Recommendation
The evidence supports **one direction, narrowed: R1**, with these conditions:
1. G0 (CPU-only, from released per-request records) must show that accuracy and CAT rankings can differ. If not, stop and report the null.
2. Keep R2 as a conditional follow-up that uses Mini-vLLM. Do not start it before Stage A traces exist.
3. R3 is a cheap companion, not a replacement. It can be a section of R1 if its reproduction gate passes.
4. Do not present R1 as novel before a final repeat of the search. It rests on absence across about six search rounds.

Mini-vLLM's honest role: a supporting instrument for R2 and for occupancy accounting. For R1 and R3 the engine is not needed. Forcing it into R1 would hurt comparability. If you need a strong tie between the project and the research, R2 is the only real one, and it is the weaker paper.

## What is needed from the owner
- GPU access (type and hours) for Stage A and C.
- Whether to run G0 now (it needs only released data and CPU, small downloads). It does not touch the replica experiments if run with low priority.
- Whether to verify Mini-vLLM's GPU path before any R2 work (a short run on a rented or Kaggle GPU).
