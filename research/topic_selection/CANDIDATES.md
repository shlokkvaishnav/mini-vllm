# Candidate research directions

Seven candidates. Each answers the ten required questions. Scores are 1 (poor) to 5 (strong) and are my judgement. Evidence comes from [`LITERATURE_FINDINGS.md`](LITERATURE_FINDINGS.md) and the earlier preparation in `../` (E2, Q2, Q3). All candidates use existing methods. None needs a new algorithm.

Terms. **Correct-answer throughput (CAT)**: correct, completed answers per second per GPU, under a fixed GPU, fixed memory and a stated arrival process. A generation that hits the cap and has no answer counts as zero. **Cap hit**: a generation that reaches the generation limit.

---

## C1. Does the throughput gain of KV eviction survive generation-length inflation and cap hits? (compression x generation budget x serving load, measured as CAT)

1. **Question.** For reasoning models, at fixed GPU and memory, how do eviction policy, cache budget and generation cap interact with offered load to set CAT? Does the ranking of policies by tokens per second differ from the ranking by CAT? Where is the crossover load or generation length below which compression lowers CAT?
2. **Established.** Compression can lengthen outputs and cancel throughput gains (Gao et al., non-reasoning). R-KV lengthens reasoning traces at every budget (SkipKV). Throughput benefit depends on generation length and on scoring cost in paged serving (Random Attention, closed system). Non-termination explains much accuracy loss (EpiKV). Our own pilot: 0 of 10 full-cache runs of a 1.5B reasoning model ended within a 2048 cap, while Hugging Face `generate()` ended 5 of 8; E1 data show 76.6, 45.3, 30.0 and 19.4 percent of generations unfinished at caps of 1024, 2048, 3072 and 4096.
3. **Unanswered.** CAT with an open-loop arrival process. Cap x policy interaction. The capacity wasted by generations that hold KV blocks until the cap. Whether tokens/s rankings reverse under CAT. Interaction with preemption and admission.
4. **Why it matters.** Eviction papers report accuracy at a budget and throughput in separate tables. An operator needs accuracy and capacity together. If a policy raises tokens/s but lowers CAT, the standard comparison misleads.
5. **Interactions.** Policy x budget x cap x load x model size; cap hits x concurrency; trace-length inflation x batch size; scoring overhead x paged engine.
6. **Mini-vLLM advantage.** Low for headline numbers. Reasoning models need CUDA, and library-grade eviction (R-KV, kvpress) runs in Hugging Face or vLLM ports. Mini-vLLM could give scheduler-level instrumentation (block occupancy, preemption counts) but a custom engine weakens external validity. Use external engines, as the owner directed.
7. **No new algorithm.** Yes. Existing policies, existing engines, new controlled comparison and a metric.
8. **Resources.** Stage A accuracy and length distributions: the E2 plan (about 8 to 43 GPU-hours per model, assumption). Stage B engine timing curves (decode-step time against batch size, live KV and compression overhead): a few GPU-hours. Stage C load experiments: a trace-driven replay of Stage A lengths and correctness through a simulator calibrated on Stage B, plus real vLLM validation at about 3 load points: about 10 to 20 GPU-hours (assumption). One A100 or H100 class GPU.
9. **Design.** (a) Gate: repeat the E2 Stage 0 reproduction. (b) Stage A: MATH-500 and one more benchmark, two reasoning model sizes, policies {full, H2O, SnapKV-D, R-KV, random}, budgets {512, 1024, 2048}, one long run per question censored to shorter caps, 3 seeds. (c) Stage B: measure engine cost curves. (d) Stage C: sweep arrival rates with Poisson and bursty (Gamma) arrivals; report CAT, p50 and p99 latency, SLO attainment, cap-hit rate, preemptions. Validate the simulator against real runs; report the error. Pre-declare the primary contrast: policy ranking by CAT at fixed load against ranking by tokens/s.
10. **Risks.** (i) Concurrent work (three related papers appeared between Aug and Sep 2026). (ii) Simulator error. (iii) A boring result: rankings agree. That is still a result, but a weaker paper. (iv) Library versions pin conflicts. (v) Cap hits depend on seed, so many runs are needed. (vi) "Throughput" with different kernels is not comparable across engines.

Scores: novelty 3, significance 4, feasibility 4, publication 4, alignment 5.

---

## C2. Generation cap changes the ranking of eviction policies (censoring-aware accuracy study; the E2 design)

1. **Question.** Does the policy ranking by accuracy at a 2k cap equal the ranking at 16k? How much non-termination is right-censoring?
2. **Established.** Eviction studies use one cap (2048 in Hold Onto That Thought; 16k to 32k in R-KV). EpiKV links cap hits to the loss. Our pilot found strong seed dependence of termination.
3. **Unanswered.** Cap x policy interaction with censoring handled explicitly.
4. **Matters.** Reported rankings may be cap artefacts.
5. **Interactions.** Policy x budget x cap x model size x seed.
6. **Mini-vLLM.** None.
7. **No new algorithm.** Yes.
8. **Resources.** E2 Stage 0 and 1: about 3 to 13 GPU-hours plus about 8 to 43 per model (assumptions in `../experiments/e2_kv_eviction/E2_GPU_SPEC.md`).
9. **Design.** As E2. It is Stage A of C1.
10. **Risks.** Rankings do not change; implementations differ; one benchmark.

Scores: novelty 3, significance 3, feasibility 4, publication 3, alignment 5. Standalone it is a smaller paper. As Stage A of C1 it carries no extra cost.

---

## C3. Reasoning budgets and scheduling under heterogeneous difficulty (measured, not simulated)

1. **Question.** Under mixed-difficulty load, does the best thinking budget or stop rule depend on queue state?
2. **Established.** Analytical queueing for token budgets (2601.10274). Simulated phase-aware scheduling (Pascal). Our Q3 simulations found classical least-attained-service effects.
3. **Unanswered.** Measured behaviour in a real engine.
4. **Matters.** Budget forcing is deployed without load awareness.
5. **Interactions.** Budget x difficulty mix x load x scheduler.
6. **Mini-vLLM.** Moderate: a small scheduler is easy to modify. But external validity is low.
7. **No new algorithm.** Mostly. Risk of drifting to a new policy.
8. **Resources.** Unknown until latency curves are measured.
9. **Design.** Q3 plan.
10. **Risks.** Known results; weak effect (Q3 workload gave only a 3-point lift); the contribution reduces to classical scheduling.

Scores: novelty 2, significance 3, feasibility 2, publication 2, alignment 3.

---

## C4. KV quantization x eviction x weight quantization on reasoning stability and serving cost

1. **Question.** Do KV quantization and eviction compound or interfere in termination, trace length and CAT? Does weight precision change it?
2. **Established.** Quantization of reasoning models mostly keeps length (2504.04823). KV quantization can hurt small models (2510.18672). One Pareto study mixes weights, KV quantization and eviction on Qwen3 (2510.10964). Low-bit KV can destabilize reasoning (TaSQ claim, not read).
3. **Unanswered.** Interaction effects on termination and CAT under serving.
4. **Matters.** Deployments stack these.
5. **Interactions.** Weight bits x KV bits x budget x cap.
6. **Mini-vLLM.** Low. Its quantization is memory-only and slower.
7. **No new algorithm.** Yes.
8. **Resources.** Larger grid: tens of GPU-hours.
9. **Design.** Factorial on two models.
10. **Risks.** Crowded area; the one existing factorial paper covers much; kernel availability.

Scores: novelty 2, significance 3, feasibility 3, publication 3, alignment 4.

---

## C5. Block size and block-granular eviction in paged KV caches on long reasoning traces

1. **Question.** How do block size and eviction granularity (token or block) affect fragmentation, compaction cost, accuracy and CAT on long generations?
2. **Established.** Original PagedAttention block-size ablation on ShareGPT and Alpaca. vAttention on kernel cost. Random Attention notes that compaction synchronizes batches.
3. **Unanswered.** Interaction of block size with eviction on long traces (not found in my search; targeted search still required).
4. **Matters.** Token-level eviction needs compaction. Block-level eviction is cheaper but coarser.
5. **Interactions.** Block size x eviction granularity x budget x trace length.
6. **Mini-vLLM advantage.** High. It has its own block manager. Block-level accounting is easy to instrument. Accuracy parts still need a reasoning model on CUDA.
7. **No new algorithm.** Yes, if only existing policies are made block-aligned. Block-aligned eviction may count as a variant.
8. **Resources.** Small for accounting. GPU-hours for accuracy.
9. **Design.** Replay traces through the block manager for fragmentation. Measure accuracy with block-aligned versions of existing policies.
10. **Risks.** Likely a modest systems note. Novelty unverified. Mini-vLLM kernels are not production grade.

Scores: novelty 3, significance 2, feasibility 5, publication 2, alignment 3.

---

## C6. Straggler requests and tail latency under compression with heterogeneous workloads

1. **Question.** Does eviction change the tail of the service-time distribution (stragglers) and the head-of-line blocking they cause?
2. **Established.** Reasoning models show straggler requests and KV fluctuation (2510.18672). Eviction lengthens traces (SkipKV).
3. **Unanswered.** Tail effects of eviction under load.
4. **Matters.** SLOs depend on the tail.
5. **Interactions.** Policy x difficulty mix x load.
6. **Mini-vLLM.** Low to moderate.
7. **No new algorithm.** Yes.
8. **Resources.** Reuses C1 data.
9. **Design.** An analysis section of C1.
10. **Risks.** Not enough for a paper alone.

Scores: novelty 3, significance 3, feasibility 3, publication 2, alignment 4. Fold into C1.

---

## C7. Preemption policy (recompute against swap) with and without KV compression

1. **Question.** Does compression change the best preemption policy under reasoning load?
2. **Established.** Recompute against swap on non-reasoning workloads (2410.17840). Simulated reasoning scheduling (Pascal).
3. **Unanswered.** Measured interaction with compression.
4. **Matters.** Small.
5. **Interactions.** Preemption x budget x load.
6. **Mini-vLLM.** Moderate (LIFO recompute implemented and tested).
7. **No new algorithm.** Yes.
8. **Resources.** Moderate.
9. **Design.** Engine ablation.
10. **Risks.** Small effect; engines already choose well.

Scores: novelty 2, significance 2, feasibility 3, publication 2, alignment 3.
