# Literature findings for topic selection (2026-12-12)

This file lists the closest papers found for the Mini-vLLM research topic. It does not repeat the earlier notes in [`../literature/inference_efficiency_notes.md`](../literature/inference_efficiency_notes.md) (KV eviction mechanism, stopping, scheduling theory). Read that file too.

## Reading levels (stated honestly)
I extracted the full text of each paper below with `pdftotext` and read the abstract, introduction, setup, throughput and efficiency sections, tables and limitations sections. I did not read every appendix line by line. A "limitations" section is named only when I found one. Paper claims marked (agent) come from a sub-agent summary of an HTML page, not from my own reading. The search was two rounds of web search plus these reads. It is not exhaustive. Venues are unverified.

| Paper | What I read | Setup (models, engine, load) | Metric | Relevance |
|---|---|---|---|---|
| Gao et al. 2503.24000 "Rethinking KV Cache Compression Techniques for LLM Serving" | Text extracted. Agent summary for Sec. 4 onward. | Llama and Mistral, KIVI, GEAR, H2O, StreamingLLM; Transformers and LMDeploy, not vLLM; A6000. One Poisson run for a router. No reasoning models. (agent) | Throughput, length-change ratio, LongBench negative samples. No joint accuracy-throughput metric. | First paper to show that compression can lengthen outputs and cancel throughput gains. Not on reasoning workloads. |
| Tian et al. 2512.07993 SkipKV | Abstract, intro, motivation, ablation, throughput section. | R1-distill models, MATH-500, AIME, GSM8K; A100-40GB; batch sizes 1 and 10; closed batch. | Accuracy, total token length, end-to-end throughput by batch size. | Reports that R-KV generates longer sequences at every budget, and that eviction methods fail in multi-batch settings. Proposes a method. No open-loop load. |
| Hold Onto That Thought 2512.12008 | Setup, tables 1 to 6, trace-length section. | 3 reasoning models plus Llama-3.1-8B; 8 benchmarks, 100 questions each; kvpress fork; one RTX A6000; cap 2048, greedy. | Accuracy, tokens/s at single request, trace length (figure). | Closest accuracy study of eviction on reasoning. Single request, one cap. Some SnapKV-D runs do not terminate (agent). |
| Random Attention 2609.03430 (Salesforce) | Setup, efficiency section, appendices F and G, discussion. | 4 models, 6 tasks; vLLM 0.19 with PagedAttention on one H200; 128 requests offered at once; 1k prompt, 8k or 32k generation; compared with one baseline (TriAttention) in vLLM. | Accuracy and tokens/s reported separately. Mean generation length is checked. | Shows that the compression benefit depends on generation length: at one 8k-generation operating point (512 requests offered, compressed runs held at a preemption-safe concurrency cap, full attention uncapped), Random Attention serves 0.52x to 0.96x of full-attention throughput. At 32k generations (128 requests) it serves 1.6x to 2.7x. Closed system, no arrival process, no correct-answer metric. |
| Not All Bits Are Equal 2510.10964 | Setup, results start. Summary for the rest. | Qwen3 0.6B to 32B; AIME25 and GPQA-D; GPTQ, R-KV, HQQ KV quantization; vLLM on one A100; offline max-throughput sweep. | Accuracy against analytic memory, parallel scaling, token budget. | Weight x KV x eviction x budget on one frontier. Offline, not load. |
| Reasoning LM Inference Serving Unveiled 2510.18672 | Abstract, intro, contributions, real-world workload section. | Reasoning against standard LLMs on vLLM; Gamma-distributed bursty workload generator; quantization, speculative decoding, prefix caching, KV quantization. | "ASU": accuracy plus provider-side plus user-side metrics. | Closest in method (accuracy-aware serving evaluation under a workload generator). It tests no KV eviction. It finds long-tail straggler requests and large KV fluctuations for reasoning models. |
| Queueing-aware reasoning tokens 2601.10274 | Abstract, model. | Analytical single server, Poisson arrivals, N task types. | Accuracy and mean system time. | Theory, not measurement. Related to Q3. |
| Pareto Atlas 2609.17863 | Abstract, intro, limitations paragraph. | Qwen2.5-7B-Instruct, vLLM 0.12, L4/A100/H100, 54 configurations, calibrated simulator; quality on GSM8K (200 questions, 5-shot). | Cost, quality, latency Pareto. | Non-reasoning model. Shows the simulator-plus-anchors approach. |
| More GPUs or a Smaller Cache? 2608.23962 | Abstract, intro. | Llama-2 7B and 70B; profiled simulator. | Cost per million tokens against latency. | Compression is cheaper than tensor parallelism in their model. Not reasoning. |
| Benchmarking KV-cache optimizations 2607.05399 | Abstract and intro. | Long-context LongBench tasks; Llama-3.1-8B, Mistral-7B; KIVI, TurboQuant, SnapKV, CaM. | Quality, throughput, TTFT, compression ratio by context bucket. | Long-input workloads. "Compression ratio alone is a poor predictor of end-to-end performance." Not long generations. |
| Divergence timing under eviction 2609.16617 | Abstract. | Llama-3.1-8B, Qwen2.5-7B; document continuation. | Mismatch decomposition. | Related to Q2 mechanism only. |
| CASCADE 2608.06557, Eviction as a scheduling decision (NeurIPS 2026 listing), robust KV management 2607.16892 | Abstract level only. | Serving systems with SLO-aware scheduling and KV tiering. | Goodput as SLO attainment, not correctness. | "Goodput" in this literature means requests meeting latency targets. |

## What the literature establishes (with limits)
1. Compression can lengthen generations. Shown for non-reasoning models (Gao), and for reasoning models under R-KV (SkipKV) and low budgets (Hold Onto That Thought).
2. The throughput benefit of eviction depends on generation length and on scoring overhead in a paged engine (Random Attention: 0.52x to 0.96x at 8k generations, 1.6x to 2.7x at 32k, closed system).
3. Non-termination, not wrong reasoning, explains much of the accuracy loss under eviction (EpiKV, earlier notes).
4. Accuracy-aware serving evaluation exists for reasoning models without KV eviction (2510.18672).
5. In serving-systems papers, "goodput" means SLO attainment, not correct answers.

## What I did not find
- A study that evaluates KV eviction policies on reasoning models with an open-loop arrival process and a metric that counts only correct, completed answers.
- A study of how the generation cap changes the ranking of eviction policies when load is fixed.
- A measurement of the capacity wasted by non-terminating generations that hold KV blocks until the cap.
- A study of block size or block-granular eviction on long reasoning traces (the search found only the original PagedAttention analysis on ShareGPT and Alpaca).
Absence in two rounds of search is weak evidence. Repeat the search before any claim.

## Not read or not read fully
2604.19157 (SAW-INT4, the PDF is over the fetch limit), 2610.03027 (TaSQ), 2608.00902 (agent compaction), 2606.26472 (EpiKV, text extracted but only the earlier notes' summary used), appendices of all papers above, and follow-ups after October 2026 beyond the lists returned by search.
