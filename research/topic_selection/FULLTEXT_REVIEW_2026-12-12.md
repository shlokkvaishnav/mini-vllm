# Full-text review of the closest papers (2026-12-12)

Status: literature record. No experiment ran. No model was downloaded. Only PDFs of papers were fetched, into a scratch folder outside this repository.

## How I read
I converted each PDF to text with `pdftotext` and read the sections named below myself. I did not read every appendix line by line. Where I only searched a section by keyword, the table says "keyword search". A claim marked **R** is reported by the paper and not reproduced. Venues are unverified unless a source named one. The search for citing work was web search only (no citation-graph tool), so it is incomplete.

| Paper | arXiv | Parts read | Parts not read in full |
|---|---|---|---|
| vToken | 2608.13263 | Abstract, sections 1 to 5 (design, setup, memory, SLA throughput, capacity frontier, overhead, sensitivity, prefix, correctness), discussion, related work | Appendices (if any), the second half of the sensitivity text by keyword only |
| EpiKV | 2606.26472 | Abstract, intro, section 3.2 and 3.3 (loops, serving), conclusion, limitations, appendix E.2 (cap), F.2 and F.3 (vLLM port, capacity), Table 35 text | Appendices A, B, D, other tables; the scoring method itself |
| PagedEviction | 2509.04377 | Abstract, limitations of prior work, setup, throughput section, page-size figures by caption | Most of the accuracy tables |
| KV-Compress | 2410.00161 | Abstract, intro, throughput setup and results, fragmentation argument, block-eviction design by keyword | Algorithm details, most LongBench tables |
| SABlock | 2510.22556 | Abstract, intro, keyword search for memory and vLLM | Method details, tables |
| Zipage | 2603.08743 | Abstract, design summary, setup, metrics, scheduling results, keyword search | Appendices, most ablations |
| GrowPage | 2609.03494 | Abstract, intro, setup and metrics, main results, counterfactual validation, keyword search | Theory, appendices |
| LoopGuard | 2604.10044 | Abstract only | Everything else |
| Earlier files | see `LITERATURE_FINDINGS.md` | Reading levels are listed there | |

## Paper notes (what each one establishes, and what it leaves open)

### vToken (token-level virtualization over PagedAttention)
- **Setup.** One H100. Mistral-7B and Llama-3.1-8B on ShareGPT and LongBench. A Qwen2.5-14B capacity check. Policies H2O, Scissorhands, Random. Greedy decoding. vLLM 0.18, block size at least 16. All runs use CUDA graphs.
- **Load model.** Closed loop. A concurrency scan (8 to 32). The latency limit (SLA) is 1.05 times the Naive-Evict p95 latency at concurrency 8. The capacity-frontier test sets the output length to 12,288 and checks which concurrency fits the block pool.
- **Metric.** Tokens per second under the latency limit. Memory utilization. Retained blocks per request. No answer correctness. A ROUGE-L check compares vToken with Naive-Evict, which apply the same eviction decisions. Output length ratio is 0.99, so reclamation adds no length change.
- **Establishes (R).** Token-level eviction leaves low-utilization blocks. 16K context, batch 16: most allocated blocks at or below 50% utilization, waste 40% to 60%. Reclamation reduces retained blocks by 27.2% to 72.3%, raises feasible throughput by 9.9% to 37.3% on Mistral (Random, H2O) and more for Scissorhands, and extends the feasible concurrency from 5 to 8 and from 11 to 22 under tight pools.
- **Does not establish.** Nothing on reasoning models. Nothing on termination. Output length is fixed or taken from the dataset, so eviction cannot change it. No open-loop arrivals. Comparison is only against the same policy without reclamation. Block size is fixed at 16 for the main results.
- **Authors' own limits.** Single node, single GPU, one KV cache group, shared-prefix blocks skipped. They list Zipage as concurrent work for reasoning.

### EpiKV (loops, not wrong answers)
- **Setup.** Two models distilled from DeepSeek-R1 (Llama-8B and Qwen-7B). Benchmarks include MATH-500, AIME and GPQA-Diamond. Greedy decoding. vLLM 0.11.2. One H100 for kernel and serving costs.
- **Establishes (R).** At tight budgets most of the accuracy lost to eviction comes from generations that loop to the length cap, not from wrong finished answers. Keeping more tokens by a fixed score can raise cap hits. Doubling the cap from 8,192 to 16,384 at budget 1,024 on 100 problems leaves accuracy within paired noise. 18 of 23 and 10 of 16 cap hits persist. EpiKV itself recommends reporting loops and wrong answers separately, together with the cap. A "rewound" versus "logical" position convention changes H2O from looping on every problem to competitive. Loops cost wall-clock time.
- **Serving measurement.** One H100, request counts from 1 to 512, every request decodes 4,096 tokens. The capped engine matches the uncapped engine once the uncapped pool is full. Longer lengths (16K to 65K) were not run in vLLM.
- **Does not establish.** No open-loop arrivals. No correct-answer throughput. No effect of loops on other requests. Only two models, greedy decoding, one budget for the cap test, two policies in the cap test.
- **Consequence for this repository.** Cap sensitivity of accuracy is already tested once, with a null result at one point. Cap sensitivity of serving cost is untested, and it should be large by construction, since a looping request holds its blocks until the cap.

### PagedEviction (whole-block eviction in vLLM)
- **Setup.** LongBench (long input, long output) for accuracy. Synthetic inputs for throughput: 1,024 input and 8,192 output tokens, 64 concurrent requests. A100 40 GB. Llama-3.2-1B, 3B, Llama-3.1-8B. Page size 8, 16 and 32 swept in accuracy figures.
- **Establishes (R).** Block-wise eviction without attention scores keeps accuracy competitive and reduces latency by about 10% to 12% against token-level baselines, and some throughput gain over a full cache.
- **Does not establish.** No reasoning models and no termination. Closed batch with fixed lengths. Page size effect measured on LongBench quality only.

### KV-Compress (paged compression with per-head rates)
- **Setup.** vLLM 0.6.0. Llama-3.1-8B on an L4 and Llama-3.1-70B-FP8 on an H100. 256 prompts, input length varied, **output fixed at 500 tokens**. Compression runs after prefill and whenever preemption would be forced. LongBench for accuracy with Mistral-7B and Llama-3.1.
- **Establishes (R).** Evicting contiguous blocks per head makes the theoretical compression physical. Up to 5.18x throughput through larger decode batches at compression rates 32 to 64 and context 6,000.
- **Does not establish.** Long outputs. Termination. Reasoning. Load other than a closed batch.

### SABlock
- Its "block" is a semantic compression unit, not a PagedAttention memory block. The paper targets long-context retrieval. I found nothing on physical memory reclamation or serving in it. It is not relevant to the block-granularity question, except as a warning that the word "block" means different things across papers. Reading level: abstract, intro, keyword search.

### Zipage (compressed PagedAttention for reasoning)
- **Setup.** Offline inference on nano-vLLM. A100. Qwen3-8B, DS-Llama-8B, Qwen3-32B (two GPUs). AMC23, GSM8K and a mix. Block size 256. Per-request budget of blocks. Maximum output 16,384 or 32,768.
- **Metrics.** Pass@1 and TPOT. TPS is total generated tokens divided by the time from the first request starting to the last finishing (makespan). Pass@1 and TPS are reported separately.
- **Establishes (R).** Compression integrated in a paged engine with a hybrid scheduler raises concurrency (100 to 200 range) and gives over 2.1x TPS at about 95% of full-KV accuracy.
- **Does not establish.** Open-loop arrivals. Correct-answer throughput. Effects of non-terminating requests on others. How the cap changes the ranking. Its Nano-vLLM comparison notes throughput fluctuation from preemption and offloading as lengths grow.

### GrowPage (on-demand KV budget per request)
- **Setup.** nano-vLLM, one A100 80 GB, block size 256, memory utilization 0.9, maximum output 32,768. GSM8K, MATH500, AMC23, AIME24, LiveCodeBench. Qwen3-8B and DS-Llama-8B.
- **Metrics.** Pass@1 and TPS, with TPS defined as output tokens over wall-clock from start of decoding until all requests complete. "Resident concurrency" reported (121 versus 100 at similar accuracy).
- **Establishes (R).** Adaptive per-request capacity gives a better accuracy-throughput point than a fixed budget (+64.3% and +60.2% average TPS against full KV).
- **Does not establish.** Open loop. Termination. A single combined correct-and-in-time metric. Whether the TPS gain holds when requests arrive over time.

### LoopGuard
- Abstract only. Reports that attention-based importance can score repetitive tokens highly, so eviction can amplify loops, and proposes a detector. Evidence for the loop mechanism. Not read further.

## Verified comparison matrix
Rows are the closest papers. A cell says what the paper does for the factor. "No" means I did not find it in the parts I read. It does not mean the paper never does it.

| Factor | vToken | EpiKV | PagedEviction | KV-Compress | Zipage | GrowPage | Random Attention | Gao et al. | SkipKV | 2510.18672 |
|---|---|---|---|---|---|---|---|---|---|---|
| Reasoning models | No | Yes | No | No | Yes | Yes | Yes | No | Yes | Yes |
| Eviction policy | 3 token policies | Own and 2 baselines | Own | Own | Own | Own | Own | Several | Own | None |
| Termination or cap-hit reported | No (length fixed) | **Yes** | No | No | No | No | Partly (length) | Length ratio | Length | Not applicable |
| Cap varied | No | **Once (2x), 2 policies** | No | No | No | No | 8k and 32k | No | No | No |
| Engine | vLLM 0.18 | vLLM 0.11.2 | vLLM | vLLM 0.6 | nano-vLLM | nano-vLLM | vLLM 0.19 | LMDeploy, Transformers | Own | vLLM |
| Load | Closed, concurrency scan | Closed, concurrency scan | Closed batch | Closed batch | Offline batch | Offline batch | Closed, fixed count | Mostly offline | Batch 1 and 10 | Gamma-bursty open |
| Throughput metric | Tokens/s under latency limit | Tokens/s | Tokens/s | Tokens/s | TPS (makespan) | TPS (makespan) | Tokens/s | Tokens/s | Tokens/s | Several (ASU) |
| Correctness enters the throughput metric | No | No | No | No | No | No | No | No | No | Reported beside it |
| Physical memory accounting | **Yes (blocks, frontier)** | Capacity projection and one measured curve | Not found | Yes (blocks) | Block budget, concurrency | Resident concurrency | Not found | No | No | KV swings |
| Block size varied | Limited (16 required, 32 and 48 in sensitivity) | No | 8, 16, 32 (quality) | Mentions (16 and 1,024 blocks) | Fixed 256 | Fixed 256 | No | No | No | No |
| Effects on other requests | No | No | No | No | Mentions preemption fluctuation | Concurrency only | No | No | Says multi-batch hurts | Stragglers noted |

## Answers to the six specific questions

1. **Are eviction-policy comparisons sensitive to generation caps?**
   - *Established.* One paired test: accuracy did not change when the cap doubled (EpiKV, 2 policies, 1 budget, 100 problems, greedy). The same paper says the cap decides how loops are counted. Another paper held 8k and 32k generation settings and found the throughput ratio changed (Random Attention, closed system).
   - *Open.* Policy ranking against the cap at several budgets. Serving cost against the cap. Evidence from sampling, not greedy.
2. **Are policies ranked by accuracy ranked differently by correct-answer throughput?**
   - *Established.* No paper I read measures correct-answer throughput under eviction.
   - *Open.* Everything. A ranking reversal is plausible (loops hold memory) but not shown.
3. **Does eviction-induced length change affect other requests in the same engine?**
   - *Established.* Nothing direct. SkipKV says eviction methods fail in multi-batch settings. Zipage notes preemption and throughput fluctuation. Makespan TPS folds these effects together and hides them.
   - *Open.* Per-request interference measured with open-loop arrivals.
4. **Do logical savings become physical reclamation and capacity?**
   - *Established (non-reasoning, vLLM).* vToken: no, not without reclamation. Waste is 40% to 60% for token-level policies. Reclamation recovers it. KV-Compress shows block-wise eviction makes savings physical. Zipage and GrowPage use a block budget of 256-token blocks for reasoning.
   - *Open.* Reasoning traces with variable and eviction-dependent length, termination as an outcome, block size sweep, interaction with preemption.
5. **Do offline-batch conclusions generalize to open-loop workloads?**
   - *Established.* Every eviction paper I read uses a closed or offline batch. Only 2510.18672 uses an open-loop (bursty) generator, without eviction. TPS defined by makespan includes the tail of the slowest requests.
   - *Open.* Whether published speedups (2.1x, 1.6x) survive open-loop arrivals with a correctness-aware metric.
6. **Do interactions produce systematic ranking reversals?**
   - *Established.* Nothing. Random Attention shows one throughput-ratio crossing from 0.52x to 2.7x as generation length grows, which is a hint at an interaction.
   - *Open.* Whether reversals are systematic or only occasional.

## Corrections to earlier files
- `FOCUSED_LITERATURE_2026-12-12.md` said EpiKV "does not give a serving cost for the looping requests." It does give wall-clock cost for loops (its Table 21 is cited in text) and a serving-throughput curve, but with fixed 4,096-token decode per request. Treat the row as partly answered.
- The same file said I had not checked vToken's workload. Now checked: non-reasoning, closed loop, latency-only SLA.
- Zipage and GrowPage were missing from the earlier matrix. They are the closest reasoning-serving papers and both use a small engine (nano-vLLM).
