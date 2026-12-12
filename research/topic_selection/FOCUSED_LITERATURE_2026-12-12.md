# Focused literature check for the C1 working direction (2026-12-12)

Status: provisional. The owner chose C1 as a working direction on 2026-12-12 and did not freeze it. This file tests C1 against seven focus areas. It adds to [`LITERATURE_FINDINGS.md`](LITERATURE_FINDINGS.md). No experiment ran. No model was downloaded.

## Reading levels (stated honestly)
- **Abstract read:** I read the arXiv abstract through the arXiv API. I did not read the paper body. Applies to vToken, PagedEviction, EpiKV, KV-Compress and SABlock in this file.
- **Search summary:** I saw only a web-search summary. Applies to LazyEviction, ThinKV, AbridgeKV, OrbitFlow, LoomKV, EVICPRESS, KVServe and the other titles named below.
- **Body read:** earlier work, listed in `LITERATURE_FINDINGS.md`. Those entries keep their own levels.
- Every claim below that rests on an abstract or a search summary must be checked against the full text before it enters a paper. Venues are unverified. Searching was three more rounds, not a systematic review.

## Findings by focus area

| Focus area | What existing work answers | Source and level | What stays open |
|---|---|---|---|
| Eviction-induced length inflation | Compression can lengthen outputs. Shown for non-reasoning models, and for reasoning models under R-KV and at low budgets. | Gao 2503.24000, SkipKV 2512.07993, Hold Onto That Thought 2512.12008 (body, partly) | Size of the effect for each policy at each cap, with seeds. Most studies use one cap and one seed set. |
| Cap sensitivity | Studies fix one cap (2048 in Hold Onto That Thought). One preprint notes that 32% of one arm's samples hit a 32K cap. Another work caps sparse methods at twice the full-attention length. | Search summaries (AbridgeKV 2610.20641, a sparse-attention work not identified) | Nobody I found varies the cap as a factor and shows whether policy ranking changes. |
| Non-terminating traces | Most accuracy loss under strong eviction comes from generations that loop to the length limit. Keeping more tokens by a fixed score can make this worse. Earlier work saw the same failure. | EpiKV 2606.26472 (abstract) | EpiKV proposes a policy. It does not give a serving cost for the looping requests. The claim covers the strongest attention-based policy only. |
| Open-loop serving workloads | Accuracy-aware serving evaluation with a bursty (Gamma) generator exists for reasoning models, without eviction. Long-tail stragglers and large KV swings were found. | 2510.18672 (body, partly) | No study combines eviction on reasoning models with an open-loop arrival process. This is the weakest-evidence gap, since search cannot prove absence. |
| Correctness-aware throughput, deadline attainment | In serving papers, goodput means requests meeting latency targets (CASCADE, OrbitFlow, LoomKV). vToken reports "SLA-constrained throughput" under compression. Gao et al. count negative samples, not throughput. | Search summaries and vToken abstract | I found no metric that counts only correct, in-time, completed answers under eviction. Check how vToken defines its SLA and workload. |
| Block-granular eviction, physical reclamation | Token-level eviction leaves partly live blocks that PagedAttention cannot reclaim (vToken). vToken repacks tokens and reports 27.2% to 72.3% fewer retained blocks per request, up to 1.37x SLA-constrained throughput, and up to 2x feasible concurrency. PagedEviction evicts whole blocks and reports results on LongBench. KV-Compress evicts contiguous blocks per head, reports up to 5.18x throughput with vLLM, and also uses LongBench. SABlock adapts block size for long-context retrieval. | vToken, PagedEviction, KV-Compress, SABlock (abstracts) | Evidence is on long-input tasks. I found no study of block size or block-granular eviction on long reasoning traces, with termination as an outcome. vToken's workload and arrival process are not yet checked. |
| Ranking changes across budgets and loads | Rankings across budgets exist: H2O and SnapKV-D lead in one study. R-KV claims parity at 10% to 34% of the cache, by its authors. The ranking at different caps is unknown. Under multi-request batching R-KV loses accuracy (SkipKV). | Hold Onto That Thought (body, partly), R-KV 2505.24133 (search summary) | Rank stability across cap and load. This is the core of C1. |

## What changed in the picture
1. **Block granularity is less open than I assumed.** vToken (physical reclamation), PagedEviction and KV-Compress (block eviction) already address the memory side inside vLLM. A Mini-vLLM block-size study cannot claim novelty for reclamation. A narrower question remains (see below).
2. **The looping failure is already named.** EpiKV frames non-termination as the main loss. C1 must not present it as a discovery. C1 adds the serving cost and the cap as a factor.
3. **"Goodput" is overloaded.** Define correct-answer throughput (CAT) in this repository and never use "goodput" alone. See [`../METRICS.md`](../METRICS.md).
4. **Single-cap, single-request, closed-batch designs dominate.** This is the clearest methodological gap.

## Narrowest scientifically meaningful unresolved question
**Q-core.** For existing eviction policies applied to a reasoning model, at fixed GPU and memory, does the ranking of policies change when the generation cap changes, and does the ranking by accuracy differ from the ranking by correct-answer throughput under an open-loop arrival process?

This question is narrow, testable, and negative-result friendly. Stage A answers its first half without any serving system. Stage C answers the second half.

**Q-block (secondary, conditional).** On long reasoning traces, at equal logical budget and with physical reclamation, does the eviction granularity (token, block) change termination rate and CAT? Ask this only after Stage A shows policy effects, and only after a check of the full text of vToken, PagedEviction and KV-Compress.

## Role of Mini-vLLM, assessed again
- **Where it could add something:** its block manager is small and readable. It could host a controlled block-size and eviction-granularity ablation with exact block accounting. This is the only direct scientific role.
- **Limits:** the engine has no eviction. Its Triton kernel and real-model paged runner are untested on a GPU (see `docs/VERIFICATION.md`). It is not tuned for throughput and showed no advantage over batched Hugging Face. Any Mini-vLLM result needs cross-engine validation in vLLM before it supports a claim.
- **Decision rule:** do not change the engine until Stage A shows an effect and the full-text check of the block papers leaves Q-block open. Until then Mini-vLLM stays an engineering project.

## Papers still to read in full before any novelty claim
vToken 2608.13263 (workload, SLA definition, reasoning models?), EpiKV 2606.26472 (cap used, serving cost), PagedEviction 2509.04377, KV-Compress 2410.00161, SABlock 2510.22556, R-KV 2505.24133 (cap and batching results), LazyEviction 2506.15969, ThinKV 2510.01290, AbridgeKV 2610.20641, TaSQ 2610.03027, SAW-INT4 2604.19157, and a repeat search for "open-loop" and "correct-answer throughput" with eviction.
