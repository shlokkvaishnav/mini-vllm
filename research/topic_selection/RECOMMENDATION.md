# Ranking and recommendation

Status: recommendation. The owner provisionally selected C1 on 2026-12-12 and has not frozen the contribution. A focused check and a full-text review followed: see `FULLTEXT_REVIEW_2026-12-12.md` and `RANKED_QUESTIONS_2026-12-12.md` (they supersede the ranking below for the Mini-vLLM decision). A focused check also ran: see `FOCUSED_LITERATURE_2026-12-12.md`. It lowers the novelty of block-granular reclamation (C5). No experiment was run. No large model was downloaded. Mini-vLLM was not modified.

## Ranking
Scores come from [`CANDIDATES.md`](CANDIDATES.md). Total is the plain sum (max 25). The weights are equal. The ranking is my judgement.

| Rank | Candidate | Novelty | Significance | Feasibility | Publication | Alignment | Total |
|---|---|---|---|---|---|---|---|
| 1 | **C1** Compression x generation budget x load, measured as correct-answer throughput | 3 | 4 | 4 | 4 | 5 | **20** |
| 2 | **C2** Cap x policy ranking, censoring-aware (E2) | 3 | 3 | 4 | 3 | 5 | 18 |
| 3 | **C6** Straggler and tail effects of compression | 3 | 3 | 3 | 2 | 4 | 15 |
| 3 | **C4** KV quantization x eviction x weight quantization | 2 | 3 | 3 | 3 | 4 | 15 |
| 3 | **C5** Block size and block-granular eviction | 3 | 2 | 5 | 2 | 3 | 15 |
| 6 | **C3** Reasoning budget and scheduling under heterogeneity | 2 | 3 | 2 | 2 | 3 | 12 |
| 6 | **C7** Preemption policy with compression | 2 | 2 | 3 | 2 | 3 | 12 |

## Is the proposed candidate novel?
Not fully. The owner's candidate is C1. Three parts are already known: compression can lengthen outputs (Gao et al.; SkipKV), the throughput benefit depends on generation length in a paged engine (Random Attention), and accuracy-aware serving evaluation exists for reasoning models without eviction (2510.18672). What I did not find is the combination: eviction policies on reasoning models, an open-loop arrival process, and a metric that counts only correct completed answers, with the cap treated as a factor. That gap rests on two rounds of search. It can disappear before a paper is ready. C1 is defensible only as an interaction study with a clear test: does the ranking by tokens per second differ from the ranking by CAT? If the answer is no, the result is negative but still informative, and the paper is weaker.

## Recommended primary direction: C1, staged, with C2 as its first stage and C6 as an analysis
**Working title.** Does the throughput gain of KV-cache eviction survive longer generations and cap hits? A controlled study at fixed GPU and load.

Why C1 first:
- It follows the owner's preferred method: interactions between existing techniques, a hidden assumption (that accuracy and tokens per second can be reported apart), and trade-offs between objectives.
- It reuses all CMU preparation. The E2 specification becomes Stage A. The Q2 pilot lessons (seed dependence, censoring, cap hits) justify the design. The Q3 simulator becomes the load model, rebuilt on measured curves.
- It has stop points. Stage A alone is paper C2. If Stage B or C fails, the work still ends in a smaller paper.

**Staged plan** (details in `../roadmap.md`):
1. Gate: reproduce one published eviction result (E2 Stage 0).
2. Stage A (= C2): accuracy, length and termination across policy x budget x cap.
3. Stage B: measure engine cost curves with compression active, in vLLM.
4. Stage C: CAT under offered load, using a calibrated trace-driven simulator, validated against real runs at about 3 load points.
5. Decision: write C1 if the ranking reverses or a crossover exists. Otherwise write C2 and report the negative C1 result.

**Role of Mini-vLLM.** Not needed for the headline experiments. Use external engines. Mini-vLLM stays a standalone engineering project. It can supply instrumented block accounting later, if the owner wants it.

## Alternatives
1. **C2 as a standalone paper.** Lowest cost and lowest risk of being scooped by a load study. Choose it if GPU access is limited to a few tens of hours.
2. **C5 block size and block-granular eviction.** The only candidate where Mini-vLLM has a real advantage (its own block manager). Cheap to start. Novelty is unverified: do a targeted search before choosing it. Likely a smaller systems paper.

C4 is crowded. C3 and C7 add little beyond known scheduling results. C6 is an analysis, not a paper.

## Decisions needed from the owner
- Confirm C1 (with C2 as Stage A) as the primary direction, or choose an alternative.
- Say whether GPU access is available and how many hours.
- Say whether the CMU group should see this before work starts. No group has approved any of it.

## Not done, on purpose
No experiment launched. No model downloaded. No change to `mini_vllm/`. No new repository.
