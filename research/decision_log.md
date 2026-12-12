# Decision log

| Date | Decision | Reason |
|---|---|---|
| 2026-12-11 | Restore Mini-vLLM as a standalone repository. | Owner request. See `RESTORATION.md`. |
| 2026-12-12 | Publish privately as `shlokkvaishnav/mini-vllm`. Keep history. | Owner request. |
| 2026-12-12 | Add research preparation under `research/` and `experiments/`. Keep it separate from the engine. | Owner request. |
| 2026-12-12 | Run a literature-driven topic selection. Recommend C1 with C2 as Stage A. Do not select it. | Owner request. Selection is the owner's. |
| 2026-12-12 | Do not use Mini-vLLM for the headline experiments. | Q2 design and the literature: external engines give library-grade policies and comparable numbers. |
| 2026-12-12 | Owner provisionally selects C1 as the working direction. The final contribution stays open. Working title: *Beyond Memory Savings: Interactions Between KV-Cache Eviction, Generation Budgets, and Reasoning Goodput.* | Owner decision. Stages may end in separate papers. |
| 2026-12-12 | Study existing eviction policies. Do not design a new one. | Owner decision. |
| 2026-12-12 | Define CAT precisely and label evidence M, S, A or R. See `METRICS.md`. | Owner request. Separates logical from physical savings and real from simulated results. |
| 2026-12-12 | Focused literature check: block-granular reclamation is partly covered (vToken, PagedEviction, KV-Compress, abstract level). Q-block becomes conditional. | `topic_selection/FOCUSED_LITERATURE_2026-12-12.md` |
| 2026-12-12 | Add a legacy-replica archive step outside this repository. No effect on Mini-vLLM. | Owner request. Archive kept in a local folder, not on GitHub. |
| 2026-12-12 | Full-text review of vToken, EpiKV, PagedEviction, KV-Compress, SABlock, Zipage, GrowPage. Narrow C1 to R1. Keep R2 (Mini-vLLM) conditional and R3 as companion. Do not freeze. | `topic_selection/FULLTEXT_REVIEW_2026-12-12.md`, `RANKED_QUESTIONS_2026-12-12.md` |
| 2026-12-12 | Owner approves G0 (exploratory, R1 not frozen) and an R2 CPU gate. Both run on one niced core. Data: public R-KV validation records (Apache-2.0). | `experiments/g0_ranking_feasibility/`, `experiments/r2_allocator_gate/` |
| 2026-12-12 | Owner approves G1 as a bounded exploratory trace-collection run (1 model, about 100 MATH prompts, full cache, R-KV, StreamingLLM; 3 h target, 4 h hard cap; no new algorithm; no engine change). Queued until an authorized GPU exists. H2O is not used: the pinned baseline does not run in decode. | `experiments/g1_trace_collection/PROTOCOL.md`, `QUEUE.md` |
| 2026-12-12 | Correction: the G0 records came from the FlashInfer paged engine of the R-KV repository, not from a HuggingFace harness. G0 numbers are unchanged. | `experiments/g0_ranking_feasibility/PROVENANCE.md` |
| 2026-12-12 | After the gates: no topic frozen. Provisional lead R2 with R1's weak form as a second half. Next: G1 trace collection when a GPU exists. | `topic_selection/R1_R2_FEASIBILITY_DECISION_2026-12-12.md` |
| 2026-12-13 | G1 done (25 prompts after the size rule; no extra seeds). Pre-declared criteria: Q1 fails (R2 numbers retired), Q2 yes but simulated and mostly published, Q5 fails. Recommendation: retire the R1/R2 pair as a full empirical paper. No further feasibility study. Owner decides next step. | `experiments/g1_trace_collection/G1_REPORT.md` |

Earlier decisions are in `provenance/DECISIONS_EXCERPT.md`.
