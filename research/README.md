# Research preparation

This directory holds research preparation on inference efficiency. It is separate from the engine in `mini_vllm/`.

## Status in one table

| Item | Status | Used Mini-vLLM? |
|---|---|---|
| G0 (R1 gate): rankings from released R-KV records | Done, exploratory. Offline proxies only. | No |
| G1: retention traces of existing policies | **Done 2026-12-13** on the Nirma server (25 prompts, 3 h 13 min). Result: retire the R1/R2 pair as a paper topic. See `experiments/g1_trace_collection/G1_REPORT.md`. | Replay of measured traces through the real `BlockManager` (after the run) |
| R2 gate: allocator replay | Done, exploratory. CPU simulation. | **Yes**: real `BlockManager` and scheduler rules |
| E2: KV-cache eviction x cache budget x generation cap | Designed. Not launched. Needs GPU access. | No |
| Q2: why eviction makes generations stop terminating (mechanism) | Designed. A local pilot was started and stopped. No eviction run was made. | No |
| Q3: joint reasoning and serving (sample allocation, stopping, scheduling) | Exploratory simulations only. Assumed engine parameters. | No |

No experiment on a model used Mini-vLLM. Only the R2 allocator replay used its block manager (simulation, no model). The Q2 design argues against using it for Q2 (see `experiments/e2_kv_eviction/Q2_KV_LOOP_DESIGN.md`, section Resources). The pilot used Hugging Face `transformers` with an attention mask on an Apple M5 (MPS). The Q3 simulations use assumed engine timings.

## Engineering instrument and scientific contribution

| | Mini-vLLM (this repo, `mini_vllm/`) | The proposed research (this directory) |
|---|---|---|
| What it is | An inference engine written from scratch. A systems engineering project. | A set of empirical questions about KV eviction, inference budgets and generation caps. |
| What it claims | Correctness against Hugging Face on CPU. See `docs/VERIFICATION.md`. | Nothing yet. All items are proposals or exploratory. |
| Contribution | None to science. | Would come from the experiments, not from the engine. |
| Link | The engine could supply measured decode-latency curves for Q3. That has not been done. The engine was not changed for this research. | |

## Not approved

These directions are proposals by the repository owner. No research group has approved them. They were prepared for a possible discussion with the CMU ML Research group around 2026-12-21. That group has not chosen or approved any question.

## Topic selection (2026-12-12)

The owner chose C1 as a **provisional working direction** on 2026-12-12. The final contribution is not frozen. [`topic_selection/RECOMMENDATION.md`](topic_selection/RECOMMENDATION.md) recommends C1 (KV compression x generation budget x serving load, measured as correct-answer throughput), with the cap study as its first stage. See also `topic_selection/CANDIDATES.md`, `topic_selection/LITERATURE_FINDINGS.md`, `topic_selection/FOCUSED_LITERATURE_2026-12-12.md` `topic_selection/FULLTEXT_REVIEW_2026-12-12.md`, `topic_selection/RANKED_QUESTIONS_2026-12-12.md` `topic_selection/R1_R2_FEASIBILITY_DECISION_2026-12-12.md` (gates G0 and R2 replay: `experiments/g0_ranking_feasibility/`, `experiments/r2_allocator_gate/`) and [`METRICS.md`](METRICS.md) (CAT definition, logical versus physical memory, evidence labels M/S/A/R).

## Contents

| Path | Content |
|---|---|
| [`RECORD_E2_kv_eviction.md`](RECORD_E2_kv_eviction.md) | Structured research record for E2 and Q2 |
| [`RECORD_Q3_joint_scheduling.md`](RECORD_Q3_joint_scheduling.md) | Structured research record for Q3 |
| [`PAPER_PLAN.md`](PAPER_PLAN.md) | What is needed to turn E2/Q2 and Q3 into papers |
| `experiments/e2_kv_eviction/` | E2 GPU specification, Q2 design, Q2 pilot report, pilot code, raw pilot runs, diagnostics |
| `experiments/q3_joint_scheduling/` | Q3 note and the simulation scripts with their outputs |
| `literature/inference_efficiency_notes.md` | Literature notes with reading levels |
| `provenance/` | Decision-log excerpt and the SHA-256 manifest of every copied file |

## Provenance and path notes

The files were copied byte for byte from a private preparation workspace. `provenance/MANIFEST.sha256` lists the hash of each file (paths relative to the repository root). The documents and scripts keep their original text. This has three effects:

- Documents refer to old paths such as `prep/kv_pilot/`. That folder is now `experiments/e2_kv_eviction/pilot/`. Q3 scripts are now in `experiments/q3_joint_scheduling/sims/`.
- Several scripts read data from an absolute path in a sibling private repository: `scaffold-equivalence-audit/data/widened_audit/cell_B/` (500 MATH-500 questions with 24 Qwen2.5-7B-Instruct answers each). This repository does not contain those inputs. The scripts will not run here without them.
- The model weights (about 3.3 GB, `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, snapshot `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`) were not copied. Download them from Hugging Face. `experiments/e2_kv_eviction/pilot/env/` has the pip freeze (Python 3.12.15).
- `literature/inference_efficiency_notes.md` is an extract of line ranges from a longer notes file. It is not in the manifest as a byte copy. `RECORD_*.md`, `PAPER_PLAN.md` and this file were written on 2026-12-12 for the consolidation.
- Some raw run files are read-only by design. They were frozen before analysis.
