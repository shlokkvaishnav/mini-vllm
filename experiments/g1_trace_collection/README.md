# G1: retention traces of existing eviction policies (prepared, queued, not run)

Question: what do real eviction policies keep on a reasoning model, and how does that interact with the physical block allocator, block size, reclamation and the generation cap?

Status: see `QUEUE.md`. The design is in `PROTOCOL.md` (frozen). Nothing here has run on a GPU. R1 and R2 are not frozen as the paper direction.

| File | Content |
|---|---|
| `PROTOCOL.md` | Matrix, records, tests, pre-declared criteria for the six final questions, GPU budget, limits |
| `QUEUE.md` | Queue status, launch checklist, what is and is not checked |
| `rkv_trace.patch` | One read-only line in R-KV's `r1_kv.py` (applied to the pinned commit at setup) |
| `setup_env.sh`, `run_all.sh`, `run_g1.py` | Setup and the GPU runbook. They stop at the hard cap. |
| `trace_recorder.py` | Records kept positions per layer, KV head and compaction event |
| `verify_noninterference.py` | Compares original and instrumented runs (greedy) and checks traces |
| `replay_traces.py` | Block demand from a trace under several allocation assumptions; request class for the real `BlockManager` replay |
| `analyze_g1.py`, `grader.py` | CPU analysis; the frozen G0 grader |
| `test_recorder.py`, `test_demand.py`, `make_synthetic_traces.py` | CPU tests and a synthetic pipeline test |

CPU tests (need numpy, torch; the first test needs the patched R-KV sources from `setup_env.sh` or a copy):
`python -I test_recorder.py PATCHED_ROOT`, `python -I make_synthetic_traces.py PATCHED_ROOT OUT`, `python -I test_demand.py OUT`, `python -I analyze_g1.py OUT RESULTS --pools 1500,3000`.

Corrections to earlier work found during this preparation are recorded in `../g0_ranking_feasibility/PROVENANCE.md` (the G0 records came from the FlashInfer engine, not the HuggingFace harness) and in `PROTOCOL.md` section 2 (the pinned H2O baseline does not run in decode).
