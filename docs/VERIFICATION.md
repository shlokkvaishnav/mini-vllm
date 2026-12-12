# Verification record

This file separates what was run from what was not run. Each line names a command and its result.

## Run on 2026-12-12 (CPU only, Apple M5, no CUDA)

Environment: Python 3.15.2, torch 2.15.0, transformers 5.27.1. A clean virtual environment was made outside the repo with `pip install -e ".[dev]"`.

| Check | Command | Result |
|---|---|---|
| Python test suite | `pytest tests -q` | 48 passed, 11 skipped, 58.8 s |
| Website scheduler port | `cd web && npm test` | 5 passed (1 file) |
| KV memory utilization | `python benchmarks/kv_memory_utilization.py` | Block size 16: paged 0.973, contiguous 0.133, ratio 7.3. Same as the README table. |

The 11 skipped tests need CUDA:

- 10 tests of the Triton paged-attention kernel (`tests/test_paged_attention.py`).
- 1 real-model paged run with a TinyLlama download (`tests/test_paged_llama_runner.py`).

The KV memory benchmark counts token slots in the real `BlockManager`. It does not measure speed or GPU memory. Its length distribution is an assumption of the script.

## Not run in this consolidation

| Item | Why it is unverified |
|---|---|
| Triton paged-attention kernel | No GPU was used. The tests skip. |
| `PagedLlamaRunner` on a real model | Needs CUDA and a download. |
| GPU benchmark tables in the README | They come from a Kaggle T4 run of 2026-10-08. They are in git history only. |
| CPU throughput benchmark | Not repeated. The only run is `benchmarks/results/baseline_hf_cpu_gpt2_2026-12-11.md` (one run, no repeats). A repeat would compete for CPU with other jobs on this machine. |
| Comparison with vLLM | Never run. |
| CI on GitHub | Not checked. The workflow file exists in `.github/workflows/`. |

No GPU experiment was started for this consolidation.

## What the evidence supports

- The engine matches Hugging Face `generate()` token for token on CPU for the tested cases.
- The scheduler, block manager, preemption and API behave as the tests describe.
- The Triton path is implemented. Its correctness and speed are not re-verified here.
- No result here shows that mini-vLLM is faster than any other engine.
