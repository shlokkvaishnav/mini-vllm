# mini-vLLM

A from-scratch LLM inference engine. It has continuous batching, a paged KV cache, a Triton paged-attention kernel, weight-only quantization and an OpenAI-compatible API. It is a systems engineering project. It is not a research claim.

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

## Overview

mini-vLLM re-implements the two ideas behind [vLLM](https://github.com/vllm-project/vllm):
1. **Continuous batching.** The scheduler runs one decode step per tick. New requests join the batch and finished requests leave it. No request waits for the slowest request in a batch.
2. **Paged KV cache.** The KV cache is one pool of fixed-size blocks. Each sequence has a block table that maps its logical positions to physical blocks. Sequences of different lengths share the pool with no external fragmentation.

The engine decodes Llama-family models with a custom Triton kernel on CUDA. It decodes any other Hugging Face causal LM with a dense PyTorch runner. The scheduler, the block manager, the sampler and the API do not depend on the runner.

The code is about 2,300 lines in `mini_vllm/`. It uses Hugging Face `transformers` for weights, the tokenizer and the prefill pass. It does not wrap vLLM or any other inference library.

## What is implemented

| Feature | Status | Evidence |
|---|---|---|
| FCFS continuous batching scheduler | Implemented | `engine/scheduler.py`; `tests/test_scheduler.py`, `tests/test_correctness.py` (CPU, pass) |
| Memory-pressure preemption (LIFO victim, recompute on resume) | Implemented | `tests/test_engine_robustness.py` (CPU, pass): a preempted run matches an unconstrained run |
| Block manager (alloc, free, append slot, capacity checks) | Implemented | `kv_cache/block_manager.py`; `tests/test_block_manager.py` (CPU, pass) |
| Paged attention, PyTorch reference (grouped-query heads) | Implemented | `tests/test_paged_attention.py` (CPU, pass) |
| Paged attention, Triton kernel | Implemented. Not run on this machine | 10 tests skip without CUDA. Results from a Kaggle T4 are in the git history only (see Results) |
| `PagedLlamaRunner` (paged decode for Llama on CUDA) | Implemented. Not run on this machine | The real-model test needs CUDA and a download. It skips here |
| Dense runner (any HF causal LM, any device) | Implemented | `tests/test_correctness.py` matches `model.generate()` token for token |
| INT8 and INT4 weight-only quantization | Implemented. Memory only, no speed gain | `tests/test_quantization.py` (pass). It dequantizes before each matmul |
| OpenAI-style `/v1/completions` with SSE, stop strings, validation, back-pressure | Implemented | `tests/test_api_server.py`, `tests/test_cors.py` (pass) |
| Browser scheduler lab (TypeScript port of the scheduler) | Implemented | `web/`; `npm test` checks the port against traces of the Python engine (5 tests, pass) |
| Prefix caching | **Planned.** `ref_count` is reserved in `PhysicalBlock` and unused | none |
| Fused low-precision GEMM | **Planned** | none |
| Paged prefill kernel | **Planned.** Prefill runs as one dense Hugging Face forward pass | none |
| Chat endpoint, auth, rate limits, multi-process serving | **Not planned** | none |

## Architecture

```
 POST /v1/completions (FastAPI, SSE)
            |
 AsyncLLMEngine   one background task steps the engine, fans tokens out per request
            |
 LLMEngine        loop: scheduler.step() -> prefill new -> decode running -> free finished
      |                          |
 Scheduler  <---------->  BlockManager
 admit / preempt          pool of blocks + per-sequence block tables
      |
 Runner   ModelRunner       dense KV cache, any model, any device
          PagedLlamaRunner  paged KV cache + Triton kernel (Llama, CUDA)
```

### Design decisions

- **Admission never preempts.** The scheduler preempts only when a running sequence cannot get a block for its next token. Admission never evicts a running sequence to make room. Without this rule, admitting B by evicting A and then re-admitting A by evicting B can loop forever.
- **Preempt by recompute.** A preempted sequence loses its blocks. It goes to the front of the waiting queue. It re-prefills from its prompt plus the tokens it already made. This is the recompute policy of vLLM. It avoids a CPU swap space.
- **Head-of-line blocking.** If the head of the waiting queue does not fit, later requests wait too. This keeps the policy simple and fair. It can waste capacity when a short request could fit.
- **Decode-only paged kernel.** The Triton kernel handles one query token per sequence. It uses online softmax over the block table, so it never builds a contiguous K or V tensor. One program runs per (sequence, head). Query head `h` reads KV head `h // group`, so the pool is never expanded to the query-head count.
- **Bounded recompiles.** The compile-time block count rounds up to a power of two. A growing context reuses a small set of compiled kernels.
- **A reference kernel is the oracle.** `paged_attention_reference` is pure PyTorch and simple enough to read. The Triton kernel is tested against it.
- **Verify against Hugging Face.** Every decode path is tested token for token against `model.generate()`. Quantization is tested against a calibrated error bound.

## Results

### Measured on this machine (Apple M5 CPU, 2026-12-11, restoration run)

**Tests.** `pytest tests/` gives 48 passed and 11 skipped (restoration run: 150 s; re-run 2026-12-12: 58.8 s, Python 3.15.2, torch 2.15.0, transformers 5.27.1). The full record is in [`docs/VERIFICATION.md`](docs/VERIFICATION.md). The 11 skips need CUDA: 10 Triton kernel tests and 1 real-model paged run with a TinyLlama download. `cd web && npm test` gives 5 passed.

**KV memory utilization** (`benchmarks/kv_memory_utilization.py`). This drives the real `BlockManager` with a seeded lognormal length workload (256 sequences, median 200 tokens, sigma 0.8, mean 272). It counts token slots. It does not measure speed or GPU memory. The length distribution is an assumption of the script.

| Block size | Paged utilization | Contiguous (reserve 2048 slots per sequence) | Contiguous slots / paged slots |
|---|---|---|---|
| 8 | 0.987 | 0.133 | 7.4 |
| 16 | 0.973 | 0.133 | 7.3 |
| 32 | 0.947 | 0.133 | 7.1 |

**CPU throughput smoke test** ([`benchmarks/results/baseline_hf_cpu_gpt2_2026-12-11.md`](benchmarks/results/baseline_hf_cpu_gpt2_2026-12-11.md)). GPT-2, 8 prompts, 32 output tokens, one run, no repeats. mini-vLLM (dense runner) gets 116.8 tok/s. Naive Hugging Face `generate()` gets 115.0 tok/s. Statically batched `generate()` gets 523.8 tok/s. On CPU the dense runner makes one forward pass per sequence per step, so it equals the naive baseline and loses to batched `generate()`. The paged runner removes this cost, but only on CUDA. This run shows the CPU path is correct. It does not show good performance.

### Recorded in git history, not re-run here

The 2026-10-08 README recorded GPU results from a Kaggle T4 with TinyLlama-1.1B in fp16: 50 of 50 tests pass with none skipped, and the tables below. The Kaggle notebook is `notebooks/kaggle_gpu_benchmarks.ipynb`. No GPU was available for the restoration, so **these numbers are not re-verified**. Run-to-run variation on that machine was about 10%.

| System (8 prompts, 32 output tokens) | tok/s |
|---|---|
| HF `generate()`, sequential | 42.1 |
| HF `generate()`, batched | 305.7 |
| mini-vLLM, `max_batch_size=4` | 157.0 |
| mini-vLLM, `max_batch_size=8` | 325.3 |

| Concurrency | P50 TTFT (ms) | Throughput (tok/s) |
|---|---|---|
| 1 | 32 | 39.2 |
| 4 | 142 | 133.4 |
| 8 | 130 | 260.9 |
| 16 | 658 | 242.5 |

| Quantization | Size | Cosine similarity vs fp16 | Speed |
|---|---|---|---|
| fp16 | 1938 MB | 1.0 | 149.7 tok/s |
| INT8 | 971 MB | 1.0000 | 41.9 tok/s |
| INT4 | 486 MB | 0.9785 | 22.2 tok/s |

How to read these tables: mini-vLLM at batch 8 (325.3 tok/s) is 6% above statically batched Hugging Face `generate()` (305.7 tok/s). That gap is smaller than the 10% run-to-run variation, so the data do not show that mini-vLLM is faster. They show that it is in the same range. Quantization lowered speed in every row. The 2026-10-08 GQA optimization raised mini-vLLM at batch 8 from 209.8 to 325.3 tok/s. The commit changed four things at once, so no single change has a measured share. No comparison with real vLLM was ever run.

## Run it locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # CPU. Add ".[gpu]" for Triton, ".[bench]" for the load-test chart
pytest tests/ -v                   # CPU subset; CUDA tests skip

MINI_VLLM_MODEL=gpt2 MINI_VLLM_DEVICE=cpu uvicorn mini_vllm.api.server:app

curl http://localhost:8000/v1/completions -H "Content-Type: application/json" \
  -d '{"model": "gpt2", "prompt": "The capital of France is", "max_tokens": 16, "temperature": 0}'
```

Set `"stream": true` for server-sent events. Fields: `max_tokens`, `temperature`, `top_p`, `top_k`, `stop`, `stream`. `prompt` can be a string or a list. Errors: `400` for an empty or oversized prompt, `422` for bad parameters, `503` when the waiting queue is full. `GET /v1/models` and `GET /health` also work.

| Variable | Default | Meaning |
|---|---|---|
| `MINI_VLLM_MODEL` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | Hugging Face model or local path |
| `MINI_VLLM_DEVICE` | `cuda` if available, else `cpu` | Device |
| `MINI_VLLM_MAX_BATCH_SIZE` | `8` | Sequences decoded together |
| `MINI_VLLM_NUM_BLOCKS` | `512` | Blocks in the KV pool (paged runner) |
| `MINI_VLLM_BLOCK_SIZE` | `16` | Token slots per block (paged runner) |
| `MINI_VLLM_CORS_ORIGINS` | none | Allowed browser origins |

Benchmarks: `benchmarks/baseline_hf.py`, `benchmarks/load_test.py`, `benchmarks/quantization_report.py`, `benchmarks/kv_memory_utilization.py`. Use a CUDA machine for the first three to get meaningful numbers. Docker files for GPU and CPU are in the repo.

## Tests

```bash
pytest tests/ -v      # 59 tests; 48 pass and 11 skip on CPU
cd web && npm ci && npm test
```

GPU-only tests skip when CUDA is missing. They need a GPU run before any claim about the Triton path. `MINI_VLLM_TEST_MODEL` and `MINI_VLLM_TEST_DEVICE` select the model and device. A passing test suite shows correctness against Hugging Face. It does not show performance.

## Limitations

- The Triton kernel and the paged runner have no result from this restoration. Their GPU evidence is a README from 2026-10-08.
- No prefix caching. No fused quantized GEMM. Quantization saves memory and slows decode.
- Prefill is one dense Hugging Face forward pass. The decode loop still runs a Python loop over layers.
- The paged runner supports Llama-family models on CUDA only.
- One process holds one model. There is no chat endpoint, auth or rate limit.
- No head-to-head result against vLLM exists.
- The `web/` site has an old `basePath` (`/llm-inference-engine`). Set `NEXT_BASE_PATH` when you deploy it.

## Reproducibility

- **CPU results** (tests, KV memory utilization): run the commands in [`docs/VERIFICATION.md`](docs/VERIFICATION.md). The KV benchmark uses a fixed seed and gives the same table on every run.
- **GPU results**: not reproduced in this repository state. To reproduce them, use a CUDA machine, install `.[gpu]` and run `notebooks/kaggle_gpu_benchmarks.ipynb` or the three GPU benchmark scripts. Record the GPU, driver, torch, triton and transformers versions with the numbers. Repeat each run at least 3 times and report the spread.
- **Versions**: `pyproject.toml` sets lower bounds only. There is no lock file. Pin versions before you compare numbers across machines.
- **History**: the commit history is the original history of the code. See [`RESTORATION.md`](RESTORATION.md).

## Repo layout

```
mini_vllm/
  engine/        scheduler, sequence state, LLMEngine, AsyncLLMEngine
  kv_cache/      block manager, paged attention (reference and Triton)
  model/         loader, dense ModelRunner, PagedLlamaRunner
  quantization/  INT8/INT4 primitives, QuantizedLinear
  api/           FastAPI server and protocol types
  sampling/      greedy, top-k, top-p
benchmarks/      baseline comparison, load test, quantization report, KV memory
tests/           correctness and unit tests
notebooks/       Kaggle GPU notebook
web/             Next.js scheduler lab (TypeScript port of the scheduler)
docs/            verification record
research/        research preparation, separate from the engine (proposals, not results; see research/README.md)
RESTORATION.md   where this code came from and why it left
```

## Research component

The engine is a standalone engineering project. A separate empirical research component studies interactions between KV-cache compression, generation budgets and serving load for reasoning models. It uses external engines and libraries, not this engine. It is proposed, not run. See [`research/README.md`](research/README.md) and [`research/topic_selection/RECOMMENDATION.md`](research/topic_selection/RECOMMENDATION.md). The topic is not yet selected.

## History

The history is the original history. The first commit is 2026-06-22. The code lived in `llm-inference-engine`, then `layer-skip-refusal`, then `pruning-refusal-tradeoff`. See [`RESTORATION.md`](RESTORATION.md).

## License

MIT. Versions before 2026-11-01 of the original repository were MIT. This restoration keeps that license.
