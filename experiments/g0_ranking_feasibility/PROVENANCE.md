# Provenance of the G0 input data

## Source
- Repository: https://github.com/zefan-cai/R-KV (the R-KV code release; its description says "NeurIPS 2025"). Owner and committer of the result files: "Zefan Cai" (GitHub account `zefan-cai`). I did not verify the identity of the account beyond the repository metadata.
- Path: `results/validation-2026-07-08-h100/flashinfer_sweep/records/` and `harvest.json`.
- Commit that added them: `8e1c06cdfaaf572de390d1ce4308c9d05880936f` (2026-07-09, message "FlashInfer backend: H100 validation results (62-run sweep + opt A/B)"). Repository head when I downloaded: `bdf3e06a45ae40473119d9f2aba2a326728daf63` (the fetch script pins this commit).
- Licence: Apache-2.0 (repository `LICENSE`). The records contain model outputs and benchmark problems (GSM8K, MATH, AIME 2024). This repository does **not** copy the raw files. It stores only a derived table with numbers (`results/per_request.csv`: no problem text, no model output) and SHA-256 hashes of the raw files (`RAW_MANIFEST.sha256`).
- Size: 27 record files (27 MB), `harvest.json` (51 KB). Downloaded on 2026-12-12 with the GitHub API. Nothing else was downloaded.

## What the data is
These are the repository owner's own validation artifacts for a FlashInfer attention backend, not the main results of the R-KV paper, and not an independent replication. They were produced on one NVIDIA H100 with the repository's FlashInfer backend (`FlashInfer/benchmark/eval_math.py`; a paged-KV engine with page size 1, so one slot equals one token; the script default batch size is 8 and `harvest.json` does not record the batch actually used), `temperature 0.6`, `top_p 0.95`, `seed 42`, **one sample per prompt**, R-KV buffer 128.

| Item | Values |
|---|---|
| Models | DeepSeek-R1-Distill-Qwen-1.5B and DeepSeek-R1-Distill-Qwen-7B |
| Datasets | GSM8K (first 100, cap 8,192), MATH (first 100, cap 16,384), AIME 2024 (30, cap 32,768; the 7B model has no importance-only run) |
| Configs | full cache; R-KV with budget 512, 1024, 2048 (`mix_lambda` 0.1); a run named `snapkv1024` |
| Fields per request | `idx`, `answer`, `output`, `output_tokens`, `prefill_tokens`, `num_compactions`, `finish_reason` (`stop` or `length`), plus dataset fields |
| Fields in `harvest.json` | per run: accuracy (their evaluator), `gen_wall_s`, `output_tok_s`, `max_new_tokens`, sampling settings |

Four facts that limit use:
1. **`snapkv1024` is not an independent SnapKV.** The run list shows it is the R-KV code with `--mix-lambda 1.0`, an importance-only score. I call it "importance-only". Comparing it with R-KV at the same budget (1.5B only) is the only same-budget policy comparison in the data.
2. **One sample, one seed, 30 or 100 prompts per cell.** Outputs of a policy and the full cache are token-identical until the first compaction, then they diverge. A change after divergence mixes the policy effect with ordinary sampling variation. The data cannot separate the two.
3. **`gen_wall_s` comes from that FlashInfer benchmark engine** (about 29 minutes for 100 MATH prompts on the 1.5B model, 179 output tokens per second). It is a measured generation time of a closed batch run. It is not a serving throughput.
4. **The engine is not the Hugging Face reference code.** Its R-KV port was checked against the reference by the authors (`FlashInfer/tests/test_cross_repo_parity.py`); I did not run that check. Page size 1 means this engine cannot show any allocator fragmentation effect by construction.

## Verification
- `RAW_MANIFEST.sha256` lists the hashes of the 27 record files and `harvest.json` as downloaded.
- My grader reproduces the reported accuracy exactly on GSM8K and AIME. On MATH it is 2 to 3 points lower in all 10 configs. The cause is probably answer normalisation (the repository uses a richer LaTeX-aware evaluator). The ordering of configs by accuracy is the same as the reported ordering in every MATH cell. I did not tune the grader after seeing rankings.

## Correction (2026-12-12, during G1 preparation)
The first version of this file said the records came from a Hugging Face harness at batch 16. That was wrong. I read the source of the generating script (`FlashInfer/benchmark/eval_math.py`) while preparing G1 and corrected the text above. The G0 numbers do not change. The statement about the nature of `gen_wall_s` changes.
