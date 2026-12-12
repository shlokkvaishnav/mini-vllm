# E2 GPU experiment specification (not launched; waiting for GPU access and your go-ahead). Draft 2026-12-11.

**Study.** Established KV-eviction implementations compared on reasoning models across policy x cache budget x generation cap, with termination treated as a right-censored outcome. A cap hit is "censored (unfinished at cap)", never "loop"; repetition is measured separately.
Everything about implementations below comes from the READMEs read this session through a fetch agent (**[reported, not run by me]**); versions and flags must be checked on the GPU machine.

## 1. Implementations (do not use our custom loop)
| Option | Policies | Decoding-time? | Pins | Notes |
|---|---|---|---|---|
| `Zefan-Cai/R-KV` HF path (Apache-2.0) | R-KV; SnapKV adapted to decoding (the README's baseline) | yes, buffer 128, window 8, lambda 0.1 | `transformers>=4.48.1,<4.56` (>=4.56 reported to give garbled output); flash-attn default | `run_math.py` for MATH/AIME; sampling flags T 0.6, top-p 0.95; paper uses 16,384 (MATH-500) and 32,768 (AIME) caps, 64 samples |
| `minghui-liu/kvpress` fork (Apache-2.0), `reason/evaluate.py` | H2O, SnapKV-D (listed in README; not in the CLI press list I saw), StreamingLLM, KNorm, R-KV, random | yes (`compress_decoding`) | install from source; versions not stated | MATH-500 supported; README gives no temperature/top-p/seed, and its paper used greedy with a 2048 cap |
| `NVIDIA/kvpress` | StreamingLLM, KNorm, SnapKV etc. via `DecodingPress` (experimental) | yes (experimental) | `transformers>=4.56,<5.3` | no H2O, no R-KV, no reasoning evaluation script |
Choice: use the R-KV repo (R-KV + SnapKV-D, the paper's own pipeline) and the minghui fork (H2O, StreamingLLM, plus a second R-KV implementation as a cross-check) in **two separate environments** because their transformers pins conflict.

## 2. Stage 0: setup validation (about 2 to 3 GPU hours, 1 x A100-class or A6000 48 GB)
1. Reproduce one published row: R-KV, R1-Distill-Llama-8B, MATH-500, budget 1024, T 0.6, top-p 0.95, cap 16,384, **8 samples per question** (not 64) and a full-cache run with the same settings. Check pass@1 against the paper's reported values; the numbers I have (full about 82.4, R-KV at 1024 about 81.3) came from an extraction summary and are **unverified**. Stop if the gap exceeds the sampling error of 8 samples.
2. Same prompt set on `DeepSeek-R1-Distill-Qwen-1.5B` (our local model) to confirm termination behaviour under the real implementation.
3. All-visible control: the implementation with a budget above the longest sequence must equal the full-cache run in distribution (compare termination and length distributions).

## 3. Stage 1: the comparison (needs your approval before launch)
- **Models.** R1-Distill-Qwen-1.5B and R1-Distill-Llama-8B (published configuration); optional: R1-Distill-Qwen-7B.
- **Data.** MATH-500, all 500 (levels as strata); optional AIME-2024 (30) if the cap and compute allow.
- **Factors.** policy {full, H2O, SnapKV-D, R-KV} x budget {256, 512, 1024, 2048} x generation: one run at a long cap (16,384); shorter caps (2k, 4k, 8k) are obtained by censoring the same trajectories, which is legitimate because decoding is causal and the cap only truncates. Full-cache: 3 seeds.
- **Seeds.** 3 per cell for the compressed arms (sampling T 0.6, top-p 0.95), seeds fixed in advance.
- **Records per generation.** token ids, finish reason, per-step EOS probability (log it unrounded), evicted-count schedule, wall time, peak memory, answer after `</think>`.
- **Outcomes.** accuracy at each cap; terminated-by-cap fractions (survival curves, censored at the cap); tokens to first boxed answer; periodic-suffix repetition (period <= 512, length >= max(48, 3 x period)); n-gram repetition; tokens per correct answer; throughput.
- **Analysis.** question-clustered bootstrap; mixed-effects models for termination within cap; full-cache seed spread as the reference for what counts as an effect; Holm over a pre-declared family (policy x budget at caps 4k and 16k vs full cache); everything else exploratory.
- **Pre-declared primary question.** Does the policy ranking by accuracy at a 2k cap equal the ranking at 16k? (policy x cap interaction).

## 4. Resource estimate (assumptions, not measurements)
Generation volume = questions x conditions x seeds x mean length. Assume mean 4k tokens at 1.5B and 3k at 8B on MATH-500 [from our diagnostics and the R-KV table of average lengths, 2.9k for R1-Llama-8B, **[reported]**].
| Block | Generations | Tokens | Time if 2,000 tok/s aggregate | Time if 500 tok/s aggregate |
|---|---|---|---|---|
| Stage 0 (8B, 500 q x 2 arms x 8 samples) | 8,000 | about 24M | 3.3 h | 13 h |
| Stage 1, 1.5B (500 x (3 full + 3 policies x 4 budgets x 3 seeds)) | 19,500 | about 78M | 11 h | 43 h |
| Stage 1, 8B (same) | 19,500 | about 58M | 8 h | 32 h |
The unknown that dominates cost is aggregate throughput of the HF decoding-compression code under batching. The R-KV README example uses batch size 1; the reported large-batch efficiency numbers do not say which backend produced them **[reported]**; the R-KV vLLM port could be much faster but supports R-KV only. **Therefore Stage 0 must measure tokens/second at several batch sizes first**, and Stage 1 is scoped from that number. If throughput is below about 500 tok/s, reduce to 200 questions and 2 budgets.

## 5. Commands to run on the GPU machine (from the READMEs; check flags with `--help`)
```bash
# environment A: R-KV
git clone https://github.com/Zefan-Cai/R-KV && cd R-KV/HuggingFace
pip install -r requirements.txt && pip install -e .
export CUDA_VISIBLE_DEVICES=0
python3 run_math.py --dataset_path ./data/<math500 jsonl, path to confirm> --save_path ./outputs/rkv_b1024.jsonl \
  --model_path deepseek-ai/DeepSeek-R1-Distill-Llama-8B --max_length 16384 --eval_batch_size 8 \
  --method rkv --kv_budget 1024 --window_size 8 --mix_lambda 0.1 --divide_method step_length --divide_length 128 \
  --do_sample --temperature 0.6 --top_p 0.95 --use_chat_template
# full-cache reference: same command with the full-cache method name (check run_math.py for its exact name)

# environment B: minghui-liu fork (H2O, StreamingLLM, R-KV cross-check)
git clone https://github.com/minghui-liu/kvpress && cd kvpress && pip install -e . && cd reason
python evaluate.py --dataset <math500 key, to confirm> --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --press_name h2o --cache_budget 1024 --max_new_tokens 16384 --num_samples 500 --device cuda:0
```
Open items on arrival: the exact MATH-500 data path and dataset key; whether sampling temperature/top-p/seed can be set in the fork; whether batching is supported; the full-cache method flag in R-KV. Resolve these before any timing.

## 6. What stays out
No mechanism claims (no restoration experiments) until a comparison shows an effect; our masking apparatus and its validation notes are kept for that follow-up. Our own decode loop is not used for any Stage 0 or Stage 1 number.

## 7. Abandon or reduce if
The R-KV reproduction row does not match within sampling error; the full-cache seed spread in termination at the 4k cap is as large as any policy effect; or throughput makes Stage 1 more than about 15 GPU hours (then ask before shrinking the design).
