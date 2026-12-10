# Restoration record

Date: 2026-12-11. This file records where mini-vLLM came from, why it left the portfolio and what the restoration changed.

## Where the code was

| Fact | Evidence |
|---|---|
| The engine was first built as `llm-inference-engine`. First commit 2026-06-22. | `git log --reverse` in this repo (`e5dbd88`) |
| Milestones M1 to M7 landed 2026-06-30 to 2026-07-04. The July README records M1 to M7 metrics. | commits `230bebe` to `143a9b2` |
| A robustness audit, a GQA decode optimization, an API extension and a Next.js project page followed in October 2026. | `b418e74`, `b5f77b3`, `d79fc46`, `00af524` |
| On 2026-11-01 the repo became a research repo. The engine moved to `apparatus/` and the repo was renamed `layer-skip-refusal`. The README called the engine "the instrument, not the contribution". | commits `719dca4`, `39eb2fd` |
| On 2026-11-15 the engine, its tests, its benchmarks and the website were deleted from the working tree. The commit message says "keep the research checks only". | commit `9a68c5c`; entry in `research/decisions.md` of that repo |
| The repo was later renamed `pruning-refusal-tradeoff`. The engine is in its history only. | `git log --all` in `pruning-refusal-tradeoff` |

## Why it left

1. The 2026-11-01 restructure demoted it to `apparatus/`. The pilot study uses plain Hugging Face `transformers`, so the engine did not serve the research.
2. On 2026-11-15 the owner asked to remove what the research did not need. The decision record says so. It also says the history keeps every file and the old GitHub Pages site stays online.
3. The engine was never in the resume repo. That repo starts on 2026-11-23, after the removal, and no commit mentions it.
4. The personal website had a project row for it, driven by the GitHub API. Commit `b3712b5` of the website repo (2026-11-01) removed the whole Projects section.

Nothing was lost. This was a demotion, not a deletion. The removal suited the research. It cost the portfolio its strongest systems project.

## Proof that the code is unchanged

`git diff --stat -M 00af524 9a68c5c^ -- mini_vllm tests benchmarks` shows 36 files renamed, 0 insertions and 0 deletions. The engine, tests and benchmarks at the last root-layout commit (`00af524`) equal the code at the commit before deletion.

## What the restoration did

- Cloned `pruning-refusal-tradeoff` with `git clone --no-local` into `mini-vllm`. The source repo is untouched.
- Started from `00af524`, the last commit with the original root layout. The branch keeps 79 original commits. No history was rewritten.
- Installed torch 2.15.0 and transformers 5.27.0 on CPU. No dependency edit was needed. The code ran as it was.
- Ran the tests: 48 passed, 11 skipped (CUDA).
- Set `asyncio_default_fixture_loop_scope` in `pyproject.toml` to remove a pytest-asyncio warning.
- Added `benchmarks/kv_memory_utilization.py` and a CPU smoke result.
- Rewrote the README. The old README had stale test counts (50 total; the suite now has 59) and an engine-inside-research frame.
- Removed the `origin` remote of the clone, so a push cannot go to the wrong repo.

## Not done

- No GPU run. The Triton kernel and the paged runner are unverified here. The private Kaggle kernel `mini-vllm-gpu-audit` (named in the old decision record) may hold newer GPU logs. Check it.
- No GitHub repo was created and nothing was pushed.
- The Pages site at `shlokkvaishnav.github.io/layer-skip-refusal` may still be online. Check it and decide.
