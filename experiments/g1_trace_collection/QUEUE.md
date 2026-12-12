# G1 queue record

| Field | Value |
|---|---|
| Status | **DONE 2026-12-13.** See `G1_REPORT.md`. |
| Approved | 2026-12-12, by the owner, as a bounded exploratory trace-collection experiment |
| Waiting for | An authorized GPU environment. None exists now: this Mac has no CUDA device, and no GPU host was named for this experiment. |
| Budget | Target 3 h, hard cap 4 h of GPU wall-clock (`PROTOCOL.md` section 6) |
| Matrix | 1 model, about 100 MATH prompts, 3 configs (full, R-KV, StreamingLLM). Fixed. |

## What "authorized" means here
- The owner names the machine in the chat (for example "use host X"). I do not choose a machine from `~/.ssh/config`, from the replica-diversity scheduler, or from any other list.
- The machine is **not** one of the replica-diversity hosts, and G1 shares no GPU, disk or process with those jobs. Before the start I check that no replica-diversity process runs on it. I do not stop, signal or re-prioritize anything that I did not start.
- If the only free GPU belongs to the replica-diversity jobs, G1 stays queued.

## Launch checklist (about 5 minutes of my time, no GPU time)
1. Owner names the machine and confirms the 4 h cap.
2. Machine has one free GPU (at least 24 GB), Python 3.10 or newer, internet for the model (about 3.3 GB) and the pinned R-KV repository.
3. `sh setup_env.sh WORKDIR` (clone at the pinned commit, apply the patch, make the 100-prompt file, install the pinned requirements, which need `transformers` below 4.56).
4. `sh run_all.sh WORKDIR OUTDIR`. It runs the CPU tests, the greedy non-interference pair, a pilot, the main runs and the optional seeds. It stops by itself at the hard cap.
5. Copy `OUTDIR` back to `data/runs/` here. Check the manifest (`sha256sum`). Run `analyze_g1.py` on the CPU.
6. Write `G1_REPORT.md`: answers to the six questions of `PROTOCOL.md`, using the pre-declared criteria only.

## Already checked without a GPU (2026-12-12)
- `test_recorder.py`: PASS. Real R-KV and StreamingLLM classes on CPU. Outputs are bit-identical with and without the recorder. Positions equal R-KV's own record.
- `test_demand.py`: PASS. 288 cases against a brute-force count.
- `analyze_g1.py` ran on synthetic traces end to end (the numbers mean nothing; the pipeline works).
- `rkv_trace.patch` applies cleanly to a fresh clone of the pinned commit.
- The R2 replay loop still passes its equivalence test with the new hook.

## Not checked (needs the GPU)
- The HuggingFace path at batch 25 runs in the pinned `transformers` version on the chosen GPU.
- The output file keys of `run_math.py` match `analyze_g1.py` (read from the source: `output`, `answer`, `sample_idx`).
- Speed. The time estimate (about 3 h) is a guess from G0's 29 minutes per config in a different engine.
