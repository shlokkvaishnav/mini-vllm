#!/bin/sh
# G1 runbook for the authorized GPU machine. One GPU. Do not run it anywhere else. Read PROTOCOL.md first.
# Usage: sh run_all.sh WORKDIR OUTDIR
# Writes OUTDIR/gpu_clock.txt (seconds used). Stops by itself at the hard cap.
set -eu
W="${1:?WORKDIR}"; O="${2:?OUTDIR}"
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
PY="$W/venv/bin/python"
EBS=25               # batch size: 100 prompts = 4 static batches (a batch runs until its longest request ends)
TARGET=10800          # 3 h: planned use of the GPU
HARD=14400            # 4 h: never exceed
START=$(date +%s); mkdir -p "$O"
used() { echo $(( $(date +%s) - START )); }
left() { echo $(( HARD - $(used) )); }
echo "start $(date -u +%FT%TZ)" > "$O/gpu_clock.txt"
run() {  # name method budget seed prompts tree extra
  n="$1"; shift
  lim=$(left); [ "$lim" -gt 300 ] || { echo "hard cap reached; skip $n"; return 0; }
  "$PY" "$HERE/run_g1.py" --code "$6/HuggingFace" --data "$W/data100/math.jsonl" --out "$O/$n" --model "$MODEL" \
     --method "$1" --kv_budget "$2" --seed "$3" --max_prompts "$4" --eval_batch_size "$EBS" --deadline_s $(( lim - 240 )) $7
  echo "$n done at $(used) s" >> "$O/gpu_clock.txt"
}
# 0. CPU tests of the instrumentation (seconds)
"$PY" -I "$HERE/test_recorder.py" "$W/rkv_patched"
# 1. pilot: one batch (25 prompts) per config, seed 42, with traces; and the non-interference pair (10 prompts, greedy, original tree vs patched tree)
run pilot_full   fullkv       1024 42 25 "$W/rkv_patched"
run pilot_rkv    rkv          1024 42 25 "$W/rkv_patched"
run pilot_stream streamingllm 1024 42 25 "$W/rkv_patched"
run ni_orig  rkv 1024 42 10 "$W/rkv_orig"    "--greedy --no_trace --eval_batch_size 10"
run ni_patch rkv 1024 42 10 "$W/rkv_patched" "--greedy --eval_batch_size 10"
"$PY" -I "$HERE/verify_noninterference.py" "$O/ni_orig" "$O/ni_patch" --greedy > "$O/noninterference_greedy.md"
cat "$O/noninterference_greedy.md"
grep -q "PASS" "$O/noninterference_greedy.md" || { echo "STOP: instrumentation changed outputs. Fix before any main run."; exit 2; }
# 2. size the main runs from the pilot (rule in PROTOCOL.md): projected seconds for 100 prompts, all three configs
N=$("$PY" - "$O" <<'PY'
import json, sys
o = sys.argv[1]
t = sum(json.load(open(f"{o}/pilot_{c}/run_summary.json"))["wall_s"] for c in ("full", "rkv", "stream"))
proj = t * 4.0                        # 25 prompts -> 100 prompts (model load time makes this a slight over-estimate)
n = 100 if proj <= 8640 else max(25, int(100 * 8640 / proj) // 25 * 25)
print(n)
PY
)
echo "main runs use $N prompts" >> "$O/gpu_clock.txt"
# 3. main runs, seed 42, traced
run full         fullkv       1024 42 "$N" "$W/rkv_patched"
run rkv          rkv          1024 42 "$N" "$W/rkv_patched"
run streamingllm streamingllm 1024 42 "$N" "$W/rkv_patched"
# 4. extra seeds (termination replication) only while the planned budget allows; same order each time
for s in 43 44; do
  [ "$(used)" -lt $(( TARGET - 3000 )) ] || { echo "no time for seed $s"; break; }
  run "full_s$s" fullkv 1024 "$s" "$N" "$W/rkv_patched"
  run "rkv_s$s"  rkv    1024 "$s" "$N" "$W/rkv_patched"
done
echo "end $(date -u +%FT%TZ), used $(used) s" >> "$O/gpu_clock.txt"
echo "Copy $O to the Mini-vLLM checkout and run analyze_g1.py on the CPU (PROTOCOL.md section 8)."
