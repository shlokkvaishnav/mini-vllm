#!/bin/sh
# G1 runbook for the authorized GPU machine. One GPU. Do not run it anywhere else. Read PROTOCOL.md first.
# Usage: sh run_all.sh WORKDIR OUTDIR
# Writes OUTDIR/gpu_clock.txt (seconds used). Stops by itself at the hard cap.
set -eu
W="${1:?WORKDIR}"; O="${2:?OUTDIR}"
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL="${MODEL_PATH:-$W/models/r1-distill-qwen-1.5b}"   # local snapshot, revision pinned in setup_env.sh
export HF_HOME="$W/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
PY="$W/venv/bin/python"
EBS=25               # batch size: 100 prompts = 4 static batches (a batch runs until its longest request ends)
TARGET=10800          # 3 h: planned use of the GPU
HARD=14400            # 4 h: never exceed
mkdir -p "$O"; [ -f "$O/start_epoch" ] || date +%s > "$O/start_epoch"; START=$(cat "$O/start_epoch")   # a relaunch keeps the original start: the 4 h cap counts from the first launch
used() { echo $(( $(date +%s) - START )); }
left() { echo $(( HARD - $(used) )); }
echo "launch $(date -u +%FT%TZ)" >> "$O/gpu_clock.txt"
gpu_ok() {  # safe to start? no foreign compute process, at least 20 GB free, temperature below 80 C
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  temp=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | head -1)
  [ "$apps" -eq 0 ] && [ "$free" -ge 20000 ] && [ "$temp" -lt 80 ]
}
run() {  # name method budget seed prompts tree extra
  n="$1"; shift
  [ -f "$O/$n/run_summary.json" ] && { echo "skip $n (done)"; return 0; }
  w=0; until gpu_ok; do w=$((w+1)); [ "$w" -le 20 ] || { echo "GPU not free or not safe; stop here (G1 stays queued)"; exit 3; }; sleep 30; done
  lim=$(left); [ "$lim" -gt 300 ] || { echo "hard cap reached; skip $n"; return 0; }
  "$PY" "$HERE/run_g1.py" --code "$5/HuggingFace" --data "$W/data100/math.jsonl" --out "$O/$n" --model "$MODEL" \
     --method "$1" --kv_budget "$2" --seed "$3" --max_prompts "$4" --skip_prompts "${SKIP:-0}" --eval_batch_size "$EBS" --deadline_s $(( lim - 240 )) ${6:-}
  echo "$n done at $(used) s" >> "$O/gpu_clock.txt"
}
# 0. CPU tests of the instrumentation (seconds)
"$PY" -I "$HERE/test_recorder.py" "$W/rkv_patched"
# 1. FIRST the GPU non-interference test: 10 prompts, greedy, original tree without recorder against patched tree with recorder
run ni_orig  rkv 1024 42 10 "$W/rkv_orig"    "--greedy --no_trace --eval_batch_size 10"
run ni_patch rkv 1024 42 10 "$W/rkv_patched" "--greedy --eval_batch_size 10"
"$PY" -I "$HERE/verify_noninterference.py" "$O/ni_orig" "$O/ni_patch" --greedy > "$O/noninterference_greedy.md"
cat "$O/noninterference_greedy.md"
grep -q "PASS" "$O/noninterference_greedy.md" || { echo "STOP: instrumentation changed outputs. Fix before any main run."; exit 2; }
# 2a. pilot: one batch (25 prompts) per config, seed 42, with traces. Its run_summary.json records the peak GPU memory.
run pilot_full   fullkv       1024 42 25 "$W/rkv_patched"
run pilot_rkv    rkv          1024 42 25 "$W/rkv_patched"
run pilot_stream streamingllm 1024 42 25 "$W/rkv_patched"
# 2b. size the main runs from the pilot (rule in PROTOCOL.md): projected seconds for 100 prompts, all three configs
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
# 3. main runs, seed 42, traced. The pilot batch (prompts 0 to 24) is the first batch of each main run:
#    same prompts, same seed, same code. The rest (prompts 25 to N-1) runs now. analysis merges the two parts (merge_runs.py).
if [ "$N" -gt 25 ]; then
  SKIP=25 run full_part2         fullkv       1024 42 "$N" "$W/rkv_patched"
  SKIP=25 run rkv_part2          rkv          1024 42 "$N" "$W/rkv_patched"
  SKIP=25 run streamingllm_part2 streamingllm 1024 42 "$N" "$W/rkv_patched"
fi
# 4. extra seeds (termination replication) only while the planned budget allows; same order each time
for s in 43 44; do
  [ "$(used)" -lt $(( TARGET - 3000 )) ] || { echo "no time for seed $s"; break; }
  run "full_s$s" fullkv 1024 "$s" "$N" "$W/rkv_patched"
  run "rkv_s$s"  rkv    1024 "$s" "$N" "$W/rkv_patched"
done
echo "end $(date -u +%FT%TZ), used $(used) s" >> "$O/gpu_clock.txt"
echo "Copy $O to the Mini-vLLM checkout and run analyze_g1.py on the CPU (PROTOCOL.md section 8)."
