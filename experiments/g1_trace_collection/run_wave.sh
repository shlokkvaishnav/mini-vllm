#!/bin/sh
# Run ONE G1 run on the one GPU, with the safety checks and the 4 h cap of run_all.sh. Used to start several runs at once
# (the GPU is idle most of the time: HuggingFace decoding is limited by one CPU core). Each call uses one CPU core.
# Usage: sh run_wave.sh WORKDIR OUTDIR NAME METHOD BUDGET SEED MAXP SKIP BATCH [extra run_g1 args]
set -eu
W="$1"; O="$2"; n="$3"; m="$4"; b="$5"; s="$6"; mp="$7"; sk="$8"; bs="$9"; shift 9
HERE="$(cd "$(dirname "$0")" && pwd)"
export HF_HOME="$W/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
START=$(cat "$O/start_epoch"); left=$(( 14400 - ( $(date +%s) - START ) ))
[ "$left" -gt 600 ] || { echo "hard cap reached; skip $n"; exit 0; }
apps_foreign=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | while read p; do [ -n "$p" ] && [ "$(ps -o user= -p "$p" 2>/dev/null)" != "$(id -un)" ] && echo "$p"; done | wc -l)
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); temp=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | head -1)
{ [ "$apps_foreign" -eq 0 ] && [ "$free" -ge 9000 ] && [ "$temp" -lt 80 ]; } || { echo "GPU not safe for $n (foreign=$apps_foreign free=$free temp=$temp); stay queued"; exit 3; }
tree="$W/rkv_patched"; case "$n" in ni_orig) tree="$W/rkv_orig";; esac
echo "$(date -u +%FT%TZ) start $n (cap left $left s, GPU free $free MiB)" >> "$O/gpu_clock.txt"
STOP=$(( START + 14400 - 420 ))   # generation stops 7 minutes before the 4 h cap, whatever has been reached
timeout -k 20 $(( left - 120 )) "$W/venv/bin/python" "$HERE/run_g1.py" --stop_epoch "$STOP" --code "$tree/HuggingFace" --data "$W/data100/math.jsonl" --out "$O/$n" \
  --model "$W/models/r1-distill-qwen-1.5b" --method "$m" --kv_budget "$b" --seed "$s" --max_prompts "$mp" --skip_prompts "$sk" \
  --eval_batch_size "$bs" --deadline_s $(( left - 240 )) "$@"
echo "$(date -u +%FT%TZ) end $n" >> "$O/gpu_clock.txt"
