#!/bin/sh
# Prepare the pinned R-KV code with the one-line trace hook. Run on the authorized GPU machine.
# Usage: sh setup_env.sh WORKDIR     (WORKDIR must be new or empty)
set -eu
W="${1:?usage: setup_env.sh WORKDIR}"
SHA=bdf3e06a45ae40473119d9f2aba2a326728daf63          # same commit as G0 (Apache-2.0)
HERE="$(cd "$(dirname "$0")" && pwd)"
[ -z "$(ls -A "$W" 2>/dev/null || true)" ] || { echo "WORKDIR is not empty"; exit 1; }
mkdir -p "$W"
git clone -q https://github.com/zefan-cai/R-KV.git "$W/rkv_orig"
git -C "$W/rkv_orig" checkout -q "$SHA"
cp -R "$W/rkv_orig" "$W/rkv_patched"
(cd "$W/rkv_patched" && patch -p1 < "$HERE/rkv_trace.patch")
# first 100 MATH prompts, same file name the code expects (dataset name comes from the file name)
mkdir -p "$W/data100"
head -n 100 "$W/rkv_orig/HuggingFace/data/math.jsonl" > "$W/data100/math.jsonl"
wc -l "$W/data100/math.jsonl"
python3 -m venv "$W/venv" && "$W/venv/bin/pip" -q install -r "$W/rkv_orig/HuggingFace/requirements.txt" torch numpy
echo "ready: $W (patched code: $W/rkv_patched, original code: $W/rkv_orig, data: $W/data100)"
