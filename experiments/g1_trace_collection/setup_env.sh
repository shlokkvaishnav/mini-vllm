#!/bin/sh
# Prepare the pinned R-KV code with the one-line trace hook. Run on the authorized GPU machine.
# Usage: sh setup_env.sh WORKDIR     (WORKDIR must be new or empty)
set -eu
W="${1:?usage: setup_env.sh WORKDIR}"
SHA=bdf3e06a45ae40473119d9f2aba2a326728daf63          # same commit as G0 (Apache-2.0)
HERE="$(cd "$(dirname "$0")" && pwd)"
[ -z "$(ls -A "$W" 2>/dev/null || true)" ] || { echo "WORKDIR is not empty"; exit 1; }
mkdir -p "$W" "$W/cache" "$W/models"
git clone -q https://github.com/zefan-cai/R-KV.git "$W/rkv_orig"
git -C "$W/rkv_orig" checkout -q "$SHA"
cp -R "$W/rkv_orig" "$W/rkv_patched"
(cd "$W/rkv_patched" && patch -p1 < "$HERE/rkv_trace.patch")
# first 100 MATH prompts, same file name the code expects (dataset name comes from the file name)
mkdir -p "$W/data100"
head -n 100 "$W/rkv_orig/HuggingFace/data/math.jsonl" > "$W/data100/math.jsonl"
wc -l "$W/data100/math.jsonl"
python3 -m venv "$W/venv"
export PIP_CACHE_DIR="$W/cache/pip" HF_HOME="$W/cache/hf" PIP_DISABLE_PIP_VERSION_CHECK=1
"$W/venv/bin/pip" -q install --upgrade pip
# pinned versions (R-KV needs transformers >= 4.48.1 and < 4.56)
"$W/venv/bin/pip" -q install torch==2.7.1 transformers==4.55.4 accelerate==1.10.1 numpy==2.2.6 tqdm matplotlib huggingface_hub
"$W/venv/bin/pip" freeze > "$W/requirements.lock"
MODEL_REV=ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562   # DeepSeek-R1-Distill-Qwen-1.5B snapshot
"$W/venv/bin/python" -c "
from huggingface_hub import snapshot_download
p = snapshot_download('deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B', revision='$MODEL_REV', local_dir='$W/models/r1-distill-qwen-1.5b', allow_patterns=['*.json','*.safetensors','tokenizer*'])
print(p)"
(cd "$W/models/r1-distill-qwen-1.5b" && find . -type f | sort | xargs sha256sum) > "$W/model_files.sha256"
echo "ready: $W (patched code: $W/rkv_patched, original code: $W/rkv_orig, data: $W/data100)"
