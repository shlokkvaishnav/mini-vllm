#!/bin/sh
# Fetch the released per-request records used by G0 and verify their hashes.
# Source: https://github.com/zefan-cai/R-KV (Apache-2.0), commit below. Needs the gh CLI.
# Output goes to $1 (default ./data_raw). The raw files are not stored in this repository.
set -eu
OUT="${1:-./data_raw}"
REPO=zefan-cai/R-KV
BASE=results/validation-2026-07-08-h100/flashinfer_sweep
mkdir -p "$OUT/records"
for f in $(gh api "repos/$REPO/contents/$BASE/records?ref=bdf3e06a45ae40473119d9f2aba2a326728daf63" --jq '.[].name'); do
  gh api "repos/$REPO/contents/$BASE/records/$f?ref=bdf3e06a45ae40473119d9f2aba2a326728daf63" -H "Accept: application/vnd.github.raw" > "$OUT/records/$f"
done
gh api "repos/$REPO/contents/$BASE/harvest.json?ref=bdf3e06a45ae40473119d9f2aba2a326728daf63" -H "Accept: application/vnd.github.raw" > "$OUT/harvest.json"
( cd "$OUT" && shasum -a 256 -c "$(dirname "$0")/RAW_MANIFEST.sha256" ) 2>&1 | tail -3 || true
