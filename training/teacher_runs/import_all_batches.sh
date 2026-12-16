#!/usr/bin/env bash
# Build the cumulative 50-record GPT-6 teacher dataset from the committed batches.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_root"

input="training/seed/proposed.jsonl"
mkdir -p "artifacts/teacher"

while read -r batch split limit; do
  manifest="artifacts/teacher/gpt6-batch-${batch}-manifest.json"
  candidates="training/teacher_runs/batch-${batch}/gpt6-candidates.jsonl"
  output="artifacts/teacher/gpt6-batch-${batch}-dataset.jsonl"

  memora teacher-data-prompt \
    --input "$input" \
    --output "$manifest" \
    --split "$split" \
    --limit "$limit"

  memora teacher-data-import \
    --input "$input" \
    --manifest "$manifest" \
    --candidates "$candidates" \
    --output "$output"

  input="$output"
done <<'BATCHES'
001 train 5
002 train 5
003 train 20
004 validation 10
005 test 10
BATCHES

printf 'Teacher dataset created: %s\n' "$input"
