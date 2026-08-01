#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COPA_CHECKPOINT="${COPA_CHECKPOINT:?Set COPA_CHECKPOINT to a trained LoRA checkpoint.}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/evaluation}"

cd "${REPO_ROOT}"

python -u src/copa_evaluate.py \
  --model_path "${COPA_CHECKPOINT}" \
  --data_path data/copa_test.json \
  --output_dir "${OUTPUT_DIR}" \
  --shots 2 3 4 5 \
  --max_perm_num 120 \
  --test_task_size 100 \
  --batch_size 16 \
  --seed 42
