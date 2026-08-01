#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:?Set MODEL_NAME_OR_PATH to a local path or model identifier.}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs}"
RUN_NAME="${RUN_NAME:-copa_llama3_8b_seed42}"

cd "${REPO_ROOT}"

python -u src/copa_train.py \
  --model_name_or_path "${MODEL_NAME_OR_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --run_name "${RUN_NAME}" \
  --train_data_path data/copa_train.json \
  --validation_data_path data/copa_validation.json \
  --min_shot 2 \
  --max_shot 5 \
  --batch_size 8 \
  --gradient_accumulation_steps 8 \
  --eval_batch_size 16 \
  --epoch 5 \
  --learning_rate 3e-5 \
  --weight_decay 0.1 \
  --perm_adv_steps 1 \
  --perm_adv_lr 0.7 \
  --perm_adv_tau 0.2 \
  --perm_adv_sinkhorn_iters 30 \
  --lambda_adv 0.5 \
  --gamma_stab 0.5 \
  --awp_eps 1e-4 \
  --wandb_mode disabled
