#!/usr/bin/env bash
# TIES+SFT baseline: TIES initialisation + SFT-only fine-tuning (lambda_kd=0)
# K=50, 3 seeds (42, 3407, 100), bf16
# Serial training; evaluation runs in background parallel to next training.
set -e

K=50
LOG_DIR="logs/ties_sft"
mkdir -p "$LOG_DIR"

SEEDS=(42 3407 100)

BASE_EVAL="uv run python scripts/evaluate_all_tasks.py --method diam"

eval_bg() {
  local exp_id="$1"
  echo "[EVAL] Starting evaluation for $exp_id ..."
  $BASE_EVAL \
    --adapter-path "outputs/diam/${exp_id}/adapter" \
    --exp-id "$exp_id" \
    > "$LOG_DIR/eval_${exp_id}.log" 2>&1 \
    && echo "[EVAL] Done: $exp_id" \
    || echo "[EVAL] FAILED: $exp_id" &
}

PREV_EXP_ID=""

for SEED in "${SEEDS[@]}"; do
  EXP_ID="ties_sft_seed${SEED}_k${K}"

  echo "========================================================"
  echo "[TRAIN] $EXP_ID"
  echo "========================================================"

  uv run python scripts/train_diam.py \
    --exp-id "$EXP_ID" \
    --init-method ties \
    --lambda-kd 0 \
    --seed "$SEED" --data-seed 42 --expert-seed 42 \
    --k $K --bf16 \
    > "$LOG_DIR/train_${EXP_ID}.log" 2>&1

  echo "[TRAIN] Done: $EXP_ID"

  if [ -n "$PREV_EXP_ID" ]; then
    eval_bg "$PREV_EXP_ID"
  fi

  PREV_EXP_ID="$EXP_ID"
done

if [ -n "$PREV_EXP_ID" ]; then
  eval_bg "$PREV_EXP_ID"
fi

echo "[ALL TRAINING DONE] Waiting for evaluations to finish..."
wait
echo "[ALL DONE]"
