#!/usr/bin/env bash
# Hyperparameter sensitivity analysis for DiAM MDRE
# Strategy: serial training, training & evaluation parallel
# All runs: K=50, seed=42, bf16
set -e

SEED=42
K=50
LOG_DIR="logs/sensitivity"
mkdir -p "$LOG_DIR"

BASE_TRAIN="uv run python scripts/train_diam.py \
  --data-seed $SEED --seed $SEED --expert-seed $SEED \
  --k $K --bf16"

BASE_EVAL="uv run python scripts/evaluate_all_tasks.py --method diam"

# ── Experiment definitions ────────────────────────────────────────────────────
# Format: "exp_id|extra_train_args"
# Current main result (seed42, ΔP=0.3, ε=0.15, λ_sft=1.0, τ=1.0) is reused as reference.

EXPERIMENTS=(
  # ── ΔP sweep (ε=0.15 fixed; ΔP=0.1 violates ΔP-ε≥0, prob clamped to 0) ─
  "sens_dp0.1|--mdre-base-drop-rate 0.1 --mdre-epsilon 0.15"
  "sens_dp0.2|--mdre-base-drop-rate 0.2 --mdre-epsilon 0.15"
  "sens_dp0.5|--mdre-base-drop-rate 0.5 --mdre-epsilon 0.15"
  "sens_dp0.7|--mdre-base-drop-rate 0.7 --mdre-epsilon 0.15"
  # ── ε sweep (ΔP=0.3 fixed; ε=0.4 violates ΔP-ε≥0, prob clamped to 0) ───
  "sens_eps0.01|--mdre-base-drop-rate 0.3 --mdre-epsilon 0.01"
  "sens_eps0.05|--mdre-base-drop-rate 0.3 --mdre-epsilon 0.05"
  "sens_eps0.1|--mdre-base-drop-rate 0.3 --mdre-epsilon 0.1"
  "sens_eps0.2|--mdre-base-drop-rate 0.3 --mdre-epsilon 0.2"
  "sens_eps0.4|--mdre-base-drop-rate 0.3 --mdre-epsilon 0.4"
  # ── lambda_sft sweep (lambda_kd=1.0 fixed) ───────────────────────────────
  "sens_lsft0.1|--lambda-sft 0.1 --lambda-kd 1.0"
  "sens_lsft0.2|--lambda-sft 0.2 --lambda-kd 1.0"
  "sens_lsft0.5|--lambda-sft 0.5 --lambda-kd 1.0"
  "sens_lsft2.0|--lambda-sft 2.0 --lambda-kd 1.0"
  # ── temperature sweep ─────────────────────────────────────────────────────
  "sens_tau0.5|--temperature 0.5"
  "sens_tau2.0|--temperature 2.0"
  "sens_tau4.0|--temperature 4.0"
)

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

for entry in "${EXPERIMENTS[@]}"; do
  EXP_ID="${entry%%|*}"
  EXTRA_ARGS="${entry##*|}"

  echo "========================================================"
  echo "[TRAIN] $EXP_ID  args: $EXTRA_ARGS"
  echo "========================================================"

  $BASE_TRAIN \
    --exp-id "$EXP_ID" \
    $EXTRA_ARGS \
    > "$LOG_DIR/train_${EXP_ID}.log" 2>&1

  echo "[TRAIN] Done: $EXP_ID"

  # Evaluate previous run in background (parallel with next training)
  if [ -n "$PREV_EXP_ID" ]; then
    eval_bg "$PREV_EXP_ID"
  fi

  PREV_EXP_ID="$EXP_ID"
done

# Evaluate the last run
if [ -n "$PREV_EXP_ID" ]; then
  eval_bg "$PREV_EXP_ID"
fi

echo "[ALL TRAINING DONE] Waiting for evaluations to finish..."
wait
echo "[ALL DONE]"
