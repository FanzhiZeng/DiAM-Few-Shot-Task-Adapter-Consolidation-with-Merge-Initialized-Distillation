#!/usr/bin/env bash
# Train all 7 BERT expert adapters sequentially.
#
# Usage:
#   bash scripts/run_train_experts__04.sh
#   bash scripts/run_train_experts__04.sh --seed 3407
#
# All extra arguments are forwarded to train_expert__04.py.
# bf16 is enabled by default; pass --no-bf16 to disable.

set -euo pipefail

TASKS=(cola mnli mrpc qnli qqp rte sst2)
SEED=42
EXTRA_ARGS=()
USE_BF16=true

# Parse simple flags from this script's arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --seed)
            SEED="$2"
            shift 2
            ;;
        --no-bf16)
            USE_BF16=false
            shift
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

BF16_FLAG=""
if [[ "$USE_BF16" == "true" ]]; then
    BF16_FLAG="--bf16"
fi

echo "========================================"
echo "Expert adapter training"
echo "Tasks : ${TASKS[*]}"
echo "Seed  : ${SEED}"
echo "bf16  : ${USE_BF16}"
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    echo "Extra : ${EXTRA_ARGS[*]}"
fi
echo "========================================"

TOTAL=${#TASKS[@]}
IDX=0

for TASK in "${TASKS[@]}"; do
    IDX=$((IDX + 1))
    echo ""
    echo "[${IDX}/${TOTAL}] Starting task: ${TASK}  ($(date '+%Y-%m-%d %H:%M:%S'))"
    echo "----------------------------------------"

    uv run python scripts/train_expert__04.py \
        --task "${TASK}" \
        --seed "${SEED}" \
        ${BF16_FLAG} \
        "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"

    echo "----------------------------------------"
    echo "[${IDX}/${TOTAL}] Finished task: ${TASK}  ($(date '+%Y-%m-%d %H:%M:%S'))"
done

echo ""
echo "========================================"
echo "All ${TOTAL} tasks completed."
echo "========================================"
