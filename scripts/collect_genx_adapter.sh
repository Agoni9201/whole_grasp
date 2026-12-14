#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" || $# -lt 1 ]]; then
  printf '%s\n' \
    'Usage: bash scripts/collect_genx_adapter.sh <target-class> [train|test] [extra args...]' \
    'Examples:' \
    '  bash scripts/collect_genx_adapter.sh cucumber          # defaults to train' \
    '  bash scripts/collect_genx_adapter.sh radish train' \
    '  bash scripts/collect_genx_adapter.sh carrot test'
  exit 0
fi

OBJ="$1"
shift
SPLIT="train"
if [[ "${1:-}" == "train" || "${1:-}" == "test" ]]; then
  SPLIT="$1"
  shift
fi

RUN_DIR="logs/genx_collect_v2/${SPLIT}/${OBJ}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR"
echo "[collect] split=${SPLIT} target=${OBJ} dir=${RUN_DIR}"

MOTION_SUPPORT_RELEASE_HEIGHT="${MOTION_SUPPORT_RELEASE_HEIGHT:-0.050}" \
bash "$PROJECT_DIR/scripts/run_grasp_safe.sh" --profile orbbec-multi \
  --phase grasp --execute --target-class "$OBJ" --trajectory-executor move_j \
  --active-side-view-count 2 --grasp-required-view-count 2 --no-mgpc --preview-cloud \
  --genx-adapter-collect \
  --motion-payload-robot-clearance 0.005 \
  --graspgenx-table-margin 0 --graspgenx-table-path-margin 0 \
  --graspgenx-finger-clearance-samples 5 --graspgenx-finger-path-margin 0.001 \
  --graspgenx-num-grasps 64 --graspgenx-topk-per-pass 20 \
  --genx-adapter-model E0 \
  --save-dir "$RUN_DIR/workflow" "$@" \
  2>&1 | tee "$RUN_DIR/terminal.log"
