#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  printf '%s\n' 'Usage: bash scripts/collect_genx_manual.sh [--execute] [--target-class banana] [grasp options]' \
    'Collects guarded GenX pose corrections with open jaws and the Orbbec multi-view profile.' \
    'The GenX tabletop margin defaults to 3 mm (--graspgenx-table-margin 0.003).' \
    '--execute enables the teaching window and grasp approach. Observation setup can move the arm even without --execute.'
  exit 0
fi

RUN_DIR="logs/genx_manual_$(date +%Y%m%d_%H%M%S)"
exec bash "$PROJECT_DIR/scripts/run_grasp_safe.sh" --profile orbbec-multi \
  --target-class banana --grasp-required-view-count 3 --no-mgpc --preview-cloud \
  --graspgenx-table-margin 0.003 \
  --save-dir "$RUN_DIR/workflow" "$@" \
  --phase grasp --trajectory-executor move_j --grasp-generator graspgenx \
  --graspgenx-manual-collect
