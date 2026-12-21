#!/usr/bin/env bash
# Prints one command-line argument per line. Does not start the robot application.
set -eu
case "${1:-}" in
  View80|B1Protected|A0) ;;
  *) echo 'Usage: bash scripts/view80_flags.sh View80|B1Protected|A0 [seed]' >&2; exit 2 ;;
esac
seed=${2-101}
if [[ $# -gt 2 || ! $seed =~ ^(0|[1-9][0-9]{0,8})$ ]]; then
  echo 'Use a single nonnegative integer seed with at most nine digits.' >&2
  exit 2
fi
refinement=()
strategy=probabilistic_nbv
if [[ "$1" != View80 ]]; then
  refinement=(--nero-grasp-refine)
  strategy=sim_evidence_nbv
fi
printf '%s\n' \
  --grasp-generator graspgenx --genx-adapter-model "$1" \
  --graspgenx-num-grasps 32 --graspgenx-topk-per-pass 32 --graspgenx-seed "$seed" \
  --graspgenx-table-first "${refinement[@]}" \
  --active-view --active-view-strategy "$strategy" --no-active-multiview-gate \
  --probabilistic-nbv-config config/probabilistic_nbv.yaml --active-side-view-count 2
