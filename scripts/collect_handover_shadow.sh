#!/usr/bin/env bash
# Full E0 move_j grasp -> MIT wrist visual servo -> external RGB (ArUco ROI) + MIT seven-axis shadow collection.
# No pull model is loaded; the fusion handover never opens the held object.
# --static records existing hold without starting a control sender.
set -euo pipefail

usage() {
  printf '%s\n' 'Usage: bash scripts/collect_handover_shadow.sh [Any|Left|Right] [--target-class CLASS] [--roi-mode aruco|manual] [--aruco-dict DICT] [--aruco-id ID] [--aruco-expand SCALE] [--held] [--static] [--group GRASP_ID --split train|validation|test]' \
    'Receiver side defaults to Any (ROI-only, either hand). Left/Right restricts to one handedness.' \
    'Grasp: E0 + move_j (--profile orbbec-multi --graspgenx-table-only --genx-adapter-model E0); post-lift servo/handover: MIT.' \
    'Wrist: Gemini335 CP0F4630000K; global: Femto Bolt CL87B530020 RGB 1280x720@30.' \
    'ROI mode defaults to aruco (auto-locks around gripper ArUco marker after hold; R still overrides manually).' \
    '--held: already holding an object; enter MIT servo directly, skipping initial pose, opening and grasp.' \
    '--static: already-held object, receive-only synchronized RGB/torque; no motion or mode/gripper commands.' \
    '--group identifies one physical grasp, including restarts; keep it in one split.'
}

receiver_side=Any
receiver_side_set=0
target_class=banana
genx_model=E0
roi_mode=aruco
aruco_dict=DICT_4X4_50
aruco_ids=()
aruco_expand=3.0
collection_phase=all
collection_group=
collection_split=
static_collection=0
while [[ $# -gt 0 ]]; do
  arg="$1"
  case "$arg" in
    Any|Left|Right)
      if [[ "$receiver_side_set" == 1 ]]; then
        printf '%s\n' 'Specify receiver side only once: Any, Left or Right.' >&2
        exit 2
      fi
      receiver_side="$arg"
      receiver_side_set=1
      ;;
    --target-class|--genx-model|--roi-mode|--aruco-dict|--aruco-id|--aruco-expand)
      if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
        printf '%s needs a value.\n' "$arg" >&2
        exit 2
      fi
      case "$arg" in
        --target-class) target_class="$2" ;;
        --genx-model)
          if [[ "$2" != native && "$2" != E0 && "$2" != E2 && "$2" != E3 ]]; then
            printf 'Invalid --genx-model: %s (expected native, E0, E2 or E3).\n' "$2" >&2
            exit 2
          fi
          genx_model="$2"
          ;;
        --roi-mode)
          if [[ "$2" != aruco && "$2" != manual ]]; then
            printf 'Invalid --roi-mode: %s (expected aruco or manual).\n' "$2" >&2
            exit 2
          fi
          roi_mode="$2"
          ;;
        --aruco-dict) aruco_dict="$2" ;;
        --aruco-id) aruco_ids+=("$2") ;;
        --aruco-expand) aruco_expand="$2" ;;
      esac
      shift
      ;;
    --held)
      if [[ "$collection_phase" == servo ]]; then
        printf '%s\n' 'Specify --held only once.' >&2
        exit 2
      fi
      collection_phase=servo
      ;;
    --static)
      if [[ "$static_collection" == 1 ]]; then printf '%s\n' 'Specify --static only once.' >&2; exit 2; fi
      static_collection=1
      ;;
    --group|--split)
      if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
        printf '%s needs a value.\n' "$arg" >&2
        exit 2
      fi
      if [[ "$arg" == --group ]]; then
        if [[ -n "$collection_group" ]]; then printf '%s\n' 'Specify --group only once.' >&2; exit 2; fi
        collection_group="$2"
      else
        if [[ -n "$collection_split" ]]; then printf '%s\n' 'Specify --split only once.' >&2; exit 2; fi
        collection_split="$2"
      fi
      shift
      ;;
    --help|-h) usage; exit 0 ;;
    *) printf 'Unknown argument: %s\n' "$arg" >&2; usage >&2; exit 2 ;;
  esac
  shift
done
if [[ "$static_collection" == 1 && ( -z "$collection_group" || -z "$collection_split" ) ]]; then
  printf '%s\n' '--static requires --group GRASP_ID and --split train|validation|test.' >&2
  exit 2
fi
collection_args=()
dataset_root=logs/handover_mit_dataset_20261201
save_dir=logs/handover_fusion_20261201/e0_movej_mit_shadow
if [[ -n "$collection_group" || -n "$collection_split" ]]; then
  if [[ ! "$collection_group" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$ || ! "$collection_split" =~ ^(train|validation|test)$ ]]; then
    printf '%s\n' 'Supply --group GRASP_ID and --split train|validation|test together; group uses letters, digits, _, . or -.' >&2
    exit 2
  fi
  for other_split in train validation test; do
    if [[ "$other_split" != "$collection_split" && -d "$(dirname "${BASH_SOURCE[0]}")/../$dataset_root/$other_split/$collection_group" ]]; then
      printf 'Physical grasp %s already exists in %s; keep restarts in that split.\n' "$collection_group" "$other_split" >&2
      exit 2
    fi
  done
  collection_args=(--fusion-collection-group "$collection_group" --fusion-collection-split "$collection_split")
  save_dir="$dataset_root/$collection_split/$collection_group"
fi
if [[ "$collection_phase" == servo ]]; then
  genx_grasp_args=()
elif [[ "$genx_model" == native ]]; then
  genx_grasp_args=(--graspgenx-contact-advance auto --nero-grasp-refine)
else
  genx_grasp_args=(
    --graspgenx-table-only --graspgenx-table-margin 0 --graspgenx-table-path-margin 0
    --graspgenx-finger-clearance-samples 5 --graspgenx-finger-path-margin 0 --graspgenx-seed 42
    --graspgenx-num-grasps 64 --graspgenx-topk-per-pass 20
    --genx-adapter-model "$genx_model"
  )
  if [[ "$genx_model" != E0 ]]; then
    genx_grasp_args+=(--genx-adapter-lambda-position 0.75 --genx-adapter-lambda-rotation 0.75)
  fi
fi
aruco_args=(--fusion-roi-mode "$roi_mode" --fusion-aruco-dict "$aruco_dict" --fusion-aruco-expand "$aruco_expand")
if [[ ${#aruco_ids[@]} -gt 0 ]]; then
  aruco_args+=(--fusion-aruco-ids "${aruco_ids[@]}")
fi
: "${CONDA_PREFIX:?Activate grasp_yolo26 before running this script}"
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
if [[ "$static_collection" == 1 ]]; then
  exec "$CONDA_PREFIX/bin/python" scripts/collect_handover_static.py \
    --receiver-side "$receiver_side" --group "$collection_group" --split "$collection_split"
fi
"$CONDA_PREFIX/bin/python" tools/check_handover_usb.py --wrist-serial CP0F4630000K
export MOTION_SUPPORT_RELEASE_HEIGHT=0.025
printf '[collect] target=%s receiver=%s roi_mode=%s phase=%s grasp=%s/move_j servo=MIT handover=shadow\n' \
  "$target_class" "$receiver_side" "$roi_mode" "$collection_phase" "$genx_model"
printf '[collect] save_dir=%s group=%s split=%s\n' "$save_dir" "${collection_group:-unassigned}" "${collection_split:-unassigned}"

exec bash scripts/run_grasp_safe.sh --profile orbbec-multi \
  --phase "$collection_phase" --execute \
  --camera-backend orbbec --camera-serial CP0F4630000K \
  --nero-firmware V111 \
  --target-class "$target_class" \
  --trajectory-executor move_j \
  --active-side-view-count 2 --grasp-required-view-count 2 --no-mgpc --preview-cloud \
  "${genx_grasp_args[@]}" \
  --enable-servo-delivery --target-source mediapipe --hand-camera-center \
  --servo-preview --servo-diagnostics --hand-depth-radius 8 \
  --fusion-handover shadow --fusion-global-backend orbbec --fusion-global-serial CL87B530020 \
  --fusion-global-width 1280 --fusion-global-height 720 --fusion-global-fps 30 \
  --fusion-receiver-side "$receiver_side" \
  "${aruco_args[@]}" \
  "${collection_args[@]}" \
  --delivery-distance 0.25 --fusion-ready-distance 0.28 \
  --fusion-ready-seconds 0.15 --fusion-baseline-seconds 3 \
  --max-linear-vel 0.03 --max-joint-vel 0.08 --max-angular-vel 0.15 \
  --impedance-target-linear-vel 0.03 --impedance-target-angular-vel 0.15 \
  --save-dir "$save_dir"
