#!/usr/bin/env bash
# Parse the complete launcher before executing so edits cannot corrupt a running shell.
{
# One fresh evidence directory; only the foreground grasp process sends commands.
set -euo pipefail
mit_project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$mit_project_dir"
mit_plan=0
if [[ "${1:-}" == "--plan" ]]; then
  mit_plan=1
  shift
fi
mit_channel=can0
mit_args=("$@")
for ((mit_i=0; mit_i<${#mit_args[@]}; mit_i++)); do
  case "${mit_args[mit_i]}" in
    --nero-channel) mit_channel="${mit_args[mit_i+1]:?Missing --nero-channel value}" ;;
    --nero-channel=*) mit_channel="${mit_args[mit_i]#*=}" ;;
    --save-dir|--save-dir=*|--mit-q-log-dir|--mit-q-log-dir=*)
      printf '%s\n' 'Diagnostic launcher manages save directories; remove --save-dir/--mit-q-log-dir.' >&2
      exit 2 ;;
  esac
done
if [[ "$mit_plan" == 1 ]]; then
  printf '%s\n' 'PLAN ONLY: check NTP=no, create a fresh directory, bind passive receiver, then run:'
  printf '%q ' bash scripts/run_grasp_safe.sh "${mit_args[@]}" \
    --trajectory-executor mit --mit-q-log --mit-wire-log --save-dir '<new-run>/workflow'
  printf '\n'
  exit 0
fi
: "${CONDA_PREFIX:?Activate grasp_yolo26 before running this script}"
mit_python="$CONDA_PREFIX/bin/python"
"$mit_python" -c 'import can, pyAgxArm'  # import only: no bus/driver construction
command -v setsid >/dev/null
if [[ "$(timedatectl show -p NTP --value)" != no ]]; then
  printf '%s\n' 'NTP is not confirmed off. With robot control stopped, run sudo timedatectl set-ntp false, then retry.' >&2
  exit 2
fi
mkdir -p logs/mit_multiview_diag
mit_run_dir="$(mktemp -d "$mit_project_dir/logs/mit_multiview_diag/run_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
export MIT_DIAG_DIR="$mit_run_dir"
export PYTHONUNBUFFERED=1
mit_recorder_pid=''
mit_foreground_started=0
mit_cleanup() {
  if [[ -n "$mit_recorder_pid" ]]; then
    if kill -0 "$mit_recorder_pid" 2>/dev/null; then
      kill -TERM "$mit_recorder_pid" 2>/dev/null || true
    fi
    wait "$mit_recorder_pid" 2>/dev/null || true
  fi
}
trap mit_cleanup EXIT
# tee ignores SIGINT so the robot's normal Ctrl+C shutdown messages are retained.
# The passive recorder has its own session and keeps recording that shutdown.
mit_interrupt() {
  if [[ "$mit_foreground_started" == 0 ]]; then
    printf '%s\n' '[diagnostic] Cancelled outside foreground grasp; no further grasp will be started.' >&2
    exit 130
  fi
  printf '%s\n' '[diagnostic] Ctrl+C received; waiting for foreground grasp shutdown.' >&2
}
trap mit_interrupt INT
printf '[diagnostic] Evidence directory: %s\n' "$mit_run_dir"
timedatectl show -p NTP -p NTPSynchronized -p Timezone -p LocalRTC > "$mit_run_dir/clock_before.txt"
ip -details -statistics link show "$mit_channel" > "$mit_run_dir/can_before.txt"
ps -eo pid,ppid,comm,pcpu,pmem > "$mit_run_dir/processes_before.txt"
mit_command=(bash scripts/run_grasp_safe.sh "${mit_args[@]}" \
  --trajectory-executor mit --mit-q-log --mit-wire-log --save-dir "$mit_run_dir/workflow")
printf '%q ' "${mit_command[@]}" > "$mit_run_dir/command.txt"
printf '\n' >> "$mit_run_dir/command.txt"
"$mit_python" - "$mit_run_dir/run_manifest.json" "${mit_command[@]}" <<'PY'
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys
import time
files = ['control_backends/force_ctrl/mit_loop.py', 'control_backends/force_ctrl/diagnostic_trace.py',
         'real_nero_grasp/arm.py', 'real_nero_grasp/runtime_safety.py',
         'real_nero_grasp/mit_trajectory_executor.py', 'scripts/run_grasp_safe.sh',
         'tools/capture_can_passive.py', 'scripts/run_grasp_mit_diagnostic.sh']
try:
    sdk_version = importlib.metadata.version('pyAgxArm')
except importlib.metadata.PackageNotFoundError:
    sdk_version = None
environment_keys = set(re.findall(r'\$\{([A-Z][A-Z0-9_]*)(?::-|:)', Path('scripts/run_grasp_safe.sh').read_text()))
environment_keys.update(('PYTHONUNBUFFERED', 'MOTION_SUPPORT_RELEASE_HEIGHT'))
manifest = dict(command=sys.argv[2:], wall_time=time.time(), monotonic_time=time.monotonic(),
                cwd=os.getcwd(), python=sys.executable, python_version=platform.python_version(),
                kernel=platform.release(), sdk_version=sdk_version,
                source_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files},
                task_environment={key: os.environ.get(key) for key in sorted(environment_keys)},
                note='Diagnostics only; gains, motion limits and guards come from the supplied command and safe launcher.')
run_folder = Path(sys.argv[1]).parent
for name in files:
    destination = run_folder/'sources'/name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(name, destination)
Path(sys.argv[1]).write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
(run_folder/'operator_notes.txt').write_text('''本轮现场备注（按实际观察填写，未知写未知）：
视频文件名与对齐时间：
起步是否空载；末端、线缆、底座、供电是否有变化：
首次噪声阶段（初始运动/中心运动/中心保持/侧视1/回中心/侧视2/回中心/抓取）：
运动和停住时的差别；噪声是否随保持时间增大：
是否有接触、明显抖动或漂移：
停止后是否保持原位；普通位置保持后声音是否变化：
停止方式（正常结束/Ctrl+C/保护/现场急停）和时间：
''', encoding='utf-8')
PY
setsid "$mit_python" -u tools/capture_can_passive.py --capture --channel "$mit_channel" \
  --duration 0 --parent-pid "$$" --label multiview_mit_connect_to_shutdown \
  --output "$mit_run_dir/can_raw.jsonl" --ready-file "$mit_run_dir/can_ready.json" \
  > "$mit_run_dir/can_recorder.log" 2>&1 &
mit_recorder_pid=$!
mit_ready_deadline=$((SECONDS + 10))
while [[ ! -s "$mit_run_dir/can_ready.json" ]]; do
  if ! kill -0 "$mit_recorder_pid" 2>/dev/null || (( SECONDS >= mit_ready_deadline )); then
    cat "$mit_run_dir/can_recorder.log" >&2
    printf '%s\n' '[diagnostic] Passive receiver was not ready; grasp was not started.' >&2
    exit 2
  fi
  sleep 0.1
done
printf '%s\n' '[diagnostic] Passive receiver is bound. Starting grasp with original operator confirmations.'
set +e
mit_foreground_started=1
"${mit_command[@]}" 2>&1 | tee --ignore-interrupts "$mit_run_dir/terminal.log"
mit_pipeline_status=("${PIPESTATUS[@]}")
mit_foreground_started=0
set -e
mit_grasp_status="${mit_pipeline_status[0]}"
printf '%s\n' "$mit_grasp_status" > "$mit_run_dir/exit_code.txt"
printf '%s\n' "${mit_pipeline_status[1]}" > "$mit_run_dir/tee_exit_code.txt"
printf '%s\n' '[diagnostic] Grasp process exited; recording 5 more seconds of passive feedback.'
sleep 5
mit_cleanup
mit_recorder_pid=''
ip -details -statistics link show "$mit_channel" > "$mit_run_dir/can_after.txt" || true
timedatectl show -p NTP -p NTPSynchronized -p Timezone -p LocalRTC > "$mit_run_dir/clock_after.txt" || true
printf '[diagnostic] Grasp exit=%s. Keep the entire directory: %s\n' "$mit_grasp_status" "$mit_run_dir"
printf '%s\n' '[diagnostic] NTP was not changed or restored by this launcher.'
exit "$mit_grasp_status"
}
