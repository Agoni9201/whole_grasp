"""Exercise shell lifecycle with fake CAN and a fake grasp command, never hardware."""

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import pytest


ROOT = Path(__file__).resolve().parents[1]


def executable(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


@pytest.fixture
def launcher(tmp_path):
    project = tmp_path / "project"
    for name in ("scripts/run_grasp_mit_diagnostic.sh", "tools/capture_can_passive.py"):
        destination = project / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, destination)
    for name in ("control_backends/force_ctrl/mit_loop.py", "control_backends/force_ctrl/diagnostic_trace.py",
                 "real_nero_grasp/arm.py", "real_nero_grasp/runtime_safety.py",
                 "real_nero_grasp/mit_trajectory_executor.py"):
        destination = project / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("# offline fixture only\n")
    conda = tmp_path / "conda"
    (conda / "bin").mkdir(parents=True)
    (conda / "bin/python").symlink_to(sys.executable)
    programs = tmp_path / "bin"
    executable(programs / "timedatectl", "#!/bin/bash\nif [[ \"$*\" == *--value* ]]; then echo \"${FAKE_NTP:-no}\"; else echo NTP=no; fi\n")
    executable(programs / "ip", "#!/bin/bash\necho 'fake CAN interface statistics'\n")
    executable(programs / "sleep", "#!/bin/bash\nif [[ \"$1\" == 5 ]]; then /bin/sleep 0.1; else /bin/sleep \"$@\"; fi\n")
    modules = tmp_path / "modules"
    modules.mkdir()
    (modules / "pyAgxArm.py").write_text("# Import-only stub; no robot API exists.\n")
    (modules / "can.py").write_text('''
import os
import time
from types import SimpleNamespace
class Bus:
    def __init__(self, **kwargs):
        if os.environ.get('FAKE_BIND_FAIL'):
            raise OSError('simulated bind failure')
        if os.environ.get('FAKE_DELAY_BIND'):
            time.sleep(1)
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def recv(self, timeout):
        time.sleep(0.01)
        return SimpleNamespace(timestamp=time.time(), arbitration_id=0x251, data=b'12345678',
            dlc=8, is_rx=True, is_extended_id=False, is_error_frame=False, is_remote_frame=False, is_fd=False)
''')
    executable(project / "scripts/run_grasp_safe.sh", '''#!/bin/bash
exec "$CONDA_PREFIX/bin/python" -u - "$@" <<'PY'
import json, os, signal, sys, time
from pathlib import Path
folder = Path(os.environ['MIT_DIAG_DIR'])
def stop(*unused):
    print('CONTROLLED_SHUTDOWN_COMPLETE', flush=True)
    (folder/'fake_shutdown_time').write_text(str(time.monotonic()))
    raise SystemExit(130)
signal.signal(signal.SIGINT, stop)
(folder/'fake_command.json').write_text(json.dumps(sys.argv[1:]))
(folder/'fake_started_time').write_text(str(time.monotonic()))
print('FAKE_GRASP_STARTED', flush=True)
if os.environ.get('FAKE_WAIT_FOR_INTERRUPT'):
    while True: time.sleep(0.01)
raise SystemExit(23)
PY
''')
    env = {**os.environ, "CONDA_PREFIX": str(conda), "PYTHONPATH": str(modules),
           "PATH": f"{programs}:{os.environ['PATH']}", "MIT_DIAG_DIR": "stale_old_run"}
    return project, env


def run_dirs(project):
    return list((project / "logs/mit_multiview_diag").glob("run_*"))


def test_plan_does_not_create_capture_or_launch_grasp(launcher):
    project, env = launcher
    result = subprocess.run(["bash", "scripts/run_grasp_mit_diagnostic.sh", "--plan", "--execute"],
                            cwd=project, env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0
    assert "--mit-wire-log" in result.stdout
    assert not (project / "logs").exists()


def test_capture_starts_before_grasp_and_preserves_nonzero_exit(launcher):
    project, env = launcher
    result = subprocess.run(["bash", "scripts/run_grasp_mit_diagnostic.sh", "--execute", "--nero-channel", "fake_can"],
                            cwd=project, env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode == 23, result.stderr + result.stdout
    folder, = run_dirs(project)
    ready = json.loads((folder / "can_ready.json").read_text())
    assert ready["monotonic_time"] <= float((folder / "fake_started_time").read_text())
    assert ready["channel"] == "fake_can"
    assert (folder / "exit_code.txt").read_text().strip() == "23"
    assert (folder / "tee_exit_code.txt").read_text().strip() == "0"
    command = json.loads((folder / "fake_command.json").read_text())
    assert "--mit-wire-log" in command and "--mit-q-log" in command
    assert command[-1] == str(folder / "workflow")
    rows = [json.loads(line) for line in (folder / "can_raw.jsonl").read_text().splitlines()]
    assert rows[-1]["type"] == "summary" and rows[-1]["frames"] > 0
    assert rows[-1]["reason"] == "signal_15"
    assert not (project / "stale_old_run").exists()


def test_bind_failure_prevents_foreground_control(launcher):
    project, env = launcher
    result = subprocess.run(["bash", "scripts/run_grasp_mit_diagnostic.sh", "--execute"],
                            cwd=project, env={**env, "FAKE_BIND_FAIL": "1"},
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 2
    folder, = run_dirs(project)
    assert not (folder / "fake_started_time").exists()
    assert not (folder / "can_ready.json").exists()


def test_ntp_must_be_off_before_starting_capture_or_control(launcher):
    project, env = launcher
    result = subprocess.run(["bash", "scripts/run_grasp_mit_diagnostic.sh", "--execute"],
                            cwd=project, env={**env, "FAKE_NTP": "yes"},
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 2
    assert "NTP is not confirmed off" in result.stderr
    assert not (project / "logs").exists()


def test_ctrl_c_keeps_shutdown_output_and_post_exit_passive_frames(launcher):
    project, env = launcher
    process = subprocess.Popen(["bash", "scripts/run_grasp_mit_diagnostic.sh", "--execute"],
                               cwd=project, env={**env, "FAKE_WAIT_FOR_INTERRUPT": "1"},
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               start_new_session=True)
    try:
        deadline = time.monotonic() + 10
        folder = None
        while time.monotonic() < deadline:
            folders = run_dirs(project)
            if folders and (folders[0] / "fake_started_time").exists():
                folder = folders[0]
                break
            time.sleep(0.02)
        assert folder is not None
        os.killpg(process.pid, signal.SIGINT)
        stdout, stderr = process.communicate(timeout=10)
        assert process.returncode == 130, stderr + stdout
        assert "CONTROLLED_SHUTDOWN_COMPLETE" in (folder / "terminal.log").read_text()
        stopped = float((folder / "fake_shutdown_time").read_text())
        rows = [json.loads(line) for line in (folder / "can_raw.jsonl").read_text().splitlines()]
        assert any(row["type"] == "frame" and row["received_monotonic_s"] > stopped for row in rows)
        assert rows[-1]["type"] == "summary"
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            process.communicate(timeout=5)


def test_ctrl_c_before_receiver_ready_cancels_without_starting_grasp(launcher):
    project, env = launcher
    process = subprocess.Popen(["bash", "scripts/run_grasp_mit_diagnostic.sh", "--execute"],
                               cwd=project, env={**env, "FAKE_DELAY_BIND": "1"},
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               start_new_session=True)
    try:
        deadline = time.monotonic() + 10
        folder = None
        while time.monotonic() < deadline:
            folders = run_dirs(project)
            if folders and (folders[0] / "can_recorder.log").exists():
                folder = folders[0]
                break
            time.sleep(0.01)
        assert folder is not None
        os.killpg(process.pid, signal.SIGINT)
        stdout, stderr = process.communicate(timeout=10)
        assert process.returncode == 130, stderr + stdout
        assert not (folder / "fake_started_time").exists()
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            process.communicate(timeout=5)
