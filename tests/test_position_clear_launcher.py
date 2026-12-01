"""Only stub SDK imports and a fake foreground program, never hardware."""
import json
import os
from pathlib import Path
import shutil
import signal
import shlex
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENTRY = 'artifacts/position_clear_20261117/run_multiview_movej_clear.sh'


@pytest.fixture
def launcher(tmp_path):
    project = tmp_path/'project'
    entry = project/ENTRY
    entry.parent.mkdir(parents=True)
    shutil.copyfile(ROOT/ENTRY, entry)
    conda = tmp_path/'conda'
    (conda/'bin').mkdir(parents=True)
    (conda/'bin/python').symlink_to(sys.executable)
    modules = tmp_path/'modules'
    modules.mkdir()
    (modules/'pyAgxArm.py').write_text('# No robot API exists in this fixture.\n')
    scripts = project/'scripts'
    scripts.mkdir()
    (scripts/'run_grasp_safe.sh').write_text('''#!/bin/bash
exec "$CONDA_PREFIX/bin/python" -u - "$@" <<'PY'
import json,os,signal,sys,time
from pathlib import Path
folder=Path(os.environ['POSITION_CLEAR_RUN_DIR'])
(folder/'fake_control_started').write_text(json.dumps(sys.argv[1:]))
def stop(*unused):
    print('FAKE_CONTROLLED_SHUTDOWN_COMPLETE',flush=True)
    raise SystemExit(130)
signal.signal(signal.SIGINT,stop)
print('FAKE_CONTROL_STARTED',flush=True)
if os.environ.get('FAKE_WAIT_FOR_INTERRUPT'):
    while True:time.sleep(.01)
raise SystemExit(23)
PY
''')
    env = {**os.environ, 'CONDA_PREFIX': str(conda), 'PYTHONPATH': str(modules),
           'POSITION_CLEAR_RUN_DIR': '/stale/does/not/exist'}
    return project, env, modules


def run_dirs(project):
    return list((project/'logs/position_clear_multiview').glob('run_*'))


def test_plan_creates_no_directory_or_sdk_process(launcher):
    project, env, modules = launcher
    (modules/'pyAgxArm.py').write_text("raise AssertionError('plan must not import SDK')\n")
    r = subprocess.run(['bash', ENTRY, '--plan'], cwd=project, env=env,
                       capture_output=True, text=True, timeout=10)
    assert r.returncode == 0
    assert '--trajectory-executor move_j' in r.stdout
    assert '--enable-clear-obstacle' in r.stdout
    assert not (project/'logs').exists()


@pytest.mark.parametrize('table_env,generator,explicit_inset,expected_inset,guided', [
    ('0', 'graspgenx', None, 0.0, False),
    ('.123', 'graspgenx', None, 0.0, False),
    ('0', 'graspnet', None, 0.010, False),
    ('0', 'graspgenx', '0.010', 0.010, False),
    ('0', 'graspgenx', None, 0.0, True),
])
def test_actual_safe_wrapper_table_and_contact_defaults(tmp_path,monkeypatch,table_env,generator,explicit_inset,expected_inset,guided):
    # Walk the real plan and both real shell wrappers, replacing only the final
    # Python executable. main.py and all SDK/control code are never executed.
    plan=subprocess.run(['bash',ENTRY,'--plan'],cwd=ROOT,capture_output=True,text=True,check=True)
    command=shlex.split(plan.stdout.splitlines()[1])
    arguments=command[command.index('scripts/run_grasp_safe.sh')+1:]
    arguments.extend(['--grasp-generator', generator])
    if generator == 'graspnet':
        arguments.extend(['--graspgenx-contact-advance', '0'])
    if explicit_inset is not None:
        arguments.extend(['--grasp-physical-min-contact-inset', explicit_inset])
    if guided:
        arguments.extend(['--occlusion-guided-grasp', '--grasp-required-view-count', '0'])
    conda=tmp_path/'conda';(conda/'bin').mkdir(parents=True)
    captured=tmp_path/'args.txt'
    fake=conda/'bin/python'
    fake.write_text('#!/bin/sh\nprintf \'%s\\n\' "$@" > "$TABLE_TEST_ARGS"\n');fake.chmod(0o755)
    env={**os.environ,'CONDA_PREFIX':str(conda),'TABLE_TEST_ARGS':str(captured),
         'TABLE_Z':table_env,'MPLCONFIGDIR':str(tmp_path/'mpl'),'YOLO_CONFIG_DIR':str(tmp_path/'yolo')}
    env.pop('GRASP_PHYSICAL_MIN_CONTACT_INSET', None)
    subprocess.run(['bash','scripts/run_grasp_safe.sh',*arguments],cwd=ROOT,env=env,check=True)
    forwarded=captured.read_text().splitlines()
    assert forwarded[0]=='main.py'
    monkeypatch.chdir(ROOT);monkeypatch.setattr(sys,'argv',forwarded)
    from real_nero_grasp.cli import parse_args
    config=parse_args()
    assert config.grasp_table_reference_z==config.table_z==-.008
    assert config.table_workspace_crop and config.trajectory_executor=='move_j'
    assert config.grasp_physical_min_contact_inset == expected_inset
    assert config.grasp_motion_path_guard and config.motion_runtime_collision_guard
    if guided:
        assert config.occlusion_guided_grasp and config.grasp_required_view_count == 0
        assert config.yolo_conf == 0.25 and config.amodal_conf == 0.15
        assert config.clear_amodal_occlusion_threshold == 0.25
        assert config.clear_largest_fallback_occlusion == 0.70
        assert config.clear_largest_visible_fallback and config.active_strict_target_identity
        assert config.active_side_max_capture_attempts == 2 and not config.grasp_validation_mode


def test_default_run_creates_fresh_logs_before_control(launcher):
    project, env, _ = launcher
    r = subprocess.run(['bash', ENTRY], cwd=project, env=env,
                       capture_output=True, text=True, timeout=10)
    assert r.returncode == 23, r.stdout+r.stderr
    folder, = run_dirs(project)
    assert (folder/'workflow').is_dir()
    assert (folder/'terminal.log').read_text().count('FAKE_CONTROL_STARTED') == 1
    assert (folder/'exit_code.txt').read_text().strip() == '23'
    assert (folder/'tee_exit_code.txt').read_text().strip() == '0'
    argv = json.loads((folder/'fake_control_started').read_text())
    assert argv[argv.index('--save-dir')+1] == str(folder/'workflow')
    assert argv[argv.index('--trajectory-executor')+1] == 'move_j'


def test_sdk_import_error_is_logged_without_starting_control(launcher):
    project, env, modules = launcher
    (modules/'pyAgxArm.py').write_text('低速反馈通用解码：无引号\n')
    r = subprocess.run(['bash', ENTRY], cwd=project, env=env,
                       capture_output=True, text=True, timeout=10)
    assert r.returncode == 1
    folder, = run_dirs(project)
    assert not (folder/'fake_control_started').exists()
    assert 'SyntaxError' in (folder/'terminal.log').read_text()
    assert 'grasp was not started' in (folder/'terminal.log').read_text()


def test_missing_explicit_directory_is_created(launcher):
    project, env, _ = launcher
    destination = project/'previously-missing/workflow'
    r = subprocess.run(['bash', ENTRY, '--save-dir', str(destination)], cwd=project,
                       env=env, capture_output=True, text=True, timeout=10)
    assert r.returncode == 23, r.stdout+r.stderr
    assert (destination/'terminal.log').is_file()
    assert (destination/'fake_control_started').is_file()


def test_existing_terminal_log_is_never_overwritten(launcher):
    project, env, _ = launcher
    destination = project/'existing'
    destination.mkdir()
    (destination/'terminal.log').write_text('KEEP ORIGINAL\n')
    r = subprocess.run(['bash', ENTRY, '--save-dir', str(destination)], cwd=project,
                       env=env, capture_output=True, text=True, timeout=10)
    assert r.returncode == 2
    assert (destination/'terminal.log').read_text() == 'KEEP ORIGINAL\n'
    assert not (destination/'fake_control_started').exists()


def test_ctrl_c_retains_foreground_cleanup_and_exit_code(launcher):
    project, env, _ = launcher
    proc = subprocess.Popen(['bash', ENTRY], cwd=project,
                            env={**env, 'FAKE_WAIT_FOR_INTERRUPT': '1'},
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, start_new_session=True)
    try:
        deadline = time.monotonic()+10
        folder = None
        while time.monotonic() < deadline:
            for candidate in run_dirs(project):
                if (candidate/'fake_control_started').exists():
                    folder = candidate
                    break
            if folder is not None:break
            time.sleep(.01)
        assert folder is not None
        os.killpg(proc.pid, signal.SIGINT)
        stdout, stderr = proc.communicate(timeout=10)
        assert proc.returncode == 130, stdout+stderr
        assert 'FAKE_CONTROLLED_SHUTDOWN_COMPLETE' in (folder/'terminal.log').read_text()
        assert (folder/'exit_code.txt').read_text().strip() == '130'
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.communicate(timeout=5)
