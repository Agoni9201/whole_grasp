"""Preload lifecycle and fresh-feedback handshake without GPU or device access."""

import io
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from real_nero_grasp.genx_preload import start_graspgenx_preload, close_graspgenx_preload
from real_nero_grasp.graspgenx_integration import generate_graspgenx_candidates


FAKE_WORKER = r'''
import json,sys,time
from pathlib import Path
ready=Path(sys.argv[1])
ready.write_text(json.dumps(dict(startup_seconds=.01,model_load_seconds=.01)))
print('model loaded once',flush=True)
message=sys.stdin.readline()
if not message: sys.exit(0)
request=json.loads(Path(json.loads(message)['request_json']).read_text())
if request.get('test_fail'): raise RuntimeError('inference failed')
time.sleep(request.get('test_sleep',0))
if 'training_ready_path' in request:
    Path(request['training_ready_path']).touch()
    while not Path(request['training_release_path']).exists(): time.sleep(.005)
pose=[[1.,0,0,0],[0,1.,0,0],[0,0,1.,.3],[0,0,0,1.]]
result=dict(source='GraspGenX diffusion, nero_2f_100',
    candidates=[dict(index=0,pose_camera=pose,score=.8,table_safe=True,minimum_table_clearance_m=.1)])
Path(request['output_json']).write_text(json.dumps(result))
print('fresh inference completed',flush=True)
'''


@pytest.fixture
def args(tmp_path, monkeypatch):
    def launch(_args, *flags):
        if '--preload' not in flags:
            return [sys.executable, '-c', "raise RuntimeError('unexpected cold launch')"], None
        ready=flags[flags.index('--preload-ready')+1]
        return [sys.executable, '-u', '-c', FAKE_WORKER, ready], None
    monkeypatch.setattr('real_nero_grasp.graspgenx_integration.graspgenx_worker_launch', launch)
    value = SimpleNamespace(save_dir=str(tmp_path), graspgenx_seed=42, grasp_generator='graspgenx',
        graspgenx_preload=True, gripper_open_width=.100, gripper_hardware_max_width=.100)
    yield value
    close_graspgenx_preload(value)


def request_file(tmp_path, **extra):
    path=tmp_path/'request.json'
    path.write_text(json.dumps(dict(gripper_name='nero_2f_100', seed=42,
                                   output_json=str(tmp_path/'candidates.json'), **extra)))
    return path


def wait_ready(worker):
    deadline=time.monotonic()+3
    while not worker.ready_path.exists():
        assert worker.process.poll() is None
        assert time.monotonic()<deadline
        time.sleep(.005)


def test_start_overlaps_observation_and_does_not_capture_scene(args, tmp_path):
    worker=start_graspgenx_preload(args)
    assert start_graspgenx_preload(args) is worker
    wait_ready(worker)
    assert not (tmp_path/'candidates.json').exists()
    assert worker.process.poll() is None
    log=io.StringIO()
    worker.run(request_file(tmp_path), timeout=3, log=log)
    assert json.loads((tmp_path/'candidates.json').read_text())['candidates']
    assert worker.process.poll()==0 and worker.process.stdin.closed
    assert log.getvalue().count('model loaded once')==1
    assert 'fresh inference completed' in log.getvalue()
    with pytest.raises(RuntimeError,match='already consumed'):
        worker.run(tmp_path/'request.json', timeout=3, log=log)


def test_preloaded_request_still_samples_fresh_generation_feedback(args,tmp_path):
    worker=start_graspgenx_preload(args);wait_ready(worker)
    ready,release=tmp_path/'generation_ready.json',tmp_path/'generation_state.json'
    reads=[]
    def feedback(event):
        assert event=='worker_ready_before_generation' and ready.exists()
        reads.append(event)
        return dict(value_rad=[.1]*7,status='available')
    scene=SimpleNamespace(meta={},read_q=feedback)
    assert not reads
    worker.run(request_file(tmp_path,training_ready_path=str(ready),training_release_path=str(release)),
               timeout=3,log=io.StringIO(),scene=scene)
    assert len(reads)==1
    assert scene.meta['q_generation_start']['value_rad']==[.1]*7
    assert json.loads(release.read_text())['acknowledged']


def test_unused_worker_is_closed_on_capture_failure_or_cancel(args):
    worker=start_graspgenx_preload(args);wait_ready(worker)
    close_graspgenx_preload(args)
    assert worker.process.poll()==0
    assert not worker.used


def test_global_cleanup_closes_unconsumed_worker(args):
    worker=start_graspgenx_preload(args);wait_ready(worker)
    close_graspgenx_preload()
    assert worker.process.poll()==0 and worker.process.stdin.closed


@pytest.mark.parametrize('case',['failure','timeout','seed_mismatch'])
def test_worker_failure_timeout_and_mismatch_leave_no_child(args,tmp_path,case):
    worker=start_graspgenx_preload(args);wait_ready(worker)
    extra={'test_fail':True} if case=='failure' else {'test_sleep':5} if case=='timeout' else {}
    path=request_file(tmp_path,**extra)
    if case=='seed_mismatch':
        data=json.loads(path.read_text());data['seed']=99;path.write_text(json.dumps(data))
    expected={'failure':subprocess.CalledProcessError,'timeout':subprocess.TimeoutExpired,
              'seed_mismatch':RuntimeError}[case]
    log=io.StringIO()
    with pytest.raises(expected):worker.run(path,timeout=.05 if case=='timeout' else 3,log=log)
    assert worker.process.poll() is not None
    if case=='failure':assert 'inference failed' in log.getvalue()


def test_preload_can_be_disabled_and_non_genx_does_not_start(args):
    args.graspgenx_preload=False
    assert start_graspgenx_preload(args) is None
    args.graspgenx_preload=True;args.grasp_generator='graspnet'
    assert start_graspgenx_preload(args) is None


def test_candidate_generation_consumes_preloaded_worker(args,tmp_path,monkeypatch):
    from real_nero_grasp.cli import parse_args
    monkeypatch.setattr(sys,'argv',['main','--phase','grasp','--grasp-generator','graspgenx',
        '--calib-json','/tmp/fake_calibration.json'])
    config=parse_args();config.save_dir=str(tmp_path);config.table_z=0.
    try:
        worker=start_graspgenx_preload(config);wait_ready(worker)
        cloud=SimpleNamespace(points=np.tile([.01,.02,.3],(200,1)))
        _,rows=generate_graspgenx_candidates(cloud,np.eye(4),config,tmp_path)
        assert len(rows)==1 and rows[0]['generator']=='graspgenx'
        assert worker.used and worker.process.poll()==0
        assert 'fresh inference completed' in (tmp_path/'graspgenx/worker.log').read_text()
    finally:
        close_graspgenx_preload(config)


def test_persistent_requests_refresh_state_and_isolate_logs(args, tmp_path, monkeypatch):
    script = r"""
import json, sys, time, os
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps(dict(persistent=True, startup_seconds=1)))
for index, line in enumerate(sys.stdin, 1):
    msg = json.loads(line)
    request = json.loads(Path(msg['request_json']).read_text())
    Path(request['training_ready_path']).touch()
    release = Path(request['training_release_path'])
    while not release.exists():
        time.sleep(.005)
    print('fresh-request', index, flush=True)
    Path(request['output_json']).write_text(json.dumps([os.getpid(), json.loads(release.read_text())]))
    done = Path(msg['done'])
    tmp = done.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(index=index)))
    tmp.replace(done)
"""
    def launch(_args, *flags):
        ready = flags[flags.index('--preload-ready') + 1]
        assert '--persistent' in flags
        return [sys.executable, '-u', '-c', script, ready], None

    monkeypatch.setattr('real_nero_grasp.graspgenx_integration.graspgenx_worker_launch', launch)
    worker = start_graspgenx_preload(args)
    for i in (1, 2, 3):
        folder = tmp_path / str(i)
        folder.mkdir()
        req = request_file(folder, training_ready_path=str(folder/'ready'),
                           training_release_path=str(folder/'release'))
        log = io.StringIO()
        timing = worker.run(req, timeout=3, log=log, adapter_context=lambda: (
            dict(value_rad=[i]*7), np.full((10, 3), i)))
        pid, state = json.loads((folder/'candidates.json').read_text())
        assert worker.process.poll() is None and pid == worker.process.pid
        assert state['q_generation_start']['value_rad'] == [i]*7
        assert np.all(np.load(state['environment_base_path']) == i)
        assert log.getvalue().strip() == f'fresh-request {i}'
        assert timing['startup_seconds'] == (1 if i == 1 else 0)
    assert worker.requests == 3
    close_graspgenx_preload(args)
    assert worker.process.poll() == 0
