"""Hardware-free checks for the fixed paired experiment."""
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import json

import numpy as np
import pytest

from genx_adapter.experiment import PROFILES, check_result
from real_nero_grasp.cli import parse_args
from real_nero_grasp.graspgenx_integration import adapter_options
from real_nero_grasp.experiment_policy import rank_views, rank_native, score_target
from real_nero_grasp.sim_view_evidence import EvidenceCandidateScore
from tools.genx_adapter_inference import validate_geometry


@pytest.mark.parametrize("extra", [
    ["--config", "config/pipeline_orbbec.yaml"],
    ["--active-view", "--active-view-strategy", "probabilistic_nbv"],
    ["--active-view", "--active-view-strategy", "sim_evidence_nbv", "--grasp-generator", "graspgenx"],
])
def test_view80_default_and_refinement_override(monkeypatch, extra):
    argv = ["main", "--phase", "grasp", "--calib-json", "unused", "--grasp-table-reference-z", "0",
            "--no-topdown-grasp", *extra]
    monkeypatch.setattr(sys, "argv", argv)
    args = parse_args()
    assert args.grasp_generator == "graspgenx" and not args.nero_grasp_refine
    assert adapter_options(args) == dict(model="View80", lambda_position=.5, lambda_rotation=.5)
    monkeypatch.setattr(sys, "argv", argv + ["--nero-grasp-refine"])
    assert parse_args().nero_grasp_refine
    monkeypatch.setattr(sys, "argv", argv + ["--nero-grasp-refine", "--no-nero-grasp-refine"])
    assert not parse_args().nero_grasp_refine
    monkeypatch.setattr(sys, "argv", argv + ["--genx-adapter-model", "E3"])
    assert adapter_options(parse_args()) == dict(model="E3", lambda_position=.75, lambda_rotation=.75)
    monkeypatch.setattr(sys, "argv", argv + ["--grasp-generator", "graspnet"])
    assert adapter_options(parse_args()) is None


def test_orbbec_defaults_leave_servo_and_raw_collection_unchanged(monkeypatch):
    argv = ["main", "--config", "config/pipeline_orbbec.yaml"]
    monkeypatch.setattr(sys, "argv", argv + ["--phase", "servo"])
    assert adapter_options(parse_args()) is None
    assert not parse_args().active_view
    monkeypatch.setattr(sys, "argv", argv + ["--phase", "grasp", "--grasp-generator", "graspgenx",
                                            "--graspgenx-table-only", "--no-topdown-grasp"])
    assert adapter_options(parse_args()) is None
    assert not parse_args().active_view


@pytest.mark.parametrize("extra, active, strategy", [
    ([], True, "probabilistic_nbv"),
    (["--active-view"], True, "probabilistic_nbv"),
    (["--no-active-view"], False, "legacy"),
    (["--active-view-strategy", "legacy"], True, "legacy"),
    (["--active-view-strategy", "sim_evidence_nbv"], True, "sim_evidence_nbv"),
])
def test_orbbec_grasp_experiment_defaults(monkeypatch, extra, active, strategy):
    monkeypatch.setattr(sys, "argv", ["main", "--config", "config/pipeline_orbbec.yaml",
                                      "--phase", "grasp", *extra])
    args = parse_args()
    assert args.active_view is active and args.active_view_strategy == strategy
    assert args.grasp_generator == "graspgenx" and args.genx_adapter_model == "View80"
    assert not args.nero_grasp_refine and args.grasp_target_valid_plans == 1
    assert not args.execute and args.save_active_raw_views and args.active_path_guard


@pytest.mark.parametrize("model", PROFILES)
def test_fixed_cli(monkeypatch, model):
    argv = ["main", "--phase", "grasp", "--grasp-generator", "graspgenx",
            "--calib-json", "unused", "--config", "config/pipeline_orbbec.yaml",
            "--active-view", "--active-view-strategy", "sim_evidence_nbv", "--genx-adapter-model", model]
    monkeypatch.setattr(sys, "argv", argv)
    args = parse_args()
    assert not args.execute and not args.experiment_vlm
    strength = PROFILES[model].strength
    assert adapter_options(args) == dict(model=model, lambda_position=strength, lambda_rotation=strength)
    monkeypatch.setattr(sys, "argv", argv + ["--genx-adapter-lambda-position", "1"])
    with pytest.raises(SystemExit):
        parse_args()


def test_strict_checkpoint_and_no_training_data(tmp_path):
    from genx_adapter.replay_model import load_view80
    net, meta = load_view80(Path('genx_adapter/weights/view80/e80.pt'))
    assert set(meta) == {'features','epoch','genx'}
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    path = tmp_path / 'invalid.pt'
    path.write_bytes(b'wrong')
    with pytest.raises(ValueError, match="SHA-256"):
        load_view80(path)


def test_stale_result_rejected():
    with pytest.raises(ValueError):
        check_result('View80', dict(model='Ours'))
    info = dict(model='B1Protected', checkpoint_sha256=None, lambda_position=0., lambda_rotation=0.,
                applied_steps=40, guided_steps=24, residual_steps=0, passes=[
                    dict(timesteps=list(range(19,-1,-1)), residual_timesteps=[], j15_timesteps=list(range(16,4,-1)),
                         table_projection=[dict(step=t) for t in range(4,-1,-1)]) for _ in range(2)])
    check_result('B1Protected', info)
    info['passes'][1]['table_projection'].pop()
    with pytest.raises(ValueError, match="schedule"):
        check_result('B1Protected', info)


def test_projection_inputs():
    req = dict(physical_table_plane_base=[0.,0.,1.,0.], table_margin=.005, pregrasp_offset=.08)
    validate_geometry(req)
    validate_geometry(dict(req, pregrasp_offset=0., grasp_reverse_pregrasp_search=True))
    for bad in [dict(table_margin=0.),dict(pregrasp_offset=0.),dict(physical_table_plane_base=[0,0,-1,0])]:
        with pytest.raises(ValueError):
            validate_geometry(dict(req, **bad))


def test_native_pose_rank_and_clear_sweep(monkeypatch):
    from real_nero_grasp import graspgenx_integration
    jaw = np.diag([1.,-1.,-1.,1.])
    obj = np.array([[s*.02,0.,-.11] for s in (-1,1) for _ in range(8)])
    plane = [0.,0.,1.,.2]
    assert score_target(obj,plane,jaw,1.) == pytest.approx(1.)
    rows = [dict(index=0,score=.95,pose_camera=np.eye(4)),dict(index=1,score=.85,pose_camera=jaw)]
    rank_native(rows,obj,plane,np.eye(4),None,None,None)
    assert [r['index'] for r in rows] == [1,0]
    monkeypatch.setattr(graspgenx_integration,'open_gripper_vertices_tcp',lambda args:np.array([[0.,0.,.02]]))
    rank_native(rows,obj,plane,np.eye(4),np.array([[0.,0.,.02]]),np.eye(4),SimpleNamespace(pregrasp_offset=.08))
    assert [r['experiment_sweep_risk'] for r in rows] == [False, True]
    assert rows[1]['score'] == .95


def test_unreachable_poses_do_not_drive_views(monkeypatch):
    from real_nero_grasp import perception_evidence as ev
    candidates = [SimpleNamespace(candidate_id=i, T_base_cam=np.eye(4), joints_rad=np.ones(7)*i) for i in (1,2)]
    ranking = [EvidenceCandidateScore(i,0.,0.,1.,gain,None) for i,gain in ((1,1.),(2,.5))]
    rows = [SimpleNamespace(candidate_index=i, T_base_tcp=np.eye(4),score=.9) for i in (0,1)]
    snapshot = SimpleNamespace(ready=True, reason='ok', raw_count=2, filtered_count=2, selected=rows)
    monkeypatch.setattr(ev,'contact_evidence',lambda *a:dict(target_points=[[0]*3],target_normals=[[1]*3],target_weights=[1]))
    gains = iter([.1,1.])
    monkeypatch.setattr(ev,'visible_validation_gain',lambda *a,**kw:next(gains))
    args = (ranking,candidates,snapshot,np.zeros((1,3)),np.zeros((0,3)),[SimpleNamespace(intrinsics={})],np.zeros(7))
    ranked,detail = rank_views(*args,lambda row,q:row.candidate_index==1)
    assert detail['selected']==[1] and ranked[0].candidate_id==2
    assert rank_views(*args,lambda row,q:False)[0] == ranking
    snapshot.ready=False
    snapshot.reason='inference_failed'
    with pytest.raises(RuntimeError):
        rank_views(*args,lambda row,q:True)


def test_e3_retains_real_view_selection_without_experiment_probes(tmp_path, monkeypatch):
    from test_probabilistic_nbv_selector import _setup, _run, selector, load_candidate_pool

    pool = load_candidate_pool(selector.DEFAULT_CONFIG, for_selection=True)
    case = _setup(tmp_path, monkeypatch, replace(pool, protected_size_xyz_m=None, map_size_xyz_m=None))
    case.args.active_view_strategy = "sim_evidence_nbv"
    case.args.genx_adapter_model = "E3"
    case.args.grasp_required_view_count = 3
    result = _run(case, route=True)
    assert result.restore_ok and result.kept_view_count == 3
    assert result.probabilistic_nbv_four_state_sdf is None
    case.potential.assert_not_called()
    case.hooks.nbv_grasp_ready.assert_not_called()
    audit, = tmp_path.glob("sim_evidence_nbv_*/audit.json")
    rounds = json.loads(audit.read_text())["rounds"]
    assert all("candidate_evidence" not in r and r["genx_calls"] == 0 for r in rounds)


@pytest.mark.parametrize("minimum", [2, 3])
def test_experiment_selector_adaptive_with_live_pool(tmp_path, monkeypatch, minimum):
    from test_probabilistic_nbv_selector import _setup, _run, selector, load_candidate_pool
    from real_nero_grasp import experiment_policy
    # Mock scenes use synthetic motion checks. Calibration and angles come from the active 85-view pool.
    pool = load_candidate_pool(selector.DEFAULT_CONFIG, for_selection=True)
    assert len(pool.candidates)==85
    case = _setup(tmp_path, monkeypatch, replace(pool, protected_size_xyz_m=None, map_size_xyz_m=None))
    case.args.active_view_strategy = 'sim_evidence_nbv'
    case.args.genx_adapter_model = 'View80'
    case.args.grasp_required_view_count = minimum
    monkeypatch.setattr(experiment_policy,'endpoint_screen',lambda arm,args:lambda row,q:True)
    result = _run(case,route=True)
    assert result.kept_view_count == minimum and case.potential.call_count == 2
    audit, = tmp_path.glob('sim_evidence_nbv_*/audit.json')
    rounds = json.loads(audit.read_text())['rounds']
    assert result.restore_ok
    if minimum == 3:
        assert rounds[-1]['grasp_preflight'] == 'delegated_to_workflow'
        case.hooks.nbv_grasp_ready.assert_not_called()
    else:
        probe_args = case.hooks.nbv_grasp_ready.call_args.args[1]
        assert probe_args._probabilistic_nbv_four_state_sdf.voxel_size_m == pytest.approx(.005)
    assert all(r['candidate_evidence']['reason']=='no_inference_candidates' for r in rounds[:2])
    assert all(r['genx_calls']==1 for r in rounds[:2])
    assert len(case.starts) == minimum - 1


@pytest.mark.parametrize("env, extra, expected", [
    (None, [], 1),
    ("3", [], 3),
    ("3", ["--grasp-target-valid-plans", "1"], 1),
])
def test_safe_launcher_valid_plan_target(tmp_path, monkeypatch, env, extra, expected):
    from test_genx_manual_collection import launcher_arguments

    if env is None:
        monkeypatch.delenv("GRASP_TARGET_VALID_PLANS", raising=False)
    else:
        monkeypatch.setenv("GRASP_TARGET_VALID_PLANS", env)
    args = launcher_arguments(tmp_path, monkeypatch, "--profile", "orbbec-multi",
                              "--phase", "grasp", "--calib-json", "unused",
                              *extra, script="run_grasp_safe.sh")
    assert args.grasp_target_valid_plans == expected
    assert args.active_view and args.active_view_strategy == "probabilistic_nbv"
    assert args.genx_adapter_model == "View80" and not args.nero_grasp_refine
    assert args.grasp_motion_path_guard and not args.execute


@pytest.mark.parametrize("name", PROFILES)
def test_experiment_args_can_be_parsed_in_grasp_mode(monkeypatch, name):
    import subprocess
    flags = subprocess.check_output(
        ["bash", "scripts/view80_flags.sh", name, "101"], text=True).splitlines()
    monkeypatch.setattr(sys, "argv", ["main", "--phase", "grasp", "--calib-json", "unused",
                        "--config", "config/pipeline_orbbec.yaml", "--grasp-required-view-count", "3",
                        "--grasp-reverse-pregrasp-search", "--graspgenx-contact-advance", "auto", *flags])
    args = parse_args()
    assert args.graspgenx_table_first
    assert args.grasp_target_valid_plans == 1
    assert args.nero_grasp_refine == (name != "View80")
    assert args.graspgenx_num_grasps == args.graspgenx_topk_per_pass == 32
    assert not args.execute and not args.experiment_vlm
    assert args.genx_adapter_model == name and args.graspgenx_seed == 101
    assert args.grasp_motion_path_guard and args.active_path_guard and args.motion_runtime_collision_guard
    assert args.active_view_strategy == ("probabilistic_nbv" if name == "View80" else "sim_evidence_nbv")
    assert args.grasp_required_view_count == 3
