"""Offline only: fake feedback and worker, no camera/CAN/model inference."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np
import pytest

from real_nero_grasp.cli import parse_args
from real_nero_grasp.experiment_log import initialize_experiment_log, finalize_experiment_log
from real_nero_grasp.genx_training_log import (
    TrainingRun, Scene, emit, pose_from_row, run_worker_with_state, validation,
    all_raw_candidates, annotate_physical_result,
    plain,
)
from real_nero_grasp.graspgenx_integration import canonical_to_tcp
from real_nero_grasp.types import GraspAttemptResult, GraspAttemptStatus
from tools.verify_genx_training_data import verify_scene


def arguments(*flags):
    with mock.patch.object(sys, "argv", ["test", "--config", "config/pipeline.yaml",
        "--phase", "grasp", "--grasp-generator", "graspgenx", *flags]):
        args = parse_args()
    args.table_z = 0.
    return args


def scene_fixture(tmp_path, count=2):
    args = arguments("--genx-training-log-mode", "compact")
    arm = NS(get_joint_angles=lambda: np.arange(7) * .1)
    scene = Scene(tmp_path / "scene_0001", args, arm, "target")
    args._genx_training_scene = scene
    scene.planning_started()
    camera = np.eye(4); camera[:3, 3] = [.4, .1, .5]
    scene.configure(camera, dict(gripper_name="nero_2f_100", opening_m=.1, table_z=0.,
        table_margin=.005, pregrasp_offset=.06, seed=42), canonical_to_tcp(args))
    scene.meta["q_generation_start"] = scene.read_q("test_generation")
    points = np.random.default_rng(42).normal(0, .01, (900, 3)).astype(np.float32)
    object_file = tmp_path / "model.npy"; np.save(object_file, points)
    payload = dict(training_metadata=dict(model_input_origin_camera_m=[.1, .2, .3],
        same_input_all_passes=True, generation_started_monotonic=0.,
        release="offline synthetic fixture, no model inference", checkpoints={},
        grasp_repr="r3_6d", kappa=10., effective_schedulers={}, inference_steps=100), candidates=[])
    for i in reversed(range(count)):
        pose = np.eye(4); pose[:3, 3] = [.1 + i*.01, .2, .03]
        payload["candidates"].append(dict(index=i+10, pose_camera=pose.tolist(), score=.9,
            table_safe=True, minimum_table_clearance_m=.01))
    scene.generated(payload, object_file)
    environment = np.random.default_rng(21).normal(0, .2, (28000, 3)).astype(np.float32)
    scene.environment(NS(environment_base=environment, map_id="actual", generation=2, environment_map=None))
    return args, scene, payload, points, environment


def row_for(args, scene, payload, slot=0, advance=.007):
    candidate = payload["candidates"][slot]
    tcp = np.asarray(candidate["pose_camera"]) @ canonical_to_tcp(args)
    grasp = NS(nero_tcp_pose_camera=tcp, nero_tcp_contact_advance=advance,
        nero_execution_advance_m=advance, width=.1, height=.02, depth=0., score=.9,
        translation=tcp[:3, 3], rotation_matrix=tcp[:3, :3])
    return dict(idx=slot, generator="graspgenx", generator_index=candidate["index"], grasp=grasp,
        physical_aperture_ok=True, workflow_preflight_ok=False,
        workflow_preflight_reason="not eligible for complete preflight")


def test_compact_scene_preserves_exact_input_frames_and_original_to_many(tmp_path):
    args, scene, payload, points, environment = scene_fixture(tmp_path)
    original = copy.deepcopy(scene.raw)
    row = row_for(args, scene, payload)
    row.update(_training_path_status="fail", workflow_preflight_reason="IK branches rejected")
    first = scene.route(row, "tilt15")
    row["grasp"].nero_execution_advance_m = .011
    row.update(workflow_preflight_ok=True, workflow_preflight_reason="passed")
    second = scene.route(row, "vertical")
    scene.select(row)
    scene.execution("start")
    scene.execution("closed", {"contact_confirmed": True})
    scene.execution("stability", {"stable": True})
    scene.flush()
    assert first["candidate_id"] == second["candidate_id"]
    assert first["variant_id"] != second["variant_id"]
    assert first["pose_base_asset"] != second["pose_base_asset"]
    for before, after in zip(original, scene.raw):
        assert before["pose_base_asset"] == after["pose_base_asset"]
        assert before["genx_score"] == after["genx_score"]
    np.testing.assert_array_equal(np.load(scene.path / "environment_points.npy"), environment)
    expected = scene.camera.copy(); expected[:3, 3] += scene.camera[:3, :3] @ [.1, .2, .3]
    restored = (points.astype(float) @ expected[:3, :3].T + expected[:3, 3]).astype(np.float32)
    np.testing.assert_array_equal(np.load(scene.path / "object_points.npy"), restored)
    np.testing.assert_allclose(scene.meta["T_base_genx_centered_camera"], expected)
    np.testing.assert_array_equal(scene.meta["T_base_object_points"], np.eye(4))
    assert scene.meta["object_points"]["frame"] == 'base_link'
    # Both poses are base->ASSET, not a TCP pose quietly mixed into the pair.
    expected_contact = scene.camera @ (np.asarray(payload['candidates'][0]['pose_camera']) @ scene.asset_tcp)
    expected_contact[:3, 3] += expected_contact[:3, 0] * .011
    np.testing.assert_allclose(np.asarray(second["pose_base_asset"]) @ scene.asset_tcp,
                               expected_contact, atol=1e-9)
    result = verify_scene(scene.path)
    assert result["raw_candidates"] == 2 and result["refined_planning_pass"] == 1
    assert result["executed"] == 1 and result["physical_success"] == 0 and result["physical_unknown"] == 1
    assert result["training_complete"]
    assert 0.3 <= result["MiB"] <= 1.0


def test_object_cloud_restores_center_and_camera_rotation_into_base(tmp_path):
    args, old, payload, *_ = scene_fixture(tmp_path)
    camera = np.array([[0., -1., 0., .4], [1., 0., 0., -.2],
                       [0., 0., 1., .5], [0., 0., 0., 1.]])
    scene = Scene(tmp_path / 'rotated_scene', args, old.arm, 'target')
    scene.set_camera(camera)
    centered = np.tile([[.01, .02, .03], [-.01, -.02, -.03]], (75, 1)).astype(np.float32)
    source = tmp_path / 'exact_model_input.npy'
    np.save(source, centered)
    source_bytes = source.read_bytes()
    scene.generated(payload, source)
    stored = np.load(scene.path / 'object_points.npy')
    # Camera origin [.1,.2,.3] rotates to [-.2,.1,.3], then adds base translation.
    np.testing.assert_allclose(stored.mean(axis=0), [.2, -.1, .8], atol=1e-6)
    np.testing.assert_allclose(stored[0], [.18, -.09, .83], atol=1e-7)
    np.testing.assert_allclose(stored[1], [.22, -.11, .77], atol=1e-7)
    assert stored.dtype == np.float32 and stored.shape == centered.shape
    # No second centered cloud, no modification of model inputs or candidates.
    assert len(list(scene.path.iterdir())) == 5
    assert source.read_bytes() == source_bytes
    np.testing.assert_allclose(scene.raw[0]['pose_base_asset'], camera @ payload['candidates'][0]['pose_camera'])
    assert verify_scene(scene.path)['object_points_frame'] == 'base_link'


def test_verify_registered_model_frame_before_centering(tmp_path):
    args, old, payload, *_ = scene_fixture(tmp_path)
    scene = Scene(tmp_path / 'registered', args, old.arm, 'target')
    scene.set_camera(old.camera)
    payload = copy.deepcopy(payload)
    payload['training_metadata']['T_camera_model_frame'] = [
        [0., -1., 0., .01], [1., 0., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]]
    source = tmp_path / 'registered.npy'
    np.save(source, np.zeros((150, 3), dtype=np.float32))
    scene.generated(payload, source)
    np.testing.assert_allclose(np.load(scene.path / 'object_points.npy')[0], [.21, .2, .8], atol=1e-6)
    verify_scene(scene.path)
    scene.meta['T_base_genx_centered_camera'][0][3] += .01
    scene.flush()
    with pytest.raises(AssertionError, match='Not equal'):
        verify_scene(scene.path)


@pytest.mark.parametrize('origin', [[.1, .2], [float('nan'), 0, 0]])
def test_missing_or_invalid_origin_cannot_silently_put_object_at_zero(tmp_path, origin):
    args, old, payload, *_ = scene_fixture(tmp_path)
    scene = Scene(tmp_path / 'invalid_origin', args, old.arm, 'target')
    scene.set_camera(old.camera)
    payload = copy.deepcopy(payload)
    payload['training_metadata']['model_input_origin_camera_m'] = origin
    with pytest.raises(ValueError, match='origin'):
        scene.generated(payload, tmp_path / 'model.npy')
    assert not scene.meta['object_points']['available']


def test_old_centered_scene_still_verified_without_reinterpreting_its_frame(tmp_path):
    from real_nero_grasp.genx_training_log import persist_scene
    args, scene, payload, centered, *_ = scene_fixture(tmp_path)
    # Reconstruct the previous schema's storage convention in a temporary fixture.
    scene.meta['schema_version'] = 2
    scene.meta['T_base_object_points'] = scene.meta.pop('T_base_genx_centered_camera')
    scene.meta['object_points'].update(frame='genx_centered_camera',
        sha256=hashlib.sha256(centered.tobytes()).hexdigest())
    np.save(scene.path / 'object_points.npy', centered)
    persist_scene(scene.path, scene.meta, scene.raw, scene.refined)
    before = (scene.path / 'object_points.npy').read_bytes()
    assert verify_scene(scene.path)['object_points_frame'] == 'genx_centered_camera'
    assert (scene.path / 'object_points.npy').read_bytes() == before


@pytest.mark.parametrize("row,status", [
    ({"workflow_preflight_ok": False}, "not_validated"),
    ({"workflow_preflight_ok": False, "workflow_preflight_reason": "not preflighted due to planning budget"}, "timeout_or_budget"),
    ({"workflow_preflight_ok": False, "_training_path_status": "fail", "workflow_preflight_reason": "IK failed"}, "fail"),
    ({"workflow_preflight_ok": False, "_training_path_status": "fail", "workflow_preflight_reason": "planner timed out"}, "timeout_or_budget"),
    ({"workflow_preflight_ok": False, "_training_path_status": "error"}, "error"),
    ({"workflow_preflight_ok": True, "_training_path_status": "error"}, "error"),
    ({"workflow_preflight_ok": False, "_training_path_status": "pass", "workflow_preflight_reason": "requested joint hold failed"}, "fail"),
    ({"workflow_preflight_ok": True}, "pass"),
])
def test_validation_labels_do_not_turn_unchecked_into_negative(row, status):
    result = validation(row)
    assert result["validation_status"] == status
    if status != "pass":
        assert result["collision"] != "fail"  # failure text alone is insufficient evidence


def test_minimum_margin_includes_final_requested_hold():
    row = dict(workflow_preflight_ok=True,
        _workflow_motion_plan=NS(before_close=[NS(path_clearance_margin=.008)]),
        _nero_joint_hold_stages=[NS(path_clearance_margin=.003)])
    assert validation(row)['minimum_safety_margin_m'] == .003


def test_budget_and_hardware_exception_keep_raw_unchecked(tmp_path):
    args, scene, payload, *_ = scene_fixture(tmp_path)
    row = row_for(args, scene, payload)
    scene.path_started(row)
    scene.abort(RuntimeError("feedback disconnected"))
    assert scene.refined[-1]["validation_status"] == "error"
    scene.search_finished({"stopped_by_budget": True, "route_attempts": 2})
    assert all(r["validation_status"] == "not_validated" for r in scene.raw)
    assert scene.raw[0]["search_status"] == "timeout_or_budget"
    scene.flush(); verify_scene(scene.path)


def test_changing_environment_is_reported_not_silently_overwritten(tmp_path):
    args, scene, *_ = scene_fixture(tmp_path)
    original = np.load(scene.path / "environment_points.npy").copy()
    emit(args, "environment", NS(environment_base=np.zeros((7, 3)), map_id="changed", generation=3))
    scene.flush()
    np.testing.assert_array_equal(np.load(scene.path / "environment_points.npy"), original)
    assert not scene.meta["training_complete"]
    assert scene.meta["recording_errors"]


def test_no_generation_or_bad_feedback_is_missing_not_zero(tmp_path):
    scene = Scene(tmp_path / "scene_0001", NS(), NS(get_joint_angles=lambda: [1, 2]), "test")
    scene.planning_started()
    assert scene.meta["q_planning_start"]["value_rad"] is None
    assert not scene.meta["training_complete"]
    result = verify_scene(scene.path)
    assert result["object_points"] == 0 and result["physical_success"] == 0


def test_non_genx_full_logging_does_not_redirect_or_create_genx_dataset(tmp_path):
    args = NS(save_dir=str(tmp_path))
    initialize_experiment_log(args)
    assert Path(args.save_dir).parent == tmp_path
    assert not hasattr(args, "_genx_training_run")
    finalize_experiment_log(args, GraspAttemptResult(GraspAttemptStatus.PLANNED_ONLY))
    assert not list(tmp_path.rglob('scene_meta.json'))


@pytest.mark.parametrize('execute', [False, True])
def test_genx_automatically_saves_training_beside_existing_logs_without_extra_flags(tmp_path, execute):
    from real_nero_grasp.planning_process import config_snapshot
    args = arguments(*(['--execute'] if execute else []))
    args.save_dir = str(tmp_path)
    initialize_experiment_log(args)
    run_dir = Path(args.save_dir)
    run = args._genx_training_run
    assert args.genx_training_log_mode == 'full'
    assert args.genx_training_capture and config_snapshot(args)['genx_training_capture'] is True
    assert run.workspace is None and run_dir.parent == tmp_path
    (run_dir / 'rgb.png').write_bytes(b'existing test image')
    (run_dir / 'trajectory.json').write_text('{"existing":"test trajectory"}')
    scene = run.begin(args, NS(get_joint_angles=lambda: np.zeros(7)), 'target')
    finalize_experiment_log(args, GraspAttemptResult(GraspAttemptStatus.PLANNED_ONLY))
    assert (run_dir / 'rgb.png').read_bytes() == b'existing test image'
    assert (run_dir / 'trajectory.json').is_file()
    assert scene.path == run_dir / 'scene_0001'
    assert (scene.path / 'raw_grasps.json').is_file()
    assert verify_scene(scene.path)['raw_candidates'] == 0
    record = json.loads((run_dir / 'experiment_result.json').read_text())
    assert record['method']['genx_training_capture'] is True
    assert record['artifacts']['legacy_capture_retention'] == 'preserved'


def test_servo_only_does_not_start_grasp_dataset(tmp_path):
    args = NS(save_dir=str(tmp_path), grasp_generator='graspgenx', phase='servo')
    initialize_experiment_log(args)
    assert not hasattr(args, '_genx_training_run')
    finalize_experiment_log(args, terminal_status='test')


def test_compact_finalization_discards_legacy_files_but_preserves_data_on_error(tmp_path):
    args = NS(save_dir=str(tmp_path), grasp_generator="graspgenx", genx_training_log_mode="compact")
    initialize_experiment_log(args)
    run = args._genx_training_run
    scratch = Path(args.save_dir)
    (scratch / 'depth.npy').write_bytes(b'large legacy data')
    (scratch / 'rgb.png').write_bytes(b'legacy image')
    scene = run.begin(args, NS(get_joint_angles=lambda: np.zeros(7)), "target")
    finalize_experiment_log(args, terminal_status="internal_error", exception=RuntimeError('test'))
    assert not scratch.exists()
    assert (run.root / 'experiment_result.json').exists()
    assert len(list(scene.path.iterdir())) == 5
    assert json.loads((scene.path / 'scene_meta.json').read_text())['run_outcome']['status'] == 'internal_error'
    verify_scene(scene.path)


def test_worker_ready_handshake_reads_real_q_only_after_ready(tmp_path):
    args, scene, *_ = scene_fixture(tmp_path)
    ready, release = tmp_path / 'ready.json', tmp_path / 'release.json'
    def feedback():
        assert ready.exists()
        return np.arange(7) / 10
    scene.arm = NS(get_joint_angles=feedback)
    code = ('import pathlib,time; '
            f'p=pathlib.Path({str(ready)!r}); p.write_text("ready"); '
            f'q=pathlib.Path({str(release)!r}); '
            '\nwhile not q.exists(): time.sleep(.01)\n')
    run_worker_with_state([sys.executable, '-c', code], scene=scene,
        ready=ready, release=release, timeout=3, stdout=subprocess.DEVNULL)
    np.testing.assert_array_equal(scene.meta['q_generation_start']['value_rad'], np.arange(7)/10)
    assert release.exists()


def test_cli_compact_is_explicit_and_rejects_non_genx():
    assert arguments().genx_training_log_mode == 'full'
    assert arguments('--genx-training-log-mode', 'compact').genx_training_log_mode == 'compact'
    with pytest.raises(SystemExit):
        arguments('--grasp-generator', 'graspnet', '--genx-training-log-mode', 'compact')


def test_records_all_model_outputs_without_changing_retained_indices():
    poses = np.repeat(np.eye(4)[None], 5, axis=0)
    poses[:, 0, 3] = np.arange(5) / 10
    scores = np.array([.2, .4, .9, .3, .8])
    clearance = dict(table_safe=True, minimum_table_clearance_m=.01,
                     grasp_mesh_min_z_m=.01, pregrasp_mesh_min_z_m=.02)
    retained = [dict(index=0, pose_camera=poses[2].tolist(), score=.9, **clearance),
                dict(index=1, pose_camera=poses[4].tolist(), score=.8, **clearance)]
    original = copy.deepcopy(retained)
    raw = all_raw_candidates([(poses[:3], scores[:3]), (poses[3:], scores[3:])], retained)
    assert retained == original
    assert len(raw) == 5 and len({r['index'] for r in raw}) == 5
    assert raw[0]['pose_camera'] == retained[0]['pose_camera']
    assert raw[1]['sampler_pass'] == 1 and raw[1]['sample_index'] == 1
    assert sum(r['retained_by_sampler_topk'] for r in raw) == 2
    assert [r['table_safe'] for r in raw] == [True, True, None, None, None]


def test_feedback_reuse_does_not_match_colliding_generator_indices(tmp_path):
    args, scene, payload, *_ = scene_fixture(tmp_path)
    row = row_for(args, scene, payload)
    scene.tag_rows([row])
    new = Scene(tmp_path / 'scene_0002', args, scene.arm, 'replan')
    new.set_camera(scene.camera)
    args._genx_training_run = NS(scenes=[scene, new])
    # New generation uses the same index but a different original pose.
    new.generated(dict(candidates=[dict(payload['candidates'][0],
        pose_camera=np.eye(4).tolist())]))
    record = new.route(row, 'reuse_old_pose')
    assert record['candidate_id'] == scene.raw[0]['candidate_id']
    assert record['candidate_id'] != new.by_generator[row['generator_index']]['candidate_id']
    assert new.raw[-1]['generation_scene_id'] == scene.id
    new.flush(); verify_scene(new.path)


def test_real_refinement_records_fail_then_pass_before_overwriting_row(tmp_path):
    from real_nero_grasp import nero_refinement as refinement
    args, scene, payload, *_ = scene_fixture(tmp_path)
    args.post_grasp_hold_joints_deg = None
    args.nero_grasp_refine = True
    row = row_for(args, scene, payload)
    scene.tag_rows([row])
    original = copy.deepcopy(scene.raw[0]['pose_base_asset'])
    grasp = copy.deepcopy(row['grasp'])
    grasp.nero_execution_advance_m = .011
    proposals = [dict(grasp=refinement.pack_grasp(grasp), family=family,
        angle_change_deg=15, advance_m=.011, cad_table_clearance_m=.012)
        for family in ('level_jaws', 'tilt15')]
    calls = []
    def preflight(items, *unused, **kw):
        passed = bool(calls)
        calls.append(passed)
        items[0].update(workflow_preflight_ok=passed, _training_path_status='pass' if passed else 'fail',
            workflow_preflight_reason='ok' if passed else 'no joint branch within limits',
            _workflow_motion_plan=NS())
        return items
    with mock.patch('real_nero_grasp.planning_process.checked_request',
        return_value=[dict(proposals=proposals, samples=2)]), \
        mock.patch('real_nero_grasp.planning_process.planning_health_check'):
        refinement.refine_failed_candidates([row], scene.arm, args, NS(points=np.zeros((1, 3))),
            None, scene.camera, None, 'offline', tmp_path,
            preflight=preflight, aperture=lambda items, *a: items,
            reachability=lambda items, *a, **kw: items, preflight_options={})
    assert calls == [False, True]
    route_records = [r for r in scene.refined if r['method'] in ('level_jaws', 'tilt15')]
    assert [r['validation_status'] for r in route_records] == ['fail', 'pass']
    assert len({r['candidate_id'] for r in route_records}) == 1
    assert scene.raw[0]['pose_base_asset'] == original
    assert row['_training_variant_id'] == route_records[-1]['variant_id']
    scene.flush(); verify_scene(scene.path)


def test_partial_path_pass_cannot_label_requested_hold_or_physical_success(tmp_path):
    from real_nero_grasp.grasp_geometry import grasp_to_tcp_poses
    from real_nero_grasp.types import PlanNotExecutable
    args, scene, payload, *_ = scene_fixture(tmp_path)
    row = row_for(args, scene, payload)
    _, contact, _ = grasp_to_tcp_poses(row['grasp'], scene.camera, args)
    variant = dict(grasp_tcp=contact, pregrasp_offset=.1)
    scene.planner_attempt(row, variant, 'direct', 0, exc=PlanNotExecutable('blocked pregrasp'))
    scene.planner_attempt(row, variant, 'neutral', 1, plan=NS(before_close=[]))
    assert scene.refined[-2]['validation_status'] == 'fail'
    passed = scene.refined[-1]
    assert passed['pickup_path'] == 'pass' and passed['ik'] == 'pass'
    assert passed['full_path'] == 'not_checked' and passed['validation_status'] == 'not_validated'
    assert passed['physical_grasp_success'] is None
    scene.flush(); verify_scene(scene.path)


def test_actual_table_guard_rejects_and_records_collision_evidence_without_planning(tmp_path):
    from real_nero_grasp.graspgenx_integration import selected_mesh_table_clearance
    from real_nero_grasp.transforms import _as_pose_list
    from real_nero_grasp.types import UnsafeMotionTarget
    args, scene, payload, *_ = scene_fixture(tmp_path)
    row = row_for(args, scene, payload)
    asset = np.eye(4); asset[2, 3] = -1.
    contact = _as_pose_list(asset @ canonical_to_tcp(args))
    # Real CAD check, no arm/model/IK. Guard must still raise with same message.
    with pytest.raises(RuntimeError, match='modeled table clearance') as failed:
        selected_mesh_table_clearance(contact, contact, args)
    evidence = failed.value.training_table_check
    assert evidence['status'] == 'fail' and evidence['clearance'] < args.graspgenx_table_margin
    variant = dict(grasp_tcp=contact, mesh_table_check=evidence)
    scene.planner_attempt(row, variant, 'direct', 0,
                          exc=UnsafeMotionTarget('full open mesh rejected'))
    record = scene.refined[-1]
    assert record['table'] == 'fail' and record['collision'] == 'fail'
    assert record['collision_failure_source'] == 'gripper_mesh_table_clearance'
    assert record['ik'] != 'fail'  # table rejection does not establish IK failure
    assert record['validation_status'] == 'fail'
    scene.flush(); verify_scene(scene.path)


def test_geometry_table_rejection_is_collision_failure_with_unchecked_path(tmp_path):
    from real_nero_grasp.genx_training_log import geometry_trace
    args, scene, payload, *_ = scene_fixture(tmp_path)
    row = row_for(args, scene, payload)
    record = geometry_trace(row, scene.camera, args, 'auto_contact_advance', .007, True, -.003)
    assert record['table'] == 'fail' and record['collision'] == 'fail'
    assert record['full_path'] == 'not_checked'
    assert record['validation_status'] == 'not_validated'


def test_physical_success_requires_explicit_execution_and_observation(tmp_path):
    args, scene, payload, *_ = scene_fixture(tmp_path)
    row = row_for(args, scene, payload)
    row['workflow_preflight_ok'] = True
    scene.route(row); scene.select(row); scene.flush()
    with pytest.raises(ValueError, match='executed variant'):
        annotate_physical_result(scene.path, 'success', 'operator')
    scene.execution('closed', {'contact_confirmed': True})
    assert verify_scene(scene.path)['physical_unknown'] == 1
    annotate_physical_result(scene.path, 'success', 'offline test observation; synthetic only')
    assert verify_scene(scene.path)['physical_success'] == 1
    annotate_physical_result(scene.path, 'failure', 'offline test correction; synthetic only')
    assert verify_scene(scene.path)['physical_success'] == 0


def test_compact_generation_preserves_pipeline_outputs_and_saves_pre_topk(tmp_path):
    from real_nero_grasp.graspgenx_integration import generate_graspgenx_candidates
    args, scene, payload, points, *_ = scene_fixture(tmp_path, count=0)
    args.graspgenx_contact_advance = 0.
    full_args = copy.copy(args)
    full_args.genx_training_log_mode = 'full'
    full_args._genx_training_scene = None
    candidates = []
    for i in range(4):
        pose = np.eye(4); pose[:3, 3] = [.01*i, 0, .2]
        candidates.append(dict(index=i, pose_camera=pose.tolist(), score=.9-.1*i,
            table_safe=True, minimum_table_clearance_m=.1))
    def worker(command, **kw):
        request = json.loads(Path(command[-1]).read_text())
        response = dict(source='GraspGenX diffusion, ' + request['gripper_name'], candidates=candidates[:2])
        if 'training_object_path' in request:
            np.save(request['training_object_path'], points)
            response.update(training_metadata=payload['training_metadata'], training_raw_candidates=candidates)
        Path(request['output_json']).write_text(json.dumps(response))
    cloud = NS(points=points)
    _, expected = generate_graspgenx_candidates(cloud, scene.camera, full_args,
                                               tmp_path/'full', runner=worker)
    _, observed = generate_graspgenx_candidates(cloud, scene.camera, args,
                                               tmp_path/'compact', runner=worker)
    assert len(scene.raw) == 4 and len(observed) == len(expected) == 2
    assert {r['generator_index'] for r in scene.raw} == {0, 1, 2, 3}
    for a, b in zip(expected, observed):
        np.testing.assert_array_equal(a['grasp'].nero_tcp_pose_camera, b['grasp'].nero_tcp_pose_camera)
        assert a['generator_index'] == b['generator_index']
        assert a['generator_score'] == b['generator_score']
        assert b['training_candidate_id'] in scene.by_candidate
    scene.flush(); verify_scene(scene.path)


def test_actual_geometry_trace_observes_all_attempts_without_changing_proposals():
    from real_nero_grasp import nero_refinement as refinement
    from real_nero_grasp.grasp_geometry import _rotation_from_axis_constraints
    args = arguments('--nero-grasp-refine', '--graspgenx-contact-advance', 'auto',
                     '--grasp-table-reference-z', '0')
    args.motion_path_open_finger_front = .005
    args.grasp_physical_min_contact_inset = .010
    tcp = np.eye(4)
    tcp[:3, :3] = _rotation_from_axis_constraints('x', [0, 0, -1], 'z', [0, 1, 0])
    tcp[:3, 3] = [.1, .2, .03]
    grasp = NS(width=.1, height=.02, depth=0., score=.8, translation=tcp[:3, 3],
        rotation_matrix=tcp[:3, :3], nero_tcp_pose_camera=tcp, nero_tcp_contact_advance=.004)
    x, y = np.meshgrid(np.linspace(-.003, .003, 8), np.linspace(-.025, .025, 50))
    local = np.column_stack([x.ravel()+.002, np.zeros(x.size), y.ravel()])
    points = local @ tcp[:3, :3].T + tcp[:3, 3]
    row = dict(idx=0, generator='graspgenx', grasp=refinement.pack_grasp(grasp))
    full = refinement.geometry_variants(row, NS(points=points), np.eye(4), args)
    # Runtime initialization sets this public flag even in default full mode;
    # the numerical worker receives it through config_snapshot.
    args.genx_training_capture = True
    observed = refinement.geometry_variants(row, NS(points=points), np.eye(4), args)
    trace = observed.pop('training_attempts')
    assert len(trace) == observed['samples'] > 0
    assert plain(observed) == plain(full)
    assert {r['contact_geometry'] for r in trace} == {'pass', 'fail'}
    for item in trace:
        assert item['full_path'] == 'not_checked'
        assert item['pose_base_asset'] is not None


def test_contact_numbers_and_failed_recentered_pose_are_preserved(tmp_path):
    from real_nero_grasp.genx_training_log import geometry_trace
    from real_nero_grasp.transforms import _make_T_from_pose
    args, scene, payload, *_ = scene_fixture(tmp_path)
    row = row_for(args, scene, payload)
    contact = np.array([.4, .2, .1, 0, 0, 0.])
    row.update(physical_aperture_ok=False,
        physical_aperture_variants=[dict(width_sign=1., ok=False,
            left_contact_inset=.003, right_contact_inset=.012, contact_inset_required=.01,
            tcp_width_shift=-.004, absolute_min_finger_clearance=-.0015,
            finger_clearances=[dict(primitive='finger_left', absolute_min_clearance=-.0015)],
            reason='shallow contact')],
        _training_geometry_poses={1.: dict(grasp_tcp=contact.tolist(), centering_applied=True)})
    record = geometry_trace(row, scene.camera, args, 'tilt15', .007, False)
    entry = scene.variant(row['generator_index'], record, row)
    values = entry['contact_metrics'][0]
    assert values['left_contact_depth_m'] == .003
    assert values['right_contact_depth_m'] == .012
    assert values['center_offset_m'] == -.004 and values['centering_applied']
    assert values['max_finger_penetration_m'] == .0015
    assert entry['failure_category'] == 'contact_geometry'
    assert entry['pregrasp_pose_base_tcp'] is None  # Geometry never ran IK.
    np.testing.assert_allclose(np.asarray(entry['pose_base_asset']) @ scene.asset_tcp,
                               _make_T_from_pose(contact), atol=1e-10)
    route = scene.route(row)
    np.testing.assert_allclose(route['pose_base_asset'], entry['pose_base_asset'], atol=1e-10)
    assert scene.raw[0]['contact_geometry'] == 'not_checked'
    scene.flush(); verify_scene(scene.path)


def test_unreached_contact_values_remain_null(tmp_path):
    from real_nero_grasp.genx_training_log import geometry_trace
    args, scene, payload, *_ = scene_fixture(tmp_path)
    row = row_for(args, scene, payload)
    row.update(physical_aperture_ok=False,
        physical_aperture_variants=[dict(width_sign=1., ok=False, reason='not enough points')])
    record = geometry_trace(row, scene.camera, args, 'native', 0., False)
    assert all(record['contact_metrics'][0][key] is None for key in (
        'left_contact_depth_m', 'right_contact_depth_m', 'center_offset_m', 'max_finger_penetration_m'))


@pytest.mark.parametrize('failure', ['ik', 'path'])
def test_actual_pregrasp_solver_input_and_reject_category_saved(tmp_path, failure):
    from real_nero_grasp.motion_planning import _plan_tcp_motion_stage_options
    from real_nero_grasp.grasp_geometry import grasp_to_tcp_poses
    from real_nero_grasp.transforms import _make_T_from_pose
    from real_nero_grasp.types import PlanNotExecutable, UnsafeMotionTarget
    args, scene, payload, *_ = scene_fixture(tmp_path)
    row = row_for(args, scene, payload)
    pre, contact, lift = grasp_to_tcp_poses(row['grasp'], scene.camera, args)
    flange = np.asarray(pre).copy(); flange[0] -= .165
    teacher_q = np.arange(7) * .1 + .02
    variant = dict(pre_tcp=pre, grasp_tcp=contact, lift_tcp=lift, pregrasp_offset=.06)
    scene.planner_attempt_started(row, variant, 'direct', 0)
    scene.teacher_started(teacher_q, pre, 'target_candidate0')
    calls = []
    def solve(arm, pose, settings, label, **kwargs):
        calls.append((pose.copy(), kwargs['current_joints_override'].copy()))
        if failure == 'ik':
            raise PlanNotExecutable(f'{label} IK failed: no valid joint solution for target flange pose')
        return [teacher_q + .01]
    def path(*a):
        raise UnsafeMotionTarget('target_candidate0_to_pregrasp finger clearance insufficient')
    with pytest.raises((PlanNotExecutable, UnsafeMotionTarget)) as rejected:
        _plan_tcp_motion_stage_options(NS(get_tcp2flange_pose=lambda tcp: flange), pre, teacher_q,
            NS(phase='free'), args, 'target_candidate0_to_pregrasp',
            assert_table_guard=lambda *a: None, solve_ik_solutions=solve,
            check_motion_joint_margin=lambda *a: None, validate_joint_path=path)
    scene.planner_attempt(row, variant, 'direct', 0, exc=rejected.value)
    entry = scene.refined[-1]
    assert len(calls) == 1
    np.testing.assert_allclose(entry['pregrasp_pose_base_tcp'], _make_T_from_pose(pre))
    np.testing.assert_allclose(entry['pregrasp_pose_base_flange'], _make_T_from_pose(calls[0][0]))
    assert entry['failure_category'] == ('pregrasp_ik' if failure == 'ik' else 'path_failure')
    context = scene.meta['teacher_contexts'][0]
    np.testing.assert_array_equal(scene.meta['teacher_joint_states'][context['initial_q_ref']]['value_rad'], teacher_q)
    assert scene.meta['q_generation_start']['value_rad'] != teacher_q.tolist()
    assert scene.meta['q_planning_start']['value_rad'] != teacher_q.tolist()
    scene.flush(); verify_scene(scene.path)


def test_planner_initial_state_observes_existing_read_without_extra_feedback(tmp_path):
    from real_nero_grasp.grasp_planner import plan_up_and_over_grasp_sequence
    from real_nero_grasp.grasp_geometry import grasp_to_tcp_poses
    from real_nero_grasp.types import UnsafeMotionTarget
    args, scene, payload, *_ = scene_fixture(tmp_path)
    row = row_for(args, scene, payload)
    pre, contact, lift = grasp_to_tcp_poses(row['grasp'], scene.camera, args)
    q = np.arange(7) / 20
    arm = NS(get_joint_angles=mock.Mock(return_value=q))
    def reject_scene(*a, **kwargs):
        np.testing.assert_array_equal(kwargs['current_joints'], q)
        raise UnsafeMotionTarget('offline scene rejection')
    scene.planner_attempt_started(row)
    with pytest.raises(UnsafeMotionTarget):
        plan_up_and_over_grasp_sequence(arm, pre, contact, lift, None, None, None,
            scene.camera, args, 'target_candidate0', prepare_motion_safety_scene_hook=reject_scene)
    arm.get_joint_angles.assert_called_once_with()
    ref = scene.meta['teacher_contexts'][-1]['initial_q_ref']
    np.testing.assert_array_equal(scene.meta['teacher_joint_states'][ref]['value_rad'], q)


def test_all_full_passes_retained_and_selected_plan_not_confused_with_last(tmp_path):
    from real_nero_grasp.grasp_geometry import grasp_to_tcp_poses
    args, scene, payload, *_ = scene_fixture(tmp_path)
    original_model = copy.deepcopy(scene.meta['genx_model'])
    row = row_for(args, scene, payload)
    pre, contact, lift = grasp_to_tcp_poses(row['grasp'], scene.camera, args)
    plans, contexts = [], []
    for number in range(2):
        variant = dict(pre_tcp=np.asarray(pre) - [number * .01, 0, 0, 0, 0, 0], grasp_tcp=contact, lift_tcp=lift)
        scene.planner_attempt_started(row)
        scene.teacher_started(np.arange(7)*.1 + number*.01, variant['pre_tcp'], f'teacher_{number}')
        plan = NS(before_close=[])
        plans.append(plan)
        scene.planner_attempt(row, variant, 'direct', number, plan=plan)
        row.update(workflow_preflight_ok=True, _training_path_status='pass',
            _workflow_grasp_tcp=contact, _workflow_motion_plan=plan)
        accepted = scene.route(row, f'pass_{number}')
        contexts.append(accepted['teacher_context_ids'])
    # Selection returns to the first pass although both contact poses match.
    row['_workflow_motion_plan'] = plans[0]
    qualified = scene.route(row, 'first_plan_selected')
    assert qualified['teacher_context_ids'] == contexts[0] != contexts[1]
    scene.select(row)
    scene.flush()
    assert len(scene.meta['passed_variant_ids']) == 3
    assert scene.meta['counts']['unselected_full_path_pass'] == 2
    assert all(not entry['executed'] for entry in scene.refined)
    assert scene.meta['genx_model'] == original_model
    assert verify_scene(scene.path)['refined_planning_pass'] == 3


def test_reused_generation_state_is_not_replaced_by_local_generation(tmp_path):
    from real_nero_grasp.grasp_geometry import grasp_to_tcp_poses
    args, scene, payload, *_ = scene_fixture(tmp_path)
    row = row_for(args, scene, payload)
    scene.tag_rows([row])
    new = Scene(tmp_path / 'scene_0002', args, scene.arm, 'reuse')
    new.set_camera(scene.camera)
    args._genx_training_run = NS(scenes=[scene, new])
    new.meta['q_generation_start'] = dict(status='available', value_rad=[2.]*7)
    pre, contact, _ = grasp_to_tcp_poses(row['grasp'], scene.camera, args)
    new.planner_attempt_started(row)
    new.teacher_started(np.zeros(7), pre, 'reuse_pregrasp')
    new.planner_attempt(row, dict(pre_tcp=pre, grasp_tcp=contact), 'direct', 0, plan=NS())
    entry = new.refined[-1]
    new.flush()
    assert entry['generation_state_ref']['scene_id'] == scene.id
    assert entry['planning_scene_id'] == new.id
    assert new.meta['teacher_contexts'][0]['generation_max_abs_delta_rad'] is None
    assert new.meta['teacher_contexts'][0]['generation_comparison'] == 'external_source_scene'
    verify_scene(new.path)


def test_cached_pregrasp_ik_failure_keeps_original_evidence(tmp_path):
    from real_nero_grasp.grasp_geometry import grasp_to_tcp_poses
    from real_nero_grasp.types import PlanNotExecutable
    args, scene, payload, *_ = scene_fixture(tmp_path)
    row = row_for(args, scene, payload)
    pre, contact, _ = grasp_to_tcp_poses(row['grasp'], scene.camera, args)
    q = np.zeros(7)
    scene.planner_attempt_started(row)
    scene.teacher_started(q, pre, 'teacher0')
    scene.pregrasp_ik_started(pre, pre, q, 'pregrasp0')
    scene.pregrasp_ik_finished('pregrasp0', exc=PlanNotExecutable('no IK solution'))
    scene.planner_attempt(row, dict(pre_tcp=pre, grasp_tcp=contact), 'direct', 0,
                          exc=PlanNotExecutable('pregrasp IK failed'))
    scene.planner_attempt_started(row)
    scene.teacher_started(q, pre, 'teacher1')
    scene.pregrasp_ik_cached(pre, q, 'pregrasp1')
    scene.planner_attempt(row, dict(pre_tcp=pre, grasp_tcp=contact), 'direct', 1,
                          exc=PlanNotExecutable('pregrasp cached failure'))
    assert scene.refined[-1]['failure_category'] == 'pregrasp_ik'
    assert scene.refined[-1]['pregrasp_ik_calls'][0]['reused_from_cache'] is True
    scene.flush(); verify_scene(scene.path)
