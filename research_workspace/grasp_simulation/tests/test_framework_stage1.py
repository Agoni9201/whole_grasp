"""Stage 1 acceptance against calibrated observations and MuJoCo contacts."""

from dataclasses import asdict, replace
import json
from time import perf_counter

import numpy as np
import pytest

from sim_backend import SimNeroGraspArm, SimSceneManager, SimWristCamera
from sim_backend.scenes import STANDARD_FAMILIES
from sim_pipeline.common import ASSET_TCP
from sim_framework import (
    ExecutionResult, FrameworkConfig, GraspCandidate, HeuristicAntipodalGenerator, InstanceSummary,
    ObservationArchive, ObservationFrame, PerceptionGraspFeedback, UnifiedExecutor, VLMDecision,
)
from real_nero_grasp.perception_evidence import DepthEvidence, representatives


@pytest.mark.parametrize("contract", [
    InstanceSummary(19, "target", "red_cube", .045, .005, [-.4, .05, .025], .03, .25, 128, [10, 15, 30, 50]),
    PerceptionGraspFeedback(19, "UNGRASPABLE", True, 0, "OBSTACLE_BLOCKED", [20], .8, {"gate": .005}),
    VLMDecision("CLEAR_OBSTACLE", [21, 20], "top-first", .02, "rule"),
    GraspCandidate("test:0", np.eye(4), np.eye(4), .6, "heuristic", 2, {"span": np.float32(.04)}),
    FrameworkConfig(fast_gate=False, vlm_mode="rule", nbv_mode="fixed_3view", generator="adapter"),
], ids=["instance", "feedback", "decision", "candidate", "config"])
def test_contract_json_roundtrip(contract):
    cls = type(contract)
    assert json.loads(contract.to_json()) == asdict(contract)
    assert cls.from_dict(contract.to_dict()) == contract
    assert cls.from_json(contract.to_json()) == contract


@pytest.mark.parametrize("family", STANDARD_FAMILIES)
def test_standard_scenes_settle(family):
    support = {
        "S1_Light": {},
        "S2_Moderate_Blind": {"side_post": "table"},
        "S3_Heavy_Blocked": {"obs_block": "target"},
        "S4_MultiLayer": {"obs_top": "obs_mid", "obs_mid": "target"},
    }[family] | {"target": "table"}
    speeds, overlaps = [], []
    for seed in (0, 1, 2):
        for table in ("tilted", "horizontal"):
            env = SimSceneManager().build(family, seed, table=table)
            try:
                assert set(env.object_names) == support.keys()
                for obstacle in env.obstacle_layout:
                    assert max(obstacle["size_m"][:2]) < .10
                env.advance(1.)
                initial = {name: env.body_position_base(name) for name in env.object_names}
                for _ in range(5):
                    env.advance(.1)
                    for name in env.object_names:
                        velocity = env.data.joint(name+"_free").qvel
                        speeds.append(np.linalg.norm(velocity[:3]))
                        assert np.linalg.norm(velocity[3:]) < .02
                        assert np.linalg.norm(env.body_position_base(name)-initial[name]) < .0003
                        assert env.model.body(support[name]).id in env.contact_partners(env.model.body(name).id)
                    overlaps.append(max([-c.dist for c in env.data.contact], default=0.))
                assert not env.data.warning.number.any()
            finally:
                env.close()
    assert max(speeds) < .001
    assert max(overlaps) < .001
    print(f"{family}: max speed {1000*max(speeds):.4f} mm/s, max penetration {1000*max(overlaps):.4f} mm")


def _capture(camera, archive, label):
    frame = ObservationFrame.from_sim_frame(camera.read(), label)
    archive.add_frame(frame)
    return frame


def _fuse(camera, samples, voxel_size):
    points = np.vstack([camera.deproject_points_base(frame.depth_m, mask, T_base_camera=frame.T_base_camera)
                        for frame, mask in samples])
    return points[representatives(points, voxel_size)]


def test_archive_zero_motion_and_independent_masks():
    env = SimSceneManager().build("S2_Moderate_Blind")
    archive = ObservationArchive.for_scene(env)
    target, post = (env.model.body(name).id for name in ("target", "side_post"))
    env.advance(1.2)
    try:
        with SimWristCamera(env, width=640, height=360) as camera:
            first = _capture(camera, archive, "initial")
            arm = SimNeroGraspArm(env)
            q = arm.get_joint_angles()
            q[0] -= .65
            arm.move_joints(q)
            side = _capture(camera, archive, "side")
            assert np.linalg.norm(first.T_base_camera[:3, 3]-side.T_base_camera[:3, 3]) > .05
            before, sim_time, sequence = env.data.qpos.copy(), env.data.time, camera.last_sequence
            target_observation = archive.build_instance_observation_from_archive(target)
            post_observation = archive.build_instance_observation_from_archive(post)
            for body_id, observation in ((target, target_observation), (post, post_observation)):
                expected = _fuse(camera, [(f, f.seg_body_ids == body_id) for f in archive.frames], archive.voxel_size)
                assert len(expected) > 100
                np.testing.assert_allclose(observation.target_points_base, expected, atol=1e-7)
                assert all(isinstance(view, DepthEvidence) for view in observation.views)
                assert all(body_id not in view.non_target_instance_ids for view in observation.views)
            assert post in target_observation.views[0].non_target_instance_ids
            assert target in post_observation.views[1].non_target_instance_ids

            r_g = first.seg_body_ids == target
            columns = np.indices(r_g.shape)[1]
            r_g &= columns < np.median(columns[r_g])
            m_o = np.isin(first.seg_body_ids, [target, post])
            tight = archive.build_instance_observation_from_archive(target, target_mask_override={"initial": r_g})
            separated = archive.build_instance_observation_from_archive(
                target, target_mask_override={"initial": r_g}, whole_object_mask_override={"initial": m_o})
            np.testing.assert_array_equal(tight.environment_points_base, target_observation.environment_points_base)
            np.testing.assert_array_equal(separated.target_points_base, tight.target_points_base)
            expected_environment = _fuse(camera, [(first, np.isin(first.seg_body_ids, archive.environment_body_ids) & ~m_o),
                                                   (side, np.isin(side.seg_body_ids, archive.environment_body_ids) & (side.seg_body_ids != target))],
                                         archive.voxel_size)
            np.testing.assert_allclose(separated.environment_points_base, expected_environment, atol=1e-7)
            assert len(separated.environment_points_base) < len(tight.environment_points_base)
            assert len(tight.target_points_base) < len(target_observation.target_points_base)
            np.testing.assert_array_equal(separated.views[0].target_mask, r_g)
            np.testing.assert_array_equal(separated.views[0].whole_object_mask, m_o)
            assert post not in separated.views[0].non_target_instance_ids
            with pytest.raises(ValueError, match="inside whole-object mask"):
                archive.build_instance_observation_from_archive(
                    target, whole_object_mask_override={"initial": np.zeros_like(m_o)})
            np.testing.assert_array_equal(env.data.qpos, before)
            assert env.data.time == sim_time and camera.last_sequence == sequence
        archive.clear()
        assert archive.frames == ()
        assert archive.build_instance_observation_from_archive(target).target_points_base.shape == (0, 3)
    finally:
        env.close()


def _generate(env, archive, name, executor):
    body = env.model.body(name).id
    observation = archive.build_instance_observation_from_archive(body)
    start = perf_counter()
    candidates = HeuristicAntipodalGenerator().generate(
        observation.target_points_base, observation.environment_points_base, env.table_plane_base,
        archive.frames[-1].T_base_camera, executor.arm.get_joint_angles(), source_view_count=len(observation.views))
    elapsed = perf_counter()-start
    assert candidates and candidates[0].source_view_count == len(observation.views)
    assert any(c.meta["tilt_deg"] == 0 for c in candidates)
    assert any(c.meta["tilt_deg"] != 0 for c in candidates)
    return candidates, elapsed


def _execute_first_admitted(executor, name, candidates, mode, slot=0):
    results = []
    for candidate in candidates:
        result = executor.execute_pick(name, candidate, mode=mode, clear_slot_index=slot)
        results.append(result)
        if result.execution_started:
            assert result.success, result
            return result
    pytest.fail(f"No physically executable grasp for {name}: {[r.failure_reason for r in results]}")


@pytest.mark.parametrize("side", [1, -1])
def test_clear_slot_is_nearest_safe_slot(monkeypatch, side):
    env = SimSceneManager().build("S4_MultiLayer")
    try:
        executor = UnifiedExecutor(env)
        positions = {
            "target": np.array([-.40, side*.06, .02]),
            "obs_top": np.array([-.38, side*.06, .09]),
            "obs_mid": np.array([-.20, side*.23, .02]),
        }
        monkeypatch.setattr(env, "body_position_base", positions.__getitem__)

        slot = executor._choose_clear_slot_xy(0, "obs_top")

        assert np.linalg.norm(slot - positions["target"][:2]) >= .15
        assert np.linalg.norm(slot - positions["obs_mid"][:2]) >= .11
        carry_distance = np.linalg.norm(slot - positions["obs_top"][:2])
        assert all(carry_distance < np.linalg.norm(executor.clear_slot_xy(index, side=-side) - positions["obs_top"][:2])
                   for index in range(6))
        np.testing.assert_allclose(slot, [-.31, side*.19])
    finally:
        env.close()


def test_clear_slot_relaxes_target_clearance_when_no_strict_slot_exists(monkeypatch):
    env = SimSceneManager().build("S4_MultiLayer", table="horizontal")
    try:
        executor = UnifiedExecutor(env)
        env.model.geom("tabletop").size[1] = .23
        positions = {
            "target": np.array([-.31, .075, .02]),
            "obs_top": np.array([-.22, .075, .09]),
            "obs_mid": np.array([-.31, -.19, .02]),
        }
        monkeypatch.setattr(env, "body_position_base", positions.__getitem__)

        slot = executor._choose_clear_slot_xy(0, "obs_top")

        assert .12 <= np.linalg.norm(slot - positions["target"][:2]) < .15
        assert np.linalg.norm(slot - positions["obs_mid"][:2]) >= .11
        np.testing.assert_allclose(slot, executor.clear_slot_xy(2, side=1))
    finally:
        env.close()


@pytest.mark.parametrize(("target_distance", "slot_offset", "accepted"), [
    (.10, .04, True),
    (.15, .10, True),
    (.10, .10, False),
    (.80, .10, False),
], ids=["near-slot", "clear-of-target", "outside-both", "off-table"])
def test_verify_clear_placement_requires_table_support_and_xy_clearance(target_distance, slot_offset, accepted):
    env = SimSceneManager().build("S2_Moderate_Blind", table="horizontal")
    try:
        executor = UnifiedExecutor(env)
        body_name = "side_post"
        placed_xy = env.body_position_base("target")[:2] + [0., target_distance]
        joint = env.data.joint(body_name+"_free")
        joint.qpos[:2] += env.T_world_base[:2, :2] @ (placed_xy-env.body_position_base(body_name)[:2])
        env.advance(1.2)

        slot = placed_xy + [0., slot_offset]
        result = ExecutionResult(body_name, "clear_obstacle", "test", slot_xy_base=slot.tolist())
        if accepted:
            executor._verify_placement(result, slot, {})
        else:
            with pytest.raises(RuntimeError, match="payload_not_stable_in_clear_slot"):
                executor._verify_placement(result, slot, {})
    finally:
        env.close()


def test_s3_heuristic_clears_obstacle_and_preserves_target():
    env = SimSceneManager().build("S3_Heavy_Blocked")
    archive = ObservationArchive.for_scene(env)
    executor = UnifiedExecutor(env, archive=archive)
    env.advance(1.2)
    start = env.data.joint("target_free").qpos.copy()
    target_id = env.model.body("target").id
    obstacle_id = env.model.body("obs_block").id
    assert obstacle_id in env.contact_partners(target_id)
    try:
        with SimWristCamera(env, width=640, height=360) as camera:
            before = _capture(camera, archive, "initial")
            candidates, elapsed = _generate(env, archive, "obs_block", executor)
            unreachable = np.array(candidates[0].pose_base_tcp)
            unreachable[0, 3] = 3.
            impossible = replace(candidates[0], pose_base_tcp=unreachable,
                                 pose_base_asset=unreachable @ np.linalg.inv(ASSET_TCP))
            qpos, sim_time = env.data.qpos.copy(), env.data.time
            rejected = executor.execute_pick("obs_block", impossible, mode="clear_obstacle")
            assert not rejected.execution_started and rejected.failure_stage == "preflight"
            assert archive.frames[0] is before and env.data.time == sim_time
            np.testing.assert_array_equal(env.data.qpos, qpos)

            result = _execute_first_admitted(executor, "obs_block", candidates, "clear_obstacle", slot=0)
            assert result.preflight_passed and result.lift_dz_m == pytest.approx(.1, abs=.01)
            assert result.tcp_lift_dz_m == pytest.approx(.1, abs=.002) and result.tcp_lift_dxy_m < .002
            assert archive.frames == ()
            assert env.contact_partners(target_id) == {env.model.body("table").id}
            after = camera.read()
            assert np.count_nonzero(after.seg_body_ids == target_id) > 5*np.count_nonzero(before.seg_body_ids == target_id)
        finish = env.data.joint("target_free").qpos
        assert np.linalg.norm(finish[:3]-start[:3]) < .001
        assert 2*np.arccos(np.clip(abs(finish[3:] @ start[3:]), 0., 1.)) < np.deg2rad(1.)
        placed_xy = np.asarray(result.placed_position_base[:2])
        assert (np.linalg.norm(placed_xy-env.body_position_base("target")[:2]) >= .14
                or np.linalg.norm(placed_xy-result.slot_xy_base) <= .09)
        assert env.contact_partners(obstacle_id) == {env.model.body("table").id}
        np.testing.assert_allclose(executor.arm.get_joint_angles(), executor.observation_q, atol=np.deg2rad(.5))
        print(f"S3: heuristic {1000*elapsed:.2f} ms, lift {1000*result.lift_dz_m:.2f} mm, "
              f"placed {np.round(result.placed_position_base, 5).tolist()} m, "
              f"target shifted {1000*np.linalg.norm(finish[:3]-start[:3]):.3f} mm")
    finally:
        env.close()


def test_s4_two_clear_rounds_then_hardware_hold():
    env = SimSceneManager().build("S4_MultiLayer")
    archive = ObservationArchive.for_scene(env)
    executor = UnifiedExecutor(env, archive=archive)
    env.advance(1.2)
    try:
        with SimWristCamera(env) as camera:
            for requested_slot, body in enumerate(("obs_top", "obs_mid")):
                _capture(camera, archive, "initial")
                candidates, _ = _generate(env, archive, body, executor)
                target_xy = env.body_position_base("target")[:2]
                other = "obs_mid" if body == "obs_top" else "obs_top"
                other_xy = env.body_position_base(other)[:2]
                result = _execute_first_admitted(executor, body, candidates, "clear_obstacle", requested_slot)
                placed_xy = np.asarray(result.placed_position_base[:2])
                assert (np.linalg.norm(placed_xy-env.body_position_base("target")[:2]) >= .14
                        or np.linalg.norm(placed_xy-result.slot_xy_base) <= .09)
                assert np.linalg.norm(result.slot_xy_base - target_xy) >= .15
                assert np.linalg.norm(result.slot_xy_base - other_xy) >= .11
                assert env.contact_partners(env.model.body(body).id) == {env.model.body("table").id}
                assert archive.frames == ()
            _capture(camera, archive, "initial")
            candidates, _ = _generate(env, archive, "target", executor)
            result = _execute_first_admitted(executor, "target", candidates, "target")
            assert result.Y_phys and result.lift_dz_m == pytest.approx(.08, abs=.01)
            assert result.tcp_lift_dz_m == pytest.approx(.08, abs=.002) and result.tcp_lift_dxy_m < .002
            assert result.hold_trace["samples"] == round(1./env.model.opt.timestep)+1
        distance = np.linalg.norm(env.body_position_base("obs_top")[:2]-env.body_position_base("obs_mid")[:2])
        print(f"S4: placed obs_top then obs_mid, spacing {1000*distance:.2f} mm, "
              f"target lift {1000*result.lift_dz_m:.2f} mm, Y_phys={result.Y_phys}")
    finally:
        env.close()


def test_s2_one_side_view_allows_direct_grasp():
    env = SimSceneManager().build("S2_Moderate_Blind")
    archive = ObservationArchive.for_scene(env)
    executor = UnifiedExecutor(env, archive=archive)
    env.advance(1.2)
    target = env.model.body("target").id
    post = env.body_position_base("side_post")
    try:
        with SimWristCamera(env, width=640, height=360) as camera:
            initial = _capture(camera, archive, "initial")
            arm = executor.arm
            side_q = arm.get_joint_angles()
            side_q[0] -= .65
            arm.move_joints(side_q)
            side = _capture(camera, archive, "side")
        initial_pixels = np.count_nonzero(initial.seg_body_ids == target)
        side_pixels = np.count_nonzero(side.seg_body_ids == target)
        assert 0 < initial_pixels < .85*side_pixels
        candidates, _ = _generate(env, archive, "target", executor)
        result = _execute_first_admitted(executor, "target", candidates, "target")
        assert result.Y_phys
        assert np.linalg.norm(env.body_position_base("side_post")-post) < .001
        print(f"S2: {initial_pixels} initial to {side_pixels} side-view target pixels, Y_phys={result.Y_phys}")
    finally:
        env.close()


def test_s1_touch_settle_relieves_fingertips_before_closing():
    env = SimSceneManager().build("S1_Light")
    archive = ObservationArchive.for_scene(env)
    executor = UnifiedExecutor(env, archive=archive)
    env.advance(1.2)
    try:
        with SimWristCamera(env, width=640, height=360) as camera:
            _capture(camera, archive, "initial")
        candidates, _ = _generate(env, archive, "target", executor)
        lowered = []
        tcp_asset = np.linalg.inv(ASSET_TCP)
        for candidate in candidates:
            if candidate.meta["tilt_deg"] == 0:
                tcp = np.array(candidate.pose_base_tcp)
                tcp[2, 3] -= .019
                lowered.append(replace(candidate, pose_base_tcp=tcp, pose_base_asset=tcp @ tcp_asset))
        result = _execute_first_admitted(executor, "target", lowered, "target")
        assert result.Y_phys and result.approach_settle["table_contact"]
        assert result.approach_settle["stable_s"] >= .05
        assert result.approach_settle["relief_dz_m"] == pytest.approx(.004, abs=.001)
        print(f"S1: table-touch relief {1000*result.approach_settle['relief_dz_m']:.2f} mm, Y_phys={result.Y_phys}")
    finally:
        env.close()
