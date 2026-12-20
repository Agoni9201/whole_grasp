"""Offline checks for the real planning/clearing boundary. No controller or inference."""
from contextlib import nullcontext
from dataclasses import fields
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import open3d as o3d

import test_clear_fail_closed_flow as fixtures
from real_nero_grasp import clear_policy, workflow, vlm_clear_decision
from real_nero_grasp.clear_collision import GraspCollisionEvidence, rank_collision_blockers
from real_nero_grasp.depth_processing import depth_to_xyz_image
from real_nero_grasp.types import ActiveCenterObservation, ActiveViewResult, GraspAttemptResult, GraspAttemptStatus


class PlanningEvidenceTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.mask = np.zeros((16, 16), dtype=np.uint8)
        self.mask[10:13, 4:9] = 1
        self.intr = SimpleNamespace(fx=100., fy=100., cx=8., cy=8.)
        self.xyz = depth_to_xyz_image(np.full(self.mask.shape, .5), self.intr)
        self.args = fixtures.flow_args(self.mask)
        self.args._last_capture_xyz_img = self.xyz
        self.inst = {"label": "carrot", "mask": self.mask}
        self.capture = (np.zeros_like(self.xyz, dtype=np.uint8), object(), object(),
                        directory.name, self.inst, self.intr)
        self.rows = []
        for i, x in enumerate([2, 10]):
            mask = np.zeros_like(self.mask)
            mask[3:6, x:x+4] = 1
            self.rows.append(dict(fixtures.clear_candidate(mask), idx=i))
        self.evidence = GraspCollisionEvidence()

    def hit(self, x, candidate, suffix="fast", phase="target_approach"):
        metrics = dict(nearest_point_base=self.xyz[4, x], margin=-.002, sample_index=2,
                       primitive="finger", source="environment")
        self.evidence.record(metrics, f"target_candidate{candidate}_{suffix}", phase, endpoint=False)

    def test_initial_gate(self):
        runner = fixtures.runner
        for valid, ratio in [(True, .30), (True, .95), (False, .1), (False, None), (True, np.nan)]:
            with self.subTest(valid=valid, ratio=ratio), mock.patch.object(
                runner, "infer_target_amodal_occlusion", return_value=dict(valid=valid, visible_ratio=ratio)
            ), mock.patch.object(runner, "infer_yolo_instances") as detect:
                result = runner.maybe_clear_obstacles_before_active(object(), self.args, self.capture)
                self.assertIs(result, self.capture)
                detect.assert_not_called()

    def test_below_threshold_enters_clear_assessment(self):
        runner = fixtures.runner
        self.args._occlusion_clears_done = 0
        self.args.active_view_strategy = "sim_evidence_nbv"
        def severe(bgr, xyz, mask, inst, args, out_dir):
            args._last_target_occlusion = dict(valid=True, visible_ratio=.299)
            return self.rows
        with fixtures.ClearFailClosedFlowTest().common_patches(severe), mock.patch.object(
                runner, "plan_and_maybe_execute_grasp", return_value=GraspAttemptResult(
                    GraspAttemptStatus.SUCCESS, True)) as plan, mock.patch.object(
                runner, "recapture_original_target_after_clear", return_value=object()), mock.patch.object(
                clear_policy, "remember_target", return_value=None), mock.patch.object(
                vlm_clear_decision, "assess_real_clear_candidates") as vlm:
            runner.maybe_clear_obstacles_before_active(object(), self.args, self.capture)
            plan.assert_called_once()
            self.assertEqual(plan.call_args.args[8]["clear_metrics"]["idx"], 0)
            vlm.assert_not_called()

    def test_no_collision_no_clear_or_probe(self):
        runner = fixtures.runner
        self.args._occlusion_clears_done = 0
        self.args.active_view_strategy = "sim_evidence_nbv"
        with mock.patch.object(runner, "plan_and_maybe_execute_grasp") as plan, mock.patch.object(
                runner, "detect_clear_obstacle_candidates") as detect, mock.patch.object(
                vlm_clear_decision, "assess_real_clear_candidates") as vlm:
            for evidence in (None, self.evidence):
                self.assertIs(runner.maybe_clear_obstacles_before_active(
                    object(), self.args, self.capture, after_observation=True,
                    collision_evidence=evidence), self.capture)
            plan.assert_not_called()
            detect.assert_not_called()
            vlm.assert_not_called()

    def test_pregrasp_only_does_not_prove_grasp_ik(self):
        observe = self.evidence.observe_path
        failure = dict(source="environment", nearest_point_base=self.xyz[4, 3],
                       primitive="finger", margin=-.003, sample_index=1)
        observe(failure, "target_candidate7_fast_to_pregrasp", "free_open", stationary=False)
        observe(failure, "target_candidate7_pregrasp_target_policy", "target_approach", stationary=True)
        observe(failure, "target_candidate8_released_return", "free_open", stationary=False)
        observe(dict(failure, margin=.01), "target_candidate8_grasp", "target_approach", stationary=False)
        self.assertEqual(self.evidence.contacts, [])
        observe(dict(failure, margin=.01), "target_candidate7_grasp", "target_approach", stationary=False)
        self.assertEqual(len(self.evidence.contacts), 2)
        self.assertTrue(all(c["candidate_key"] == "target_candidate7" for c in self.evidence.contacts))
        observe(failure, "target_candidate9_reverse_grasp_endpoint", "target_approach", stationary=True)
        self.assertTrue(self.evidence.contacts[-1]["endpoint"])

    def test_distinct_candidates_then_exclusive_candidates(self):
        self.hit(3, 1)
        self.hit(3, 1, "slow_async", "free_open")
        self.hit(3, 2)
        for x in range(10, 14):
            self.hit(x, 3)
        self.hit(11, 4, phase="carrying")
        def rank():
            return rank_collision_blockers(self.evidence, self.rows, self.xyz, self.mask,
                                           self.intr, np.eye(4))[0]
        ranked = rank()
        self.assertEqual([(r["blocked_candidate_count"], r["collision_point_count"])
                          for r in ranked], [(2, 1), (1, 4)])
        self.hit(11, 2)
        self.assertEqual([r["direct_unlock_candidate_count"] for r in rank()], [1, 1])
        third = dict(self.rows[0], idx=2, mask=np.zeros_like(self.mask))
        third["mask"][8, 12] = 1
        self.rows.append(third)
        self.evidence.record(dict(nearest_point_base=self.xyz[8, 12], margin=-.001,
                                  sample_index=1, primitive="finger"), "target_candidate3_full",
                             "free_open", endpoint=False)
        self.assertEqual(rank()[0]["idx"], 0)
        self.assertEqual(rank()[1]["direct_unlock_candidate_count"], 0)

    def test_fused_surface_and_environment_partition(self):
        def cloud(points):
            return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        self.args.scene_voxel_size = .001
        self.args.table_z = .49
        prior = cloud([[.004, 0, .5], [0, 0, .49], [.01, 0, .5], [-.02, 0, .5]])
        mask = np.zeros_like(self.mask)
        mask[8, 8:11] = 1
        surface, environment = clear_policy._fuse_clear_surface(
            cloud([[0, 0, .5]]), cloud([[.01, 0, .5]]), prior, mask, self.xyz,
            self.intr, np.eye(4), self.args)
        def points_mm(c):
            return set(map(tuple, np.rint(np.asarray(c.points)*1000).astype(int)))
        self.assertEqual(points_mm(surface), {(0, 0, 500), (4, 0, 500)})
        self.assertEqual(points_mm(environment), {(0, 0, 490), (10, 0, 500), (-20, 0, 500)})
        self.assertEqual(len(prior.points), 4)

    def test_verified_return_to_original_pose(self):
        runner = fixtures.runner
        self.hit(3, 1)
        args = self.args
        args._clear_initial_reference = (self.mask, self.inst)
        args._occlusion_clears_done = 0
        original = args.initial_joints_deg = list(range(7))
        saved = args._empty_grasp_recovery_joints = np.deg2rad(original)
        args.move_joint_tol = .01
        center = ActiveCenterObservation(self.inst, self.mask)
        result = ActiveViewResult(object(), object(), np.eye(4), center_observation=center)
        hooks = SimpleNamespace(recapture_original_target_after_clear=mock.Mock(return_value=self.capture),
                                maybe_clear_obstacles_before_active=runner.maybe_clear_obstacles_before_active)
        for error in (.1, 0.):
            arm = mock.Mock(get_joint_angles=mock.Mock(return_value=saved + error))
            with fixtures.ClearFailClosedFlowTest().common_patches([self.rows]), mock.patch.object(
                runner, "plan_and_maybe_execute_grasp", return_value=GraspAttemptResult(
                    GraspAttemptStatus.SUCCESS, True)) as plan, mock.patch.object(
                runner, "recapture_original_target_after_clear", return_value=object()) as capture, mock.patch.object(
                clear_policy, "remember_target", return_value=None):
                _, cleared = workflow._clear_from_verified_center(
                    hooks, arm, args, result, collision_evidence=self.evidence)
                self.assertEqual(cleared, error == 0.)
                self.assertEqual(capture.call_count, int(cleared))
                self.assertIs(args.initial_joints_deg, original)
                self.assertIs(args._empty_grasp_recovery_joints, saved)
                np.testing.assert_allclose(plan.call_args.args[1].initial_joints_deg, original)

    def test_legacy_workflow_restarts_with_fresh_evidence(self):
        args = self.args
        vars(args).update(nero_interface="mock", nero_channel="mock", nero_bitrate=1,
                          nero_firmware="V111", nero_enable_timeout=1., nero_speed_percent=5,
                          disable_gripper=False, gripper_hardware_max_width=.1, gripper_hardware_max_force=.5,
                          tcp_offset=np.zeros(6), ik_test_current=False, gripper_test=None)
        events = []
        fresh = (self.capture[0], object(), *self.capture[2:])
        evidence = []
        def assess(arm, options, capture, *, after_observation=False, **kwargs):
            if after_observation:
                self.assertIs(kwargs["collision_evidence"], evidence[0])
                self.assertFalse(hasattr(options, "_grasp_collision_evidence"))
                options._occlusion_clears_done += 1
                events.append("clear")
                return fresh
            events.append("initial")
            return capture
        def observe(arm, options, cloud, *a, **kw):
            self.assertIs(cloud, (fresh if evidence else self.capture)[1])
            events.append("observe")
            return ActiveViewResult(cloud, object(), np.eye(4), True, 3, "fused",
                                    center_observation=ActiveCenterObservation(self.inst, self.mask))
        def plan(arm, options, *a, **kw):
            events.append("plan")
            evidence.append(options._grasp_collision_evidence)
            if len(evidence) == 1:
                self.evidence = evidence[0]
                self.hit(3, 1)
                return GraspAttemptResult(GraspAttemptStatus.PLANNING_FAILED, False)
            return GraspAttemptResult(GraspAttemptStatus.SUCCESS, True)
        hooks = {f.name: mock.Mock() for f in fields(workflow.WorkflowHooks)}
        hooks.update(arm_factory=lambda *a, **kw: nullcontext(mock.Mock(get_joint_angles=lambda: np.zeros(7))),
                     capture_target_cloud_with_retries=lambda a: self.capture,
                     T_base_camera_from_flange=lambda *a: np.eye(4), maybe_clear_obstacles_before_active=assess,
                     run_optional_active_view=observe, plan_and_maybe_execute_grasp=plan,
                     record_workflow_motion=workflow.record_workflow_motion,
                     with_workflow_motion=workflow.with_workflow_motion,
                     recapture_original_target_after_clear=lambda *a: self.capture, after_grasp_lifted=None)
        self.assertTrue(workflow.run_single_grasp(args, hooks=workflow.WorkflowHooks(**hooks)).succeeded)
        self.assertEqual(events, ["initial", "observe", "plan", "clear", "initial", "observe", "plan"])
        self.assertIsNot(evidence[0], evidence[1])
        self.assertFalse(evidence[1].contacts)

    def test_real_phases_bypass_legacy_scoring(self):
        runner = fixtures.runner
        args = self.args
        vars(args).update(clear_min_points=1, min_depth=.1, max_depth=1.5,
                          clear_skip_target_iou=.5, clear_amodal_min_hidden_overlap=.05)
        amodal = self.mask.copy()
        amodal[3:6, 10:14] = 1
        amodal[3, 2] = 1
        amodal[:3, :] = 1
        instances = [r["inst"] for r in self.rows]
        def detect(phase):
            args._clear_assessment_phase = phase
            return runner.detect_clear_obstacle_candidates(
                self.capture[0], self.xyz, self.mask, self.inst, args, self.capture[3])
        forbidden = AssertionError("legacy scoring called")
        with mock.patch.object(runner, "infer_yolo_instances", return_value=(instances, None)), \
                mock.patch.object(runner, "mask_for_instance", side_effect=lambda i, *_: i["mask"]), \
                mock.patch.object(runner, "_median_depth_for_mask", side_effect=forbidden), \
                mock.patch.object(runner, "_expand_bbox_xyxy", side_effect=forbidden), \
                mock.patch.object(runner, "_corridor_block_score_camera", side_effect=forbidden), \
                mock.patch.object(runner, "amodal_candidate_block_metrics", side_effect=forbidden), \
                mock.patch.object(runner, "infer_target_amodal_occlusion", return_value=dict(
                    valid=True, visible_ratio=.2, occlusion_ratio=.8, amodal_mask=amodal)) as infer:
            initial = detect("initial")
            self.assertEqual([r["idx"] for r in initial], [1, 0])
            self.assertAlmostEqual(initial[0]["amodal_hidden_coverage_ratio"], 12 / 61)
            self.assertTrue(clear_policy.clear_candidate_is_actionable(initial[0], args))
            self.assertFalse(clear_policy.clear_candidate_is_actionable(initial[1], args))
            collision = detect("collision")
            infer.assert_called_once()
            self.assertEqual([r["idx"] for r in collision], [0, 1])
            self.assertNotIn("amodal_hidden_coverage_ratio", collision[0])
            for row in initial + collision:
                self.assertTrue({"geometry_score", "clear_score", "corridor_score", "overlap_ratio",
                                 "depth_delta", "front_depth_score"}.isdisjoint(row))
            amodal[3:6, 2:6] = 1
            self.assertFalse(any(r["amodal_actionable"] for r in detect("initial")))
