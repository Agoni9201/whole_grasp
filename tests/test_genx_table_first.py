import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from real_nero_grasp import planning_process
from real_nero_grasp.cli import parse_args
from real_nero_grasp.grasp_candidates import recommend_grasp_candidate
from real_nero_grasp.graspgenx_integration import generate_graspgenx_candidates
from real_nero_grasp.nero_refinement import refine_failed_candidates
from real_nero_grasp.types import PlanNotExecutable
from test_layered_grasp_planning import annotate, planner_args
from tools.run_graspgenx_worker import table_first_candidates


def sample(scores, heights):
    poses = np.repeat(np.eye(4)[None], len(scores), axis=0)
    poses[:, 2, 3] = heights
    return poses, scores, [], None


def test_top_k_follows_table_screen_for_each_of_two_passes():
    generate = Mock(side_effect=[
        sample([.99, .98, .90, .80, .70], [-.02, -.01, .02, .03, .04]),
        sample([.95, .75, .85], [.02, -.02, .03]),
    ])

    def table(poses, scores):
        return [dict(score=float(score), table_safe=bool(pose[2, 3] >= .002))
                for pose, score in zip(poses, scores)]

    selected, passes = table_first_candidates(generate, table, np.zeros(3), 2)
    assert generate.call_count == 2
    native = [r for r in selected if r["table_safe"]]
    assert [(r["sampler_pass"], r["score"]) for r in native] == [
        (1, .95), (0, .90), (1, .85), (0, .80),
    ]
    assert [r["score"] for r in selected if not r["table_safe"]] == [.99, .98]
    assert [r["table_safe"] for r in passes] == [3, 2]
    assert len({r["index"] for r in selected}) == len(selected)


def test_empty_first_pass_still_samples_second_without_retries():
    generate = Mock(side_effect=[sample([], []), sample([.90], [.01])])
    selected, passes = table_first_candidates(
        generate,
        lambda poses, scores: [dict(score=float(score), table_safe=True) for score in scores],
        np.zeros(3), 20,
    )
    assert generate.call_count == 2
    assert passes[0]["native_retained"] == 0
    assert selected[0]["sampler_pass"] == 1


def test_table_first_keeps_both_passes_past_legacy_manual_cap(monkeypatch, tmp_path):
    argv = ["grasp", "--phase", "grasp", "--calib-json", "/tmp/calibration.json",
            "--grasp-generator", "graspgenx", "--nero-grasp-refine", "--manual-topk", "1",
            "--no-topdown-grasp", "--grasp-table-reference-z", "0"]
    monkeypatch.setattr(sys, "argv", argv)
    assert parse_args().graspgenx_table_first is False
    monkeypatch.setattr(sys, "argv", [*argv, "--graspgenx-table-first"])
    args = parse_args()
    args.graspgenx_contact_advance = 0.
    args.table_z = 0.

    def worker(command, **kwargs):
        request = json.loads(Path(command[-1]).read_text())
        assert request["table_first_two_pass"]
        assert request["topk_per_pass"] == 20
        candidates = [
            dict(index=i, sampler_pass=i % 2, score=score, table_safe=safe,
                 minimum_table_clearance_m=.01 if safe else -.01, pose_camera=np.eye(4).tolist())
            for i, (score, safe) in enumerate(((.99, False), (.90, True), (.85, True), (.80, True)))
        ]
        Path(request["output_json"]).write_text(json.dumps(dict(
            source="GraspGenX diffusion, nero_2f_100", candidates=candidates,
            table_first_passes=[{"sampler_pass": 0}, {"sampler_pass": 1}],
        )))

    _, rows = generate_graspgenx_candidates(
        SimpleNamespace(points=np.ones((101, 3))), np.eye(4), args, tmp_path, runner=worker,
    )
    assert [row["generator_index"] for row in rows] == [1, 2, 3, 0]
    assert [row["genx_refinement_only"] for row in rows] == [False, False, False, True]


@pytest.mark.parametrize("target, expected", [(1, [2, 3]), (2, [2, 3, 0])])
def test_native_preflight_uses_score_order_skips_table_rejections_and_checks_later_candidates(target, expected):
    rows = [
        dict(idx=i, generator_score=score, grasp=object(), genx_refinement_only=rejected)
        for i, (score, rejected) in enumerate(((.70, False), (.99, True), (.95, False), (.80, False)))
    ]
    visited = []

    def plan(*args, **kwargs):
        label = args[9]
        index = int(label.rsplit("candidate", 1)[1])
        visited.append(index)
        if index == 2:
            raise PlanNotExecutable("grasp IK failed")
        return object()

    args = planner_args(graspgenx_table_first=True, grasp_preflight_max_candidates=1,
                        grasp_target_valid_plans=target)
    results = annotate(rows, args, plan)
    assert visited == expected
    valid = [r for r in results if r["workflow_preflight_ok"]]
    assert len(valid) == target
    assert recommend_grasp_candidate(valid, args)["idx"] == 3
    assert not results[1]["workflow_preflight_ok"]


@pytest.mark.parametrize("native_ok", [True, False])
def test_existing_nero_refinement_runs_only_after_native_routes_fail(monkeypatch, tmp_path, native_ok):
    pose = SimpleNamespace(width=.1, depth=.02, height=.01, score=.9,
                           translation=np.zeros(3), rotation_matrix=np.eye(3),
                           nero_tcp_pose_camera=np.eye(4))
    rows = [dict(idx=0, generator="graspgenx", grasp=pose, workflow_preflight_ok=native_ok)]
    args = SimpleNamespace(
        grasp_generator="graspgenx", grasp_preflight_max_candidates=12,
        grasp_target_valid_plans=3, nero_refine_max_route_variants=8,
        nero_refine_timeout_s=60., post_grasp_hold_joints_deg=None, grasp_contact_check_only=False,
        graspgenx_contact_advance="auto", tcp_offset=[.165, 0., -.025, 0., 0., 0.],
        tool_approach_axis="x", tcp_gripper_width_axis="z", graspgenx_table_first=True,
    )
    geometry = Mock(return_value=[dict(idx=0, samples=1, proposals=[
        dict(family="tilt15", angle_change_deg=15., advance_m=0., cad_table_clearance_m=.01,
             grasp=vars(pose)),
    ])])
    monkeypatch.setattr(planning_process, "checked_request", geometry)
    preflight = Mock(side_effect=lambda rows, *args, **kwargs: [
        dict(rows[0], workflow_preflight_ok=True, workflow_preflight_reason="ok")
    ])
    refine_failed_candidates(
        rows, None, args, SimpleNamespace(points=np.zeros((1, 3))), None, np.eye(4),
        np.zeros(6), "grasp", tmp_path, preflight=preflight,
        aperture=lambda rows, *a, **kw: rows, reachability=lambda rows, *a, **kw: rows,
        preflight_options={},
    )
    assert geometry.call_count == preflight.call_count == int(not native_ok)
    assert rows[0]["nero_full_route_ok"]
    assert rows[0].get("nero_refinement_family") == (None if native_ok else "tilt15")
