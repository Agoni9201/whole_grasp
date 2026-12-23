"""Offline View80 recommendation. Numeric thresholds are test fixtures only."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from genx_adapter.experiment import VIEW80_SHA
from real_nero_grasp.cli import parse_args
from real_nero_grasp.grasp_candidates import choose_default_grasp_candidate, recommend_grasp_candidate
from real_nero_grasp.graspgenx_integration import generate_graspgenx_candidates
from real_nero_grasp.handover_preference import visible_span


def options():
    return SimpleNamespace(graspgenx_table_first=True, genx_adapter_model="View80",
                           grasp_motion_path_guard=True, handover_tiebreak=(.8, .01),
                           _open_gripper_vertices_tcp=np.array([[-.02, 0, 0], [.02, 0, 0]]))


def candidate(i, score, x):
    return dict(idx=i, grasp=object(), experiment_priority=score, generator_score=score,
                workflow_preflight_ok=True, genx_native_table_safe=True, _workflow_motion_plan=object(),
                _handover_span=(1., 0., 0., -.12, .12),
                _workflow_grasp_tcp=np.array([x, 0., 0., 0., 0., 0.]))


@pytest.mark.parametrize("scores,expected", [
    ((.95, .94, .93), 1),  # exact boundary, no tolerance chaining
    ((.95, .65, .6), 0),
    ((.805, .799, .798), 0),  # within delta but below floor
    ((.79, .789, .788), 0),
    ((.95, .95, .95), 2),
])
def test_near_tie(scores, expected):
    rows = [candidate(i, s, i * .04) for i, s in enumerate(scores)]
    before = [r['_workflow_grasp_tcp'].copy() for r in rows]
    chosen = recommend_grasp_candidate(rows, options())
    assert chosen is rows[expected]
    assert [r["recommended_grasp"] for r in rows] == [i == expected for i in range(3)]
    assert [r["experiment_priority"] for r in rows] == list(scores)
    for r, tcp in zip(rows, before):
        np.testing.assert_array_equal(r["_workflow_grasp_tcp"], tcp)


@pytest.mark.parametrize("case", ["disabled", "clear", "missing_span", "missing_plan", "refined",
                                  "equal_length", "no_preflight", "zero_delta", "other_profile",
                                  "manual_index", "no_motion_plan"])
def test_no_preference(case):
    a, b = candidate(0, .95, 0), candidate(1, .94, .06)
    args = options()
    if case == "disabled":
        args.handover_tiebreak = None
    elif case == "clear":
        args._experiment_clear = True
    elif case == "missing_span":
        b.pop("_handover_span")
    elif case == "missing_plan":
        b.pop("_workflow_grasp_tcp")
    elif case == "refined":
        b["nero_refinement_applied"] = True
    elif case == "equal_length":
        b["_workflow_grasp_tcp"][0] = 0
    elif case == "no_preflight":
        b["workflow_preflight_ok"] = False
    elif case == "zero_delta":
        args.handover_tiebreak = (.8, 0.)
    elif case == "manual_index":
        args.grasp_candidate_index = 0
    elif case == "no_motion_plan":
        b.pop("_workflow_motion_plan")
    else:
        args.genx_adapter_model = "A0"
    assert recommend_grasp_candidate([b, a], args, annotate=False) is a
    assert "recommended_grasp" not in a and "handover_decision" not in a


def test_default_selection_uses_filtered_maximum():
    rows = [candidate(i, s, x) for i, (s, x) in enumerate([(.99, .09), (.91, 0), (.90, .06)])]
    rows[0]["workflow_preflight_ok"] = False
    _, chosen = choose_default_grasp_candidate(
        rows, None, options(), filter_grasp_candidates_by_width_hook=lambda r, a: r,
        filter_grasp_candidates_by_table_guard_hook=lambda r, a: r,
        defer_candidate_endpoint_reachability_hook=lambda a: True)
    assert chosen is rows[2]
    assert chosen["handover_decision"]["baseline_idx"] == 1
    assert "recommended_grasp" not in rows[0]


def test_uncertain_axis():
    assert visible_span(np.zeros((12, 3))) is None
    assert visible_span(np.tile(np.vstack((np.eye(3), -np.eye(3))), (10, 1))) is None


def parse(monkeypatch, *extra):
    argv = ["offline", "--phase", "grasp", "--calib-json", "unused",
            "--grasp-generator", "graspgenx", "--genx-adapter-model", "View80",
            "--graspgenx-table-first", "--nero-grasp-refine", "--no-topdown-grasp",
            "--grasp-table-reference-z", "0", "--active-view", "--active-view-strategy",
            "sim_evidence_nbv", *extra]
    monkeypatch.setattr(sys, "argv", argv)
    return parse_args()


def test_disabled_and_invalid_parameters(monkeypatch):
    assert parse(monkeypatch).handover_tiebreak is None
    for values in [("0.9",), ("nan", "0"), ("0", "inf"), ("0", "-0.1"), ("1.01", "0")]:
        with pytest.raises(SystemExit):
            parse(monkeypatch, "--handover-tiebreak", *values)


def test_target_generation_and_preflighted_recommendation(monkeypatch, tmp_path):
    args = parse(monkeypatch, "--handover-tiebreak", "0", "1")
    assert not args.execute
    args.graspgenx_contact_advance = 0.
    args._open_gripper_vertices_tcp = options()._open_gripper_vertices_tcp
    cloud = SimpleNamespace(points=np.column_stack([np.linspace(-.12, .12, 201), np.zeros((201, 2))]))
    camera = np.eye(4)
    camera[0, 3] = .4

    def worker(command, **kwargs):
        request = json.loads(Path(command[-1]).read_text())
        info = dict(model="View80", checkpoint_sha256=VIEW80_SHA, lambda_position=.5,
                    lambda_rotation=.5, applied_steps=40, guided_steps=24, residual_steps=40,
                    passes=[dict(timesteps=list(range(19, -1, -1)), residual_timesteps=list(range(19, -1, -1)),
                                 j15_timesteps=list(range(16, 4, -1)),
                                 table_projection=[dict(step=t) for t in range(4, -1, -1)])] * 2)
        candidates = [dict(index=i, sampler_pass=i, score=.95 - .01*i, table_safe=True,
                           minimum_table_clearance_m=.01, pose_camera=np.eye(4).tolist()) for i in range(2)]
        Path(request["output_json"]).write_text(json.dumps(dict(
            source="GraspGenX diffusion, nero_2f_100", candidates=candidates, adapter=info,
            table_first_passes=[{}, {}])))

    _, rows = generate_graspgenx_candidates(cloud, camera, args, tmp_path, measured_target=cloud,
                                            runner=worker, adapter_context=object())
    assert [r["generator_index"] for r in rows] == [0, 1]
    for i, row in enumerate(rows):
        row.update(workflow_preflight_ok=True, _workflow_motion_plan=object(),
                   _workflow_grasp_tcp=np.array([.4+.06*i, 0, 0, 0, 0, 0]))
    assert recommend_grasp_candidate(rows, args) is rows[1]
    assert rows[1]["handover_decision"]["changed"]
