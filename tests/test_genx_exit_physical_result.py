"""Real CLI finalization/scene files; simulated arm lifetime, no hardware/model."""

from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from real_nero_grasp import manual_genx_collection as manual, runtime
from real_nero_grasp.types import (
    ControlledMotionStopTriggered, GraspAttemptResult, GraspAttemptStatus,
    SafetyStopTriggered,
)


DETAIL = "target_joint_hold_waypoint1_live_preflight TCP z below required min_tcp_z"


def add_variant(scene, *, closed=True):
    """Minimal execution records; scene writer and result accounting are real."""
    candidate_id = f"{scene.id}:g{len(scene.raw)}"
    entry = dict(variant_id=f"{candidate_id}:v0", candidate_id=candidate_id,
                 executed=False, physical_grasp_success=None, validation_status="pass")
    scene.raw.append(dict(candidate_id=candidate_id, variants=[entry["variant_id"]],
                          validation_status="not_validated"))
    scene.refined.append(entry)
    scene.by_variant[entry["variant_id"]] = entry
    scene.selected = entry["variant_id"]
    scene.meta["selected_variant_id"] = scene.selected
    scene.execution("start")
    if closed:
        scene.execution("closing")
        scene.execution("closed", {"contact_confirmed": True})
    return entry


def cli_session(monkeypatch, tmp_path, *, action=None, closed=True, collect=True, mode="full"):
    import cameras.preflight
    import real_nero_grasp.genx_preload as preload
    import real_nero_grasp.planning_process as planning

    args = NS(save_dir=str(tmp_path / "workflow"), phase="grasp", execute=True,
              target_class="bottle", grasp_generator="graspgenx",
              genx_adapter_collect=collect, genx_training_log_mode=mode)
    events = []

    @contextmanager
    def arm_context():
        events.append("arm_enter")
        try:
            # It has no arm API: result confirmation must not read feedback or
            # issue commands after shutdown/disconnection.
            yield object()
        finally:
            events.append("shutdown")

    def workflow(_args):
        with arm_context() as arm:
            scene = args._genx_training_run.begin(args, arm, "target")
            entry = add_variant(scene, closed=closed)
            # The actual grasp workflow also restores this before returning.
            args._genx_training_scene = None
            if action is not None:
                action(args, scene, entry)
            return GraspAttemptResult(GraspAttemptStatus.EXECUTION_FAILED, True, DETAIL)

    finalize = runtime.finalize_experiment_log

    def save_result(*values, **options):
        events.append("finalize")
        return finalize(*values, **options)

    monkeypatch.setattr(runtime, "parse_args", lambda: args)
    monkeypatch.setattr(cameras.preflight, "grasp_preflight", lambda _: None)
    monkeypatch.setattr(runtime, "run_single_grasp", workflow)
    monkeypatch.setattr(preload, "close_graspgenx_preload", lambda _: events.append("preload_closed"))
    monkeypatch.setattr(planning, "close_planning_process", lambda: events.append("planner_closed"))
    monkeypatch.setattr(runtime, "finalize_experiment_log", save_result)
    return args, events


def saved(args, scene_index=0):
    scene = args._genx_training_run.scenes[scene_index]
    meta = json.loads((scene.path / "scene_meta.json").read_text())
    rows = json.loads((scene.path / "refined_grasps.json").read_text())
    result = json.loads((scene.path.parent / "experiment_result.json").read_text())
    return meta, rows, result


@pytest.mark.parametrize("mode", ["full", "compact"])
@pytest.mark.parametrize("answer,expected", [("s", True), ("f", False), ("u", None)])
def test_hold_failure_prompts_after_shutdown_before_final_save(
    monkeypatch, tmp_path, mode, answer, expected,
):
    args, events = cli_session(monkeypatch, tmp_path, mode=mode)
    responses = iter([answer, "slipped"])

    def input_result(_prompt):
        assert events[-1] in {"planner_closed", "physical_input"}
        assert "shutdown" in events and "finalize" not in events
        events.append("physical_input")
        return next(responses)

    monkeypatch.setattr("builtins.input", input_result)
    assert runtime.main() == 2
    meta, rows, result = saved(args)
    assert rows[0]["physical_grasp_success"] is expected
    observation = rows[0]["physical_observation"]
    assert observation["source"] == "operator_post_shutdown"
    assert observation["reason"] == ("slipped" if answer == "f" else None)
    assert meta["counts"]["physical_success"] == (expected is True)
    assert meta["counts"]["physical_unknown"] == (expected is None)
    assert result["outcome"]["status"] == meta["run_outcome"]["status"] == "execution_failed"
    assert result["outcome"]["detail"] == DETAIL
    assert events.index("shutdown") < events.index("physical_input") < events.index("finalize")
    jsonl = args._genx_training_run.root.parent / "experiment_results.jsonl"
    assert len(jsonl.read_text().splitlines()) == 1
    if mode == "compact":
        assert not Path(args.save_dir).exists()  # Temporary files cleaned after confirmation.


@pytest.mark.parametrize("exception,exit_code,status", [
    (ControlledMotionStopTriggered("runtime soft stop"), 2, "controlled_motion_stop"),
    (SafetyStopTriggered("safety guard"), 3, "safety_stop"),
    (KeyboardInterrupt(), 130, "keyboard_interrupt"),
    (RuntimeError("feedback error"), None, "internal_error"),
])
def test_post_close_exception_keeps_original_exit_and_records_human_success(
    monkeypatch, tmp_path, exception, exit_code, status,
):
    def action(*_):
        raise exception

    args, events = cli_session(monkeypatch, tmp_path, action=action)

    def input_result(_prompt):
        assert "shutdown" in events
        return "s"

    monkeypatch.setattr("builtins.input", input_result)
    if exit_code is None:
        with pytest.raises(RuntimeError, match="feedback error"):
            runtime.main()
    else:
        assert runtime.main() == exit_code
    meta, rows, result = saved(args)
    assert rows[0]["physical_grasp_success"] is True
    assert meta["counts"]["physical_success"] == 1
    assert result["outcome"]["status"] == status
    assert result["outcome"]["exception_type"] == type(exception).__name__


@pytest.mark.parametrize("confirmed", ["success", "failure", "unknown"])
def test_already_confirmed_outcome_is_never_prompted_again(monkeypatch, tmp_path, confirmed):
    def action(args, scene, entry):
        scene.execution("physical_result", dict(result=confirmed, source="operator_post_grasp"))

    args, _ = cli_session(monkeypatch, tmp_path, action=action)
    prompt = Mock(side_effect=AssertionError("do not prompt twice"))
    monkeypatch.setattr("builtins.input", prompt)
    assert runtime.main() == 2
    manual.complete_pending_physical_results(args)
    prompt.assert_not_called()
    assert saved(args)[1][0]["physical_observation"]["source"] == "operator_post_grasp"


@pytest.mark.parametrize("closed,collect", [(False, True), (True, False)])
def test_no_prompt_before_closing_or_outside_adapter_collection(monkeypatch, tmp_path, closed, collect):
    args, _ = cli_session(monkeypatch, tmp_path, closed=closed, collect=collect)
    prompt = Mock(side_effect=AssertionError("no eligible closure"))
    monkeypatch.setattr("builtins.input", prompt)
    assert runtime.main() == 2
    prompt.assert_not_called()
    assert saved(args)[1][0].get("physical_observation") is None


def test_changed_selection_does_not_relabel_an_unexecuted_variant(monkeypatch, tmp_path):
    def action(args, scene, entry):
        add_variant(scene, closed=False)

    args, _ = cli_session(monkeypatch, tmp_path, action=action)
    monkeypatch.setattr("builtins.input", lambda _: "s")
    assert runtime.main() == 2
    meta, rows, _ = saved(args)
    assert rows[0]["physical_grasp_success"] is True
    assert rows[1]["physical_grasp_success"] is None
    assert rows[1].get("physical_observation") is None
    assert meta["selected_variant_id"] == rows[1]["variant_id"]


@pytest.mark.parametrize("normal_prompt", [False, True])
def test_cancelled_prompt_saves_unknown_without_reprompt_or_losing_finalization(
    monkeypatch, tmp_path, normal_prompt,
):
    def action(args, *_):
        if normal_prompt:
            manual.prompt_physical_grasp_result(args)

    args, _ = cli_session(monkeypatch, tmp_path, action=action)
    prompt = Mock(side_effect=KeyboardInterrupt)
    monkeypatch.setattr("builtins.input", prompt)
    assert runtime.main() == (130 if normal_prompt else 2)
    prompt.assert_called_once()
    meta, rows, result = saved(args)
    assert rows[0]["physical_grasp_success"] is None
    assert rows[0]["physical_observation"]["reason"] == "operator_cancelled_result_prompt"
    assert meta["counts"]["physical_unknown"] == 1
    assert result["outcome"]["status"] == ("keyboard_interrupt" if normal_prompt else "execution_failed")


def test_eof_records_unknown_once(monkeypatch, tmp_path):
    args, _ = cli_session(monkeypatch, tmp_path)
    prompt = Mock(side_effect=EOFError)
    monkeypatch.setattr("builtins.input", prompt)
    assert runtime.main() == 2
    manual.complete_pending_physical_results(args)
    prompt.assert_called_once()
    meta, rows, _ = saved(args)
    assert rows[0]["physical_grasp_success"] is None
    assert rows[0]["physical_observation"]["source"] == "physical_result_input_eof"
    assert meta["counts"]["physical_unknown"] == 1


def test_each_closed_scene_gets_its_own_outcome(monkeypatch, tmp_path):
    def action(args, scene, entry):
        other = args._genx_training_run.begin(args, object(), "second_target")
        add_variant(other)

    args, _ = cli_session(monkeypatch, tmp_path, action=action)
    responses = iter(["f", "slipped", "s"])
    monkeypatch.setattr("builtins.input", lambda _: next(responses))
    assert runtime.main() == 2
    assert saved(args, 0)[1][0]["physical_grasp_success"] is False
    assert saved(args, 1)[1][0]["physical_grasp_success"] is True


def test_recording_failure_does_not_mask_the_original_exception(monkeypatch, tmp_path):
    def action(args, scene, entry):
        monkeypatch.setattr(scene, "execution", Mock(side_effect=OSError("record unavailable")))
        raise RuntimeError("original feedback error")

    args, _ = cli_session(monkeypatch, tmp_path, action=action)
    monkeypatch.setattr("builtins.input", lambda _: "s")
    with pytest.raises(RuntimeError, match="original feedback error"):
        runtime.main()
    assert saved(args)[2]["outcome"]["status"] == "internal_error"
