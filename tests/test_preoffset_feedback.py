import io
import json
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from real_nero_grasp import collision, manual_genx_collection as manual
from real_nero_grasp.gripper_geometry import _FingerCAD
from real_nero_grasp.preoffset_feedback import (
    HIGHLIGHT_COLOR, CollisionHighlights, capture_collision_highlights, highlight_colors,
)
from real_nero_grasp.types import MotionCollisionContext, MotionSafetyScene, PlanNotExecutable
from real_nero_grasp.visualization import get_o3d


def test_failed_sweep_reports_blocking_cloud_without_changing_decision():
    points = np.array([[.011, 0., 0.], [.012, 0., 0.], [.050, 0., 0.]])
    scene = MotionSafetyScene(points, points, np.empty((0, 3)))
    ctx = MotionCollisionContext(scene, "free_open")
    args = SimpleNamespace(motion_path_min_clearance=.005, table_guard_enable=False)
    capsule = (np.zeros(3), np.zeros(3), .010, "urdf_link1")
    with mock.patch.object(collision, "_motion_robot_capsules", return_value=[capsule]):
        plain = collision._motion_joint_path_metrics(np.zeros(7), np.zeros(7), ctx, args)
        with capture_collision_highlights(args) as feedback:
            with pytest.raises(collision.UnsafeMotionTarget):
                collision.validate_motion_joint_path(np.zeros(7), np.zeros(7), ctx, args, "blocked")
            shown = collision._motion_joint_path_metrics(np.zeros(7), np.zeros(7), ctx, args)
    assert shown["margin"] == plain["margin"]
    assert "collision_points_base" not in plain
    assert len(feedback.points) == 2
    assert np.all(feedback.points[:, 0] < .015)
    assert not hasattr(args, "_preoffset_collision_feedback")


def test_cad_highlights_only_points_below_the_actual_surface_margin():
    o3d = get_o3d()
    cad = _FingerCAD(o3d, o3d.geometry.TriangleMesh.create_box(.02, .02, .02), np.eye(4))
    points = np.array([[.019, .01, .01], [.022, .01, .01], [.040, .01, .01]])
    np.testing.assert_array_equal(cad.violating_indices(points, np.eye(4), .003), [0, 1])


def test_highlights_are_bounded_and_nested_capture_restores_previous_collector():
    args = SimpleNamespace()
    with capture_collision_highlights(args) as first:
        with capture_collision_highlights(args) as second:
            points = np.column_stack([np.arange(12000) * .003, np.zeros((12000, 2))])
            second.record(dict(margin=-1, collision_points_base=points))
            assert len(second.points) == 4096
            second.record(dict(margin=-1))  # IK/constraint failures have no observed obstacle.
        assert args._preoffset_collision_feedback is first
    assert not hasattr(args, "_preoffset_collision_feedback")


def test_original_cloud_colors_return_when_collision_highlight_clears():
    points = np.array([[0., 0., 0.], [.020, 0., 0.]])
    colors = np.array([[.2, .4, .6], [.3, .5, .7]])
    highlighted = highlight_colors(points, colors, [[.001, 0., 0.]])
    np.testing.assert_allclose(highlighted[0], HIGHLIGHT_COLOR)
    np.testing.assert_allclose(highlighted[1], colors[1])
    np.testing.assert_allclose(highlight_colors(points, colors, []), colors)
    assert not np.shares_memory(highlighted, colors)


def test_viewer_applies_and_clears_buffered_highlights_without_moving_camera(tmp_path, monkeypatch):
    from tools import live_preoffset_viewer as viewer

    o3d = get_o3d()
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector([[0., 0., 0.], [.050, 0., 0.]])
    colors = np.array([[.2, .4, .6], [.3, .5, .7]])
    cloud.colors = o3d.utility.Vector3dVector(colors)
    cloud_path, mesh_path = tmp_path / "scene.ply", tmp_path / "gripper.obj"
    o3d.io.write_point_cloud(str(cloud_path), cloud)
    o3d.io.write_triangle_mesh(str(mesh_path), o3d.geometry.TriangleMesh.create_box(.02, .02, .02))
    payload = dict(T_base_asset=np.eye(4).tolist(), T_base_tcp=np.eye(4).tolist(),
                   pre_xyz=[0., 0., .05], collision_points_base=[])
    config = tmp_path / "viewer.json"
    config.write_text(json.dumps(dict(scene_ply=str(cloud_path), gripper_obj=str(mesh_path), initial=payload)))
    class Visualizer:
        def __init__(self):
            self.updated_colors, self.added, self.removed = [], [], []
            self.reset_count = 0
            self.destroyed = False
        def create_window(self, **_kw): pass
        def add_geometry(self, geometry, **kw): self.added.append((geometry, kw))
        def remove_geometry(self, geometry, **kw): self.removed.append((geometry, kw))
        def update_geometry(self, geometry):
            if isinstance(geometry, o3d.geometry.PointCloud):
                self.updated_colors.append(np.asarray(geometry.colors).copy())
        def reset_view_point(self, _value): self.reset_count += 1
        def poll_events(self): return True
        def update_renderer(self): pass
        def destroy_window(self): self.destroyed = True
    vis = Visualizer()
    monkeypatch.setattr(viewer.o3d.visualization, "Visualizer", lambda: vis)
    monkeypatch.setattr(sys, "argv", ["viewer", str(config)])
    read_fd, write_fd = os.pipe()
    try:
        with os.fdopen(read_fd, "r") as stream:
            monkeypatch.setattr(sys, "stdin", stream)
            os.write(write_fd, (json.dumps({**payload, "collision_points_base": [[0., 0., 0.]]})
                                + "\n" + json.dumps(payload) + "\nQUIT\n").encode())
            viewer.main()
    finally:
        os.close(write_fd)
    assert any(c.shape == (2, 3) and np.allclose(c[0], HIGHLIGHT_COLOR) for c in vis.updated_colors)
    np.testing.assert_allclose(vis.updated_colors[-1], colors, atol=.003)  # PLY RGB quantization.
    assert vis.reset_count == 1 and vis.destroyed
    assert vis.added[-1][1] == vis.removed[-1][1] == dict(reset_bounding_box=False)


class FakeWidget:
    def __init__(self, parent=None, **options):
        self.parent = parent
        self.options = options
        self.children = []
        self.grid_options = None
        self.rows, self.columns = {}, {}
        self.pack_propagation = self.grid_propagation = True
        if parent is not None:
            parent.children.append(self)
        else:
            self.geometry_value = None
            self.resizable_value = None
            self.snapshots = []
            self.actions = []

    def pack(self, **options):
        self.pack_options = options

    def grid(self, **options):
        self.grid_options = options

    def pack_propagate(self, value):
        self.pack_propagation = value

    def grid_propagate(self, value):
        self.grid_propagation = value

    def rowconfigure(self, row, **options):
        self.rows[row] = options

    def columnconfigure(self, column, **options):
        self.columns[column] = options

    def configure(self, **options):
        self.options.update(options)

    def title(self, title):
        self.title_value = title

    def geometry(self, value):
        self.geometry_value = value

    def resizable(self, *value):
        self.resizable_value = value

    def protocol(self, *args):
        pass

    def update(self):
        pass

    def update_idletasks(self):
        pass

    def quit(self):
        pass

    def destroy(self):
        pass

    def widgets(self):
        return [self, *(descendant for child in self.children for descendant in child.widgets())]

    def mainloop(self):
        widgets = self.widgets()
        labels = [w.options["textvariable"].value for w in widgets if "textvariable" in w.options]
        buttons = [w for w in widgets if "command" in w.options]
        self.snapshots.append(dict(labels=labels, layout=[w.grid_options.copy() for w in buttons],
                                   states=[w.options.get("state") for w in buttons]))
        wanted = self.actions.pop(0)
        button = next(w for w in buttons if w.options["text"].startswith(wanted))
        assert button.options["state"] == "normal"
        button.options["command"]()


class FakeVar:
    def __init__(self, _root):
        self.value = ""

    def set(self, value):
        self.value = value


@pytest.mark.parametrize("blocked_points", [[], [[.1, .2, .3], [.102, .2, .3]]])
def test_virtual_editor_keeps_layout_hides_reason_and_sends_cloud_highlights(monkeypatch, blocked_points):
    window = FakeWidget()
    window.actions = ["验证当前姿态", "虚拟 接近 +", "验证当前姿态", "重开 3D", "放弃"]
    tkinter = SimpleNamespace(Tk=lambda: window, Frame=FakeWidget, Label=FakeWidget,
                              Button=FakeWidget, StringVar=FakeVar, TclError=RuntimeError)
    monkeypatch.setitem(sys.modules, "tkinter", tkinter)
    monkeypatch.setattr("real_nero_grasp.graspgenx_integration.canonical_to_tcp", lambda _: np.eye(4))
    mesh = get_o3d().geometry.TriangleMesh.create_box(.02, .02, .02)
    monkeypatch.setattr("real_nero_grasp.graspgenx_integration.open_gripper_mesh", lambda _: mesh)
    monkeypatch.setattr(manual, "grasp_to_tcp_poses", lambda *_a, **_k: (np.zeros(6),) * 3)
    monkeypatch.setattr(manual, "selected_mesh_table_clearance", lambda *_: .020)
    monkeypatch.setattr("real_nero_grasp.ik_solver._solve_ik_solutions_for_flange_pose", lambda *_a, **_k: [np.zeros(7)])
    processes = []
    original_launch = subprocess.Popen
    def launch(command, *_a, **_k):
        if not any(str(item).endswith("live_preoffset_viewer.py") for item in command):
            return original_launch(command, *_a, **_k)
        process = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None,
                                  wait=lambda **_k: None, terminate=lambda: None)
        processes.append(process)
        return process
    monkeypatch.setattr("subprocess.Popen", launch)
    failure = "SECRET_REASON_" * 100
    calls = []
    def plan(*args, **_kwargs):
        calls.append(True)
        assert all(w.options.get("state") == "disabled" for w in window.widgets() if "command" in w.options)
        cfg = args[8]
        cfg._preoffset_collision_feedback.record(dict(margin=-.002, collision_points_base=blocked_points))
        if len(calls) == 1:
            raise PlanNotExecutable(failure)
        return SimpleNamespace(before_close=[SimpleNamespace(joints=np.zeros(7))], start_joints=np.zeros(7))
    args = SimpleNamespace(tcp_offset=[.165, 0., -.025, 0., 0., 0.],
                           tool_approach_axis="x", tcp_gripper_width_axis="z", post_grasp_hold_joints_deg=None)
    result = manual.virtual_preoffset_window(
        SimpleNamespace(get_joint_angles=lambda: np.zeros(7)), args,
        [dict(grasp=SimpleNamespace(), generator_index=7, generator_score=.9)],
        None, None, np.eye(4), np.zeros(6), "test", SimpleNamespace(plan_up_and_over_grasp_sequence=plan),
        initial_reason=failure)
    assert result is None
    assert window.geometry_value == "700x740" and window.resizable_value == (False, False)
    for snapshot in window.snapshots:
        assert "SECRET_REASON" not in snapshot["labels"][-1]
        assert snapshot["layout"] == window.snapshots[0]["layout"]
    assert "未通过" in window.snapshots[1]["labels"][-1]
    assert "待验证" in window.snapshots[2]["labels"][-1]
    assert "全部通过" in window.snapshots[3]["labels"][-1]
    assert not hasattr(args, "_preoffset_collision_feedback")
    check_frame = window.children[1]
    assert check_frame.options["height"] == 144 and not check_frame.grid_propagation
    assert not window.children[0].pack_propagation
    messages = [json.loads(line) for p in processes for line in p.stdin.getvalue().splitlines() if line != "QUIT"]
    if blocked_points:
        assert any(message["collision_points_base"] for message in messages)
    else:
        assert all(not message["collision_points_base"] for message in messages)
    # The subsequent edit, success and reopened viewer never retain stale marks.
    assert messages[-1]["collision_points_base"] == []
