"""Exercise the diagnostic on simple MuJoCo geometry with known jaw openings."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from diag_guidance import OpenGripperCollision, measure_contact, summarize_mode, mj


def make_collision(target, pos="0 0 0", obstacle_pos="1 0 0"):
    model = mj.MjModel.from_xml_string(f"""
      <mujoco>
        <worldbody>
          <body name="nero_link7">
            <freejoint/>
            <body name="nero_gripper_flange">
              <geom type="sphere" size=".006" pos="0 0 -.065"/>
              <body name="nero_gripper_link1">
                <joint name="gripper_joint1" type="slide" axis="1 0 0" range="0 .05"/>
                <geom type="box" size=".005 .012 .02" pos=".005 0 0"/>
              </body>
              <body name="nero_gripper_link2">
                <joint name="gripper_joint2" type="slide" axis="1 0 0" range="-.05 0"/>
                <geom type="box" size=".005 .012 .02" pos="-.005 0 0"/>
              </body>
            </body>
          </body>
          <body name="table" pos="0 0 -.12">
            <geom type="box" size=".2 .2 .02"/>
          </body>
          <body name="target" pos="{pos}"><freejoint/>{target}</body>
          <body name="obstacle" pos="{obstacle_pos}">
            <freejoint/><geom type="sphere" size=".006"/>
          </body>
        </worldbody>
      </mujoco>""")
    env = SimpleNamespace(model=model, data=mj.MjData(model), object_names=("target", "obstacle"),
                          T_world_base=np.eye(4), T_link7_tcp=np.eye(4))
    return OpenGripperCollision(env)


def grasp_at(collision, z=0.):
    flange = np.eye(4)
    flange[2, 3] = z
    return dict(pose_base_asset=flange @ np.linalg.inv(collision.asset_flange))


def test_wide_sphere():
    collision = make_collision('<geom type="sphere" size=".0375"/>')
    kinematics = mj.mj_kinematics
    openings = []

    def record_kinematics(model, data):
        openings.append((collision.left_qpos[0], collision.right_qpos[0]))
        kinematics(model, data)

    with (
        patch.object(mj, "mj_kinematics", record_kinematics),
        patch.object(mj, "mj_collision", wraps=mj.mj_collision) as collide,
    ):
        row = measure_contact(grasp_at(collision), collision)

    expected = np.linspace(.05, 0., 21)
    np.testing.assert_allclose(openings, np.column_stack((expected, -expected)), atol=1e-12)
    collide.assert_called_once()
    assert row["effective"]
    assert not row["collides"]
    assert (row["w_left"], row["w_right"]) == (37.5, 37.5)
    assert row["centering_error_mm"] == 0.


@pytest.mark.parametrize("offset_mm, openings", [(0., (5., 5.)), (5., (10., 0.)), (-5., (0., 10.))])
def test_narrow_rod(offset_mm, openings):
    collision = make_collision('<geom type="capsule" size=".0052 .015"/>', f"{offset_mm / 1000} 0 0")
    grasp = grasp_at(collision)
    row = measure_contact(grasp, collision)
    assert row["both_jaws_contact"] and row["effective"]
    assert (row["w_left"], row["w_right"]) == openings
    assert row["centering_error_mm"] == 2 * abs(offset_mm)
    info = dict(inference_s=0., load_s=0., wall_s=0.)
    metrics = summarize_mode([row], [grasp], info)
    assert metrics["effective_grasps"] == 1
    assert metrics["centering_error_mean_mm"] == metrics["centering_error_median_mm"] == 2 * abs(offset_mm)


@pytest.mark.parametrize("pos, left", [("0 .10 0", None), (".02 0 0", 25.)])
def test_air_or_one_jaw(pos, left):
    collision = make_collision('<geom type="capsule" size=".0052 .015"/>', pos)
    row = measure_contact(grasp_at(collision), collision)
    assert (row["w_left"], row["w_right"]) == (left, None)
    assert row["centering_error_mm"] is None
    assert not row["collides"] and not row["both_jaws_contact"] and not row["effective"]


def test_shallow_open_target_contact():
    collision = make_collision('<geom type="sphere" size=".0254"/>', ".025 0 0")
    row = measure_contact(grasp_at(collision), collision)
    assert row["collision_depth_mm"]["target"] == pytest.approx(.4)
    assert (row["w_left"], row["w_right"]) == (50., 0.)
    assert not row["initial_target_collision"] and row["effective"]


@pytest.mark.parametrize("target_size, target_pos, obstacle_pos, z, source", [
    (.052, "0 0 0", "1 0 0", 0., "target"),
    (.006, "0 0 -.065", "1 0 0", 0., "target"),
    (.006, "0 0 0", ".055 0 0", 0., "obstacle"),
    (.006, "0 0 -.09", "1 0 0", -.09, "table"),
])
def test_initial_penetration(target_size, target_pos, obstacle_pos, z, source):
    collision = make_collision(f'<geom type="sphere" size="{target_size}"/>', target_pos, obstacle_pos)
    row = measure_contact(grasp_at(collision, z), collision)
    assert row["collision_depth_mm"][source] > .5
    assert row["initial_target_collision"] == (source == "target")
    assert row["collides"] and not row["effective"]
