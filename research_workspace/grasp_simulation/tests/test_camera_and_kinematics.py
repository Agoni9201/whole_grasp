"""Round 1 checks against the sibling hardware checkout and its measured RGB-D profile."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

# Select the offscreen backend before importing MuJoCo. Allow an explicit override.
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import yaml


ROOT = Path(__file__).resolve().parents[1]
HARDWARE = ROOT.parent / "whole_grasp_latest"
CONFIG = HARDWARE / "config"
PIPELINE = yaml.safe_load((CONFIG / "pipeline_orbbec.yaml").read_text())
WRIST = PIPELINE["wrist_camera"]
SCENE = ROOT / "manipulator_grasp/assets/scenes/scene_nero_base.xml"
CAMERA = "orbbec_wrist_cam"
GL_TO_OPTICAL = np.diag([1., -1., -1., 1.])


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(SCENE))


def pose(position, orientation):
    transform = np.eye(4)
    transform[:3, :3] = orientation.reshape(3, 3)
    transform[:3, 3] = position
    return transform


def test_base_scene(model):
    robot_xml = SCENE.parent / "../agilex_nero/mjcf/nero7.xml"
    scene_files = [node.attrib["file"] for node in ET.parse(SCENE).iter() if "file" in node.attrib]
    assert [(SCENE.parent / path).resolve() for path in scene_files] == [robot_xml.resolve()]
    mesh_dir = robot_xml.parent.parent / "nero_description/meshes"
    for node in ET.parse(robot_xml).iter():
        if "file" in node.attrib:
            assert node.tag == "mesh"
            assert (robot_xml.parent / node.attrib["file"]).resolve().parent == mesh_dir.resolve()

    assert model.ncam == 1
    assert model.camera(CAMERA).bodyid.item() == model.body("nero_link7").id
    assert model.nlight >= 1
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    base = data.body("nero_base")
    np.testing.assert_allclose(base.xpos, [0.94, 0.6, 0.745])
    table = data.geom("tabletop")
    normal_world = table.xmat.reshape(3, 3)[:, 2]
    surface = table.xpos + model.geom("tabletop").size[2] * normal_world
    normal_base = base.xmat.reshape(3, 3).T @ normal_world
    plane = np.r_[normal_base, normal_world @ (base.xpos - surface)]
    np.testing.assert_allclose(plane, PIPELINE["grasp"]["table_plane"], rtol=0, atol=1e-10)


def test_camera_fk_at_ten_joint_configurations(model, monkeypatch):
    monkeypatch.syspath_prepend(str(HARDWARE))
    from real_nero_grasp.collision import _urdf_chain_geometry
    from real_nero_grasp.paths import DEFAULT_IK_URDF

    args = SimpleNamespace(ik_urdf=DEFAULT_IK_URDF, ik_base_link="base_link", ik_tip_link="link7")
    assert Path(DEFAULT_IK_URDF).is_relative_to(HARDWARE)
    calibration = json.loads((CONFIG / WRIST["grasp_calib_json"]).read_text())
    assert (calibration["parent_frame"], calibration["child_frame"]) == ("flange", "camera_color_optical_frame")
    flange_optical = np.array(calibration["matrix_4x4"])
    joints = [model.joint(f"joint{i}") for i in range(1, 8)]
    q_addresses = [j.qposadr.item() for j in joints]
    lo, hi = np.array([j.range for j in joints]).T
    data = mujoco.MjData(model)
    pos_errors, angle_errors = [], []
    for q in np.random.default_rng(20261126).uniform(lo, hi, size=(10, 7)):
        data.qpos[q_addresses] = q
        mujoco.mj_forward(model, data)
        base = data.body("nero_base")
        camera = data.camera(CAMERA)
        measured = np.linalg.inv(pose(base.xpos, base.xmat)) @ pose(camera.xpos, camera.xmat) @ GL_TO_OPTICAL
        # Independent hardware FK, evaluated from the real pipeline's URDF at the same q.
        _, base_flange = _urdf_chain_geometry(q, args)
        expected = base_flange @ flange_optical
        pos_errors.append(np.linalg.norm(measured[:3, 3] - expected[:3, 3]))
        angle_errors.append(Rotation.from_matrix(expected[:3, :3].T @ measured[:3, :3]).magnitude())

    print(f"10 q: max translation error = {max(pos_errors):.9e} m, "
          f"max rotation error = {max(angle_errors):.9e} rad")
    assert max(pos_errors) < 1e-5
    assert max(angle_errors) < 1e-4


def test_offscreen_aligned_rgbd(model, monkeypatch):
    monkeypatch.syspath_prepend(str(HARDWARE))
    from tools.real_nero_point_test import DEFAULT_INITIAL_JOINT_DEG

    width, height = WRIST["width"], WRIST["height"]
    assert (width, height) == (1280, 720)
    reference = json.loads((CONFIG / WRIST["self_mask_calibration"]).read_text())
    assert all(reference["profile"][key] == WRIST[key] for key in ("serial", "width", "height"))
    k = reference["intrinsics"]
    data = mujoco.MjData(model)
    for i, angle in enumerate(np.deg2rad(DEFAULT_INITIAL_JOINT_DEG), start=1):
        data.joint(f"joint{i}").qpos[:] = angle
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        renderer.update_scene(data, camera=CAMERA)
        # Recover OpenCV K from the actual GL frustum (pixel centers at integer indices).
        cam = renderer.scene.camera[0]
        span_x = 2 * cam.frustum_width
        span_y = cam.frustum_top - cam.frustum_bottom
        rendered_k = [width * cam.frustum_near / span_x, height * cam.frustum_near / span_y,
                      width * (0.5 - cam.frustum_center / span_x) - 0.5,
                      height * cam.frustum_top / span_y - 0.5]
        np.testing.assert_allclose(rendered_k, [k[key] for key in ("fx", "fy", "cx", "cy")],
                                   rtol=0, atol=1e-3)
        rgb = renderer.render()
        renderer.enable_depth_rendering()
        depth = renderer.render()

    assert rgb.shape == (height, width, 3) and rgb.dtype == np.uint8 and np.ptp(rgb) > 0
    assert depth.shape == (height, width) and depth.dtype == np.float32
    assert np.isfinite(depth).all() and depth.min() > 0

    # Three visible tabletop pixels at the hardware home pose have known axial depth in metres.
    tabletop = data.body("table")
    normal = tabletop.xmat.reshape(3, 3)[:, 2]
    camera = data.camera(CAMERA)
    world_optical = camera.xmat.reshape(3, 3) @ GL_TO_OPTICAL[:3, :3]
    for u, v in ((280, 200), (640, 360), (1000, 400)):
        ray = world_optical @ [(u - k["cx"]) / k["fx"], (v - k["cy"]) / k["fy"], 1.]
        expected_z = normal @ (tabletop.xpos - camera.xpos) / (normal @ ray)
        assert depth[v, u] == pytest.approx(expected_z, abs=2e-4)
    print(f"RGB {rgb.shape} {rgb.dtype}, depth {depth.shape} {depth.dtype}, "
          f"finite = {np.isfinite(depth).sum()}/{depth.size}")
