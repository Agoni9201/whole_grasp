"""Acceptance for the hardware proxies. All labels below come from simulated contact dynamics."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_backend.arm import SimNeroGraspArm
from sim_backend.camera import SimWristCamera
from sim_backend.env import ASSETS, HOME_Q, SDK_TCP, NeroSimEnv, as_transform
from sim_backend.ik import NeroIK, UnreachablePose
from sim_backend.scenes import FAMILIES, SimSceneManager
import mujoco as mj


def pose_error(actual, expected):
    return (1000 * np.linalg.norm(actual[:3, 3] - expected[:3, 3]),
            np.rad2deg(Rotation.from_matrix(actual[:3, :3].T @ expected[:3, :3]).magnitude()))


@pytest.mark.parametrize("family", FAMILIES)
def test_seeded_layout_and_settling(family):
    manager = SimSceneManager()
    max_speed = max_spin = max_penetration = 0.
    layouts = []
    counts = set()
    for seed in (0, 2, 4):
        for table in ("horizontal", "tilted"):
            env = manager.build(family, seed, table=table)
            other = manager.build(family, seed, table=table, q_init=HOME_Q + .02)
            m = env.model
            assert m.opt.solver == mj.mjtSolver.mjSOL_NEWTON and m.opt.cone == mj.mjtCone.mjCONE_ELLIPTIC
            assert m.opt.noslip_iterations == 20 and m.narena >= 256 * 1024**2
            np.testing.assert_allclose(other.data.qpos[other.q_indices], HOME_Q + .02)
            assert env.object_names == other.object_names
            for name in env.object_names:
                np.testing.assert_array_equal(env.data.joint(name+"_free").qpos,
                                              other.data.joint(name+"_free").qpos)
            if table == "horizontal":
                np.testing.assert_allclose(env.table_plane_base, [0, 0, 1, .005])
                layouts.append(env.body_position_base("target"))
            counts.add(len(env.object_names))
            env.advance(1.)
            positions = np.stack([env.body_position_base(n) for n in env.object_names])
            for _ in range(5):
                env.advance(.1)
                for i, name in enumerate(env.object_names):
                    vel = env.data.joint(name+"_free").qvel
                    max_speed = max(max_speed, np.linalg.norm(vel[:3]))
                    max_spin = max(max_spin, np.linalg.norm(vel[3:]))
                    assert np.linalg.norm(env.body_position_base(name)-positions[i]) < .0002
                    support = "block" if name == "apple" else "table"
                    assert m.body(support).id in env.contact_partners(m.body(name).id)
                max_penetration = max(max_penetration, max(-c.dist for c in env.data.contact))
            assert np.all(env.data.warning.number == 0)
    assert not np.allclose(layouts[0], layouts[-1])
    assert max_speed < .0002 and max_spin < .005 and max_penetration < .001
    if family == "clutter_multi":
        assert counts == {3, 4, 5}
    print(f"{family}: max settle speed {max_speed*1000:.3f} mm/s, spin {max_spin:.5f} rad/s, "
          f"penetration {max_penetration*1000:.3f} mm")


def test_occlusion_from_canonical_wrist_pose():
    visible = {}
    for family in FAMILIES[:3]:
        env = SimSceneManager().build(family, 4)
        env.advance(.8)
        with SimWristCamera(env, width=640, height=360) as camera:
            frame = camera.read()
        visible[family] = frame.seg_body_ids == env.model.body("target").id
        if family == "corridor_occluded":
            # Open-jaw centers at +/-50 mm intersect the two elevated rail footprints.
            tcp = env.body_position_base("target")
            for name, sign in (("left", 1), ("right", -1)):
                geom = env.data.geom(name + "_geom")
                size = env.model.geom(name + "_geom").size
                point = tcp + [0., sign*.05, .035]
                world_point = env.T_world_base[:3, :3] @ point + env.T_world_base[:3, 3]
                local = geom.xmat.reshape(3, 3).T @ (world_point - geom.xpos)
                assert (np.abs(local) < size).all()
    fractions = [mask.sum()/visible["single_clear"].sum() for mask in visible.values()]
    assert .1 < fractions[1] < .85 and .5 < fractions[2] <= 1.
    assert not np.any(visible["single_side_occluded"] & ~visible["single_clear"])
    side_view = HOME_Q.copy()
    side_view[0] -= .65
    mask_pair = []
    for family in ("single_clear", "single_side_occluded"):
        env = SimSceneManager().build(family, 4, q_init=side_view)
        env.advance(.8)
        with SimWristCamera(env, width=640, height=360) as camera:
            mask_pair.append(camera.read().seg_body_ids == env.model.body("target").id)
    assert mask_pair[0].any()
    np.testing.assert_array_equal(*mask_pair)
    print(f"Wrist target visible area relative to clear: side {fractions[1]:.1%}, "
          f"corridor {fractions[2]:.1%}, alternate side view 100%")


def test_multiseed_ik_across_joint_limits():
    env = NeroSimEnv()
    solver = NeroIK(env)
    errors = []
    for q in np.random.default_rng(20261204).uniform(env.lower, env.upper, (32, 7)):
        desired = env.T_base_tcp(q)
        found = solver.solve(desired)
        errors.append(pose_error(env.T_base_tcp(found), desired))
    mm, deg = np.max(errors, axis=0)
    assert mm < 1 and deg < .5
    print(f"32 joint-range FK-to-IK targets: max {mm:.4f} mm, {deg:.5f} deg")


@pytest.mark.parametrize("direction", [-1, 1])
def test_measured_joint_limit_overshoot(direction):
    env = NeroSimEnv()
    arm, solver = SimNeroGraspArm(env), NeroIK(env)
    at_limit = HOME_Q.copy()
    at_limit[6] = (env.lower if direction < 0 else env.upper)[6]
    measured = at_limit.copy()
    measured[6] += direction * .02
    env.data.qpos[env.q_indices] = measured
    pose = env.T_base_tcp(at_limit)

    np.testing.assert_array_equal(arm.get_joint_angles(), at_limit)
    np.testing.assert_array_equal(solver.solve(pose), at_limit)
    np.testing.assert_array_equal(solver.solve(pose, measured), at_limit)
    np.testing.assert_array_equal(env.data.qpos[env.q_indices], measured)
    with pytest.raises(ValueError, match="inside Nero limits"):
        arm.move_joints(measured)

    goal = at_limit.copy()
    goal[6] -= direction * .10
    mj.mj_forward(env.model, env.data)
    np.testing.assert_allclose(arm.move_joints(goal), goal, atol=.01, rtol=0)

    measured[6] += direction * 1e-6
    env.data.qpos[env.q_indices] = measured
    with pytest.raises(ValueError, match="Measured joints exceed limits"):
        solver.solve(pose)
    with pytest.raises(RuntimeError, match="Measured joints exceed limits"):
        arm.move_joints(goal)


def test_physical_ik_and_arm_contract():
    env = NeroSimEnv()
    solver = NeroIK(env)
    max_mm = max_deg = 0.
    with SimNeroGraspArm(env) as arm:
        np.testing.assert_allclose(as_transform(arm.get_flange_pose()), env.T_base_link7(), atol=1e-14)
        np.testing.assert_allclose(env.T_link7_tcp, as_transform(SDK_TCP))
        for frame, offset in (("link7", SDK_TCP), ("tcp", [.15, .012, -.03, .03, .02, -.04])):
            arm.set_tcp_offset(offset)
            q_goal = HOME_Q + np.array([.16, .21, -.15, .18, -.05, .10, -.16])
            if frame == "tcp":
                q_goal[:3] += [.08, -.11, .10]
            fk = env.T_base_link7 if frame == "link7" else env.T_base_tcp
            desired = fk(q_goal)
            before = env.data.qpos.copy()
            q = solver.solve(desired, frame=frame)
            np.testing.assert_array_equal(before, env.data.qpos)
            assert np.all((env.lower <= q) & (q <= env.upper))
            arm.move_joint_waypoints([(arm.get_joint_angles()+q)/2, q])
            mm, deg = pose_error(fk(), desired)
            max_mm, max_deg = max(max_mm, mm), max(max_deg, deg)
            np.testing.assert_allclose(as_transform(arm.get_tcp2flange_pose(arm.get_tcp_pose())),
                                      env.T_base_link7(), atol=1e-12)
        with pytest.raises(UnreachablePose):
            solver.solve([3, 0, 1, 0, 0, 0])
        with pytest.raises(ValueError):
            arm.move_joints(env.upper + .001)
    assert max_mm < 1 and max_deg < .5
    print(f"IK + actuator tracking: max {max_mm:.4f} mm, {max_deg:.5f} deg; unreachable rejected")


@pytest.mark.parametrize("target_object, force", [("box", .50), ("apple", .75)])
def test_real_two_finger_lift_and_hold(target_object, force):
    env = SimSceneManager().build("single_clear", 0, target_object=target_object)
    env.advance(1.)
    pads = [env.model.geom(f"gripper_link{i}__collision") for i in (1, 2)]
    for pad in pads:
        assert pad.condim == 6
        np.testing.assert_allclose(pad.friction, [2.2, .05, .01])
    solver, arm = NeroIK(env), SimNeroGraspArm(env, gripper_max_force=force)
    arm.open_gripper(.10, force)
    start = env.body_position_base("target")
    assert not env.check_lift_hold_success("target", start[2])
    tcp = np.eye(4)
    # SDK +X is the approach axis and +Z is the jaw axis, all poses in base_link.
    tcp[:3, :3] = [[0, 1, 0], [0, 0, -1], [-1, 0, 0]]
    for dz in (.10, 0.):
        tcp[:3, 3] = start + [0, 0, dz]
        arm.move_joints(solver.solve(tcp))
    result = arm.close_gripper(0., force)
    assert result.contact_detected and 0 < result.force <= force
    assert env.check_two_finger_contact("target")
    target_geom = env.model.geom("target_geom").id
    for pad in pads:
        contacts = [contact for contact in env.data.contact if set(contact.geom) == {pad.id, target_geom}]
        assert contacts
        for contact in contacts:
            assert contact.dim == 6
            np.testing.assert_allclose(contact.friction, [2.2, 2.2, .05, .01, .01])
    # Supported contact alone cannot pass, even with a deliberately low height reference.
    assert not env.check_lift_hold_success("target", start[2]-.1)
    tcp[2, 3] += .08
    arm.move_joints(solver.solve(tcp))
    hold_start = env.data.time
    assert env.check_lift_hold_success("target", start[2], lift_dz_m=.075, hold_s=1.)
    duration = env.data.time - hold_start
    dz = env.body_position_base("target")[2]-start[2]
    assert duration == pytest.approx(1.) and abs(dz-.08) < .002
    assert env.check_two_finger_contact("target")
    print(f"P0: two_finger=True, force={result.force:.3f} N, actual lift={dz*1000:.3f} mm, "
          f"hold={duration:.3f} s, Y_phys=True")
    arm.open_gripper(.1, force)
    assert not env.check_lift_hold_success("target", start[2])
    assert abs(env.body_position_base("target")[2] - start[2]) < .003


def test_rgbd_deprojection_and_calibration_noise():
    env = SimSceneManager().build("single_clear", 4)
    env.advance(.8)
    table_id = env.model.body("table").id
    plane = env.table_plane_base
    rms = {}
    frames = []
    for mode in ("clean", "noisy_orbbec"):
        with SimWristCamera(env, mode=mode, noise_seed=11) as camera:
            f = camera.read()
            frames.append(f)
            assert f.rgb.shape == (720, 1280, 3) and f.depth_m.dtype == np.float32
            np.testing.assert_allclose([f.intr.fx, f.intr.fy, f.intr.cx, f.intr.cy],
                                       [691.7088623, 691.9697266, 642.1622314, 366.2967224], atol=1e-4, rtol=0)
            table_mask = f.seg_body_ids == table_id
            cloud = camera.deproject_points_base(f.depth_m, table_mask)
            assert len(cloud) > 600_000
            rms[mode] = 1000*np.sqrt(np.mean((cloud @ plane[:3] + plane[3])**2))
    clean, noisy = frames
    assert 0 < rms["clean"] < 2 and rms["clean"] < rms["noisy_orbbec"] < 3
    np.testing.assert_array_equal(clean.rgb, noisy.rgb)
    np.testing.assert_array_equal(clean.seg_body_ids, noisy.seg_body_ids)
    holes = np.count_nonzero((noisy.depth_m == 0) & (clean.depth_m > 0))
    assert holes > 100
    with SimWristCamera(env, mode="noisy_orbbec", noise_seed=11,
                        extrinsic_perturbation=[.01, 0, 0, 0, 0, 0]) as camera:
        f = camera.read()
        np.testing.assert_array_equal(f.depth_m, noisy.depth_m)
        mask = np.zeros(f.depth_m.shape, bool)
        mask[360, 640] = True
        p = camera.deproject_points_base(f.depth_m, mask)
        nominal = camera.deproject_points_base(f.depth_m, mask, T_base_camera=noisy.T_base_camera)
        np.testing.assert_allclose((p-nominal)[0], .01*noisy.T_base_camera[:3, 0], atol=1e-10)
    print(f"Table RMS: clean={rms['clean']:.4f} mm, noisy={rms['noisy_orbbec']:.4f} mm, "
          f"additional missing pixels={holes}")


def test_exact_geom_and_mesh_surface_samples():
    env = SimSceneManager().build("clutter_multi", 4)
    env.advance(1.)
    # Verify apple points against the original STL triangles, independently of
    # MuJoCo's mesh centering, principal-axis rotation and vertex reindexing.
    dtype = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    mesh = np.fromfile(ASSETS / "fruit/Apple.STL", dtype=dtype, offset=84)["vertices"].astype(float)
    mesh = .00065 * (mesh - [30.884334, 44.632799, 34.924998])
    plane_normal = np.cross(mesh[:, 1]-mesh[:, 0], mesh[:, 2]-mesh[:, 0])
    for name in ("target", "cylinder", "apple"):
        pts = env.get_body_surface_points_base(name)
        np.testing.assert_array_equal(pts, env.get_body_surface_points_base(name))
        assert pts.shape == (2048, 3)
        world = pts @ env.T_world_base[:3, :3].T + env.T_world_base[:3, 3]
        body = env.data.body(name)
        local = (world - body.xpos) @ body.xmat.reshape(3, 3)
        size = env.model.geom(name+"_geom").size
        if name == "target":
            np.testing.assert_allclose((np.abs(local)/size).max(axis=1), 1., atol=1e-9)
        elif name == "cylinder":
            radius = np.linalg.norm(local[:, :2], axis=1)/size[0]
            np.testing.assert_allclose(np.maximum(radius, np.abs(local[:, 2])/size[1]), 1., atol=1e-9)
        else:
            for point in local[:24]:
                delta = point - mesh[:, 0]
                dist = np.abs(np.sum(delta * plane_normal, axis=1))
                candidate = (dist < 2e-7*np.linalg.norm(plane_normal, axis=1))
                tri, normals = mesh[candidate], plane_normal[candidate]
                edges = np.roll(tri, -1, axis=1) - tri
                side = np.sum(np.cross(edges, point-tri)*normals[:, None, :], axis=2)
                assert np.any(np.all(side >= -1e-22, axis=1))
