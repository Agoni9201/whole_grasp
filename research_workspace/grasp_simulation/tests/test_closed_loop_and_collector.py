"""End-to-end Round 3 verification: real CUDA E0/E2/Guidance, NBV closed-loop, Compact v3."""
from pathlib import Path
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from sim_backend import SimSceneManager
from sim_backend.env import HOME_Q
from sim_pipeline.closed_loop import run_trial
from sim_pipeline.common import ADAPTER, HARDWARE, PROJECT
from sim_pipeline.compact_v3_collector import collect
from sim_pipeline.fusion_nbv import fuse
from sim_pipeline.genx_bridge import generate

ROOT = Path(__file__).resolve().parents[1]


def _is_se3(T):
    T = np.asarray(T, dtype=float)
    return (
        T.shape == (4, 4)
        and np.isfinite(T).all()
        and np.allclose(T[3], [0, 0, 0, 1], atol=1e-6)
        and np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-4)
        and np.isclose(np.linalg.det(T[:3, :3]), 1.0, atol=1e-4)
    )


def test_real_cuda_e0_e2_and_zero_guidance_parity():
    env = SimSceneManager().build("single_clear", scene_seed=0, table="tilted")
    env.advance(1.0)
    fused = fuse(env, "single_view", camera_mode="clean", noise_seed=42)
    q = env.data.qpos[env.q_indices].copy()

    c_e0_none, m_e0_none = generate(
        fused.target_points_base, fused.environment_points_base, q,
        env.table_plane_base, fused.T_base_camera,
        generator="E0", guidance_scale=None, seed=42, count=8, passes=1, topk=8,
    )
    c_e0_zero, m_e0_zero = generate(
        fused.target_points_base, fused.environment_points_base, q,
        env.table_plane_base, fused.T_base_camera,
        generator="E0", guidance_scale=0.0, seed=42, count=8, passes=1, topk=8,
    )
    c_e0_guided, m_e0_guided = generate(
        fused.target_points_base, fused.environment_points_base, q,
        env.table_plane_base, fused.T_base_camera,
        generator="E0", guidance_scale=0.15, seed=42, count=8, passes=1, topk=8,
    )
    c_e2, m_e2 = generate(
        fused.target_points_base, fused.environment_points_base, q,
        env.table_plane_base, fused.T_base_camera,
        generator="E2", guidance_scale=0.0, seed=42, count=8, passes=1, topk=8,
    )

    assert "GPU" in m_e0_none["device"] or "cuda" in m_e0_none["device"].lower()
    assert "GPU" in m_e2["device"] or "cuda" in m_e2["device"].lower()
    assert len(c_e0_none) == 8 and len(c_e2) == 8

    for cand in (*c_e0_none, *c_e0_zero, *c_e0_guided, *c_e2):
        assert _is_se3(cand["pose_base_asset"])
        assert np.isfinite(cand["genx_score"])

    # Zero-guidance parity check
    poses_none = np.asarray([c["pose_base_asset"] for c in c_e0_none])
    poses_zero = np.asarray([c["pose_base_asset"] for c in c_e0_zero])
    scores_none = np.asarray([c["genx_score"] for c in c_e0_none])
    scores_zero = np.asarray([c["genx_score"] for c in c_e0_zero])
    max_pose_diff = float(np.max(np.abs(poses_none - poses_zero)))
    max_score_diff = float(np.max(np.abs(scores_none - scores_zero)))
    assert max_pose_diff <= 1e-6, f"guidance_scale=0 mismatch: {max_pose_diff}"
    assert max_score_diff <= 1e-6, f"guidance_scale=0 score mismatch: {max_score_diff}"

    # E2 adapter and non-zero guidance actually perturb proposals
    poses_e2 = np.asarray([c["pose_base_asset"] for c in c_e2])
    poses_guided = np.asarray([c["pose_base_asset"] for c in c_e0_guided])
    e2_delta = float(np.max(np.abs(poses_e2 - poses_none)))
    g_delta = float(np.max(np.abs(poses_guided - poses_none)))
    assert e2_delta > 1e-4, "E2 residual adapter produced identical poses to E0"
    assert g_delta > 1e-6, "Non-zero guidance had no effect on proposals"

    # Centered frame closure check
    T = np.asarray(m_e0_none["T_base_camera"], float)
    centered = np.asarray(m_e0_none["T_base_genx_centered_camera"], float)
    shift = np.eye(4)
    shift[:3, 3] = m_e0_none["model_input_origin_camera_m"]
    closure_err = float(np.max(np.abs(centered - T @ shift)))
    assert closure_err < 1e-12

    print(
        f"CUDA E0={m_e0_none['inference_s']:.2f}s E2={m_e2['inference_s']:.2f}s "
        f"zero_guidance_diff={max_pose_diff:.2e} e2_delta={e2_delta:.4f} "
        f"guidance_delta={g_delta:.4f} closure_err={closure_err:.2e}"
    )


def test_nbv_closed_loop_side_occluded_physical_grasp():
    res = run_trial(
        "single_side_occluded",
        scene_seed=0,
        target_object="banana",
        table="tilted",
        strategy="evidence_nbv",
        generator="E0",
        guidance_scale=3.0,
        seed=42,
        count=32,
        passes=1,
        topk=32,
        camera_mode="clean",
    )
    assert [v["view"] for v in res["views"]] == ["initial","center","side"]
    assert len(res["b1"]) == 2
    assert res["model"]["guidance_energy"] == dict(obs_margin_m=.008, w_table=12.,
                                                   table_margin_m=.015, support_mode="jaws")
    cov_sv = float(res["b1"][0]["surface_coverage"])
    cov_nbv = float(res["b1"][-1]["surface_coverage"])
    assert cov_nbv > cov_sv + 0.05, f"NBV did not improve coverage: {cov_sv:.3f} -> {cov_nbv:.3f}"
    assert res["executed"] is True
    assert res["two_finger_contact"] is True
    assert res["physical_grasp_success"] is True
    assert res["trial_success"] is True
    assert res["lift_dz_m"] is not None and res["lift_dz_m"] >= 0.05

    print(
        f"NBV side_occluded: views={len(res['views'])}, "
        f"coverage {cov_sv*100:.1f}% -> {cov_nbv*100:.1f}%, "
        f"chamfer {res['b1'][0]['chamfer_m']*1000:.2f}mm -> {res['b1'][-1]['chamfer_m']*1000:.2f}mm, "
        f"Y_phys={res['physical_grasp_success']}, lift={res['lift_dz_m']*1000:.1f}mm, "
        f"wall={res['wall_s']:.2f}s"
    )


def test_compact_v3_collector_and_upstream_genx_adapter_load(tmp_path):
    q_a = HOME_Q.copy()
    q_b = HOME_Q + np.deg2rad([6.0, -3.0, -4.0, 2.0, 0.0, 2.0, -8.0])

    dir_a = collect(
        tmp_path, "single_clear", 0, q_a,
        table="tilted", strategy="single_view", generator="E0",
        seed=42, count=8, passes=1, topk=8,
    )
    dir_b = collect(
        tmp_path, "single_clear", 0, q_b,
        table="tilted", strategy="single_view", generator="E0",
        seed=42, count=8, passes=1, topk=8,
    )

    required = {
        "scene_meta.json",
        "object_points.npy",
        "environment_points.npy",
        "raw_grasps.json",
        "refined_grasps.json",
    }
    metas = []
    for d in (dir_a, dir_b):
        assert required <= {p.name for p in d.iterdir()}
        meta = json.loads((d / "scene_meta.json").read_text(encoding="utf-8"))
        assert meta["schema_version"] == 3
        assert meta["data_domain"] == "mujoco_sim"
        assert meta["frame_closure_max_abs"] < 1e-12
        metas.append(meta)

    assert metas[0]["parent_scene_id"] == metas[1]["parent_scene_id"]
    assert metas[0]["scene_id"] != metas[1]["scene_id"]
    q_diff = float(np.max(np.abs(
        np.asarray(metas[0]["q_generation_start"]["value_rad"])
        - np.asarray(metas[1]["q_generation_start"]["value_rad"])
    )))
    assert q_diff > 0.05

    # Verify upstream genx_adapter can load both scenes with zero errors
    loader_code = f"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, {str(PROJECT)!r})
from genx_adapter.data import scene_inputs
for folder in ({str(dir_a)!r}, {str(dir_b)!r}):
    p = Path(folder)
    files = {{name: (p / name).read_bytes() for name in ("scene_meta.json", "object_points.npy", "environment_points.npy", "raw_grasps.json", "refined_grasps.json")}}
    meta, clouds, geom, feat_cfg = scene_inputs(files, Path({str(HARDWARE)!r}))
    assert meta["data_domain"] == "mujoco_sim"
    assert clouds["object_points"].dtype == np.float32
    assert clouds["environment_points"].dtype == np.float32
    assert tuple(geom.shape) == (39,)
    assert np.isfinite(np.asarray(geom)).all()
print("UPSTREAM_GENX_ADAPTER_LOAD_OK")
"""
    proc = subprocess.run(
        [str(ADAPTER / ".venv-m0/bin/python"), "-c", loader_code],
        env=dict(os.environ, PYTHONPATH=str(PROJECT), PYTHONNOUSERSITE="1"),
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, f"Upstream load failed:\n{proc.stderr}\n{proc.stdout}"
    assert "UPSTREAM_GENX_ADAPTER_LOAD_OK" in proc.stdout
    print(f"Compact v3 exported 2 scenes (q_diff={q_diff:.3f} rad) and passed upstream genx_adapter.data.scene_inputs")


def test_cli_entrypoints_help():
    for script in ("scripts/run_sim_closed_loop.py", "scripts/collect_compact_v3.py"):
        proc = subprocess.run(
            [sys.executable, str(ROOT / script), "--help"],
            capture_output=True, text=True, timeout=30,
        )
        assert proc.returncode == 0, f"{script} --help failed:\n{proc.stderr}"


def test_hardware_proximity_gate_clear_and_feedback_override():
    env = SimSceneManager().build("single_clear", scene_seed=0, target_object="apple")
    env.advance(1.)
    start = env.data.qpos[env.q_indices].copy()
    clear = fuse(env,"evidence_nbv")
    assert [v["view"] for v in clear.views] == ["initial","center"]
    decision = clear.views[1]["gate"]
    assert decision["near_count"] == 0 and not decision["triggered"]
    assert np.max(np.abs(start-env.data.qpos[env.q_indices]))>.05
    forced = fuse(env,"evidence_nbv",gate_mode="feedback")
    assert forced.views[1]["gate"]["reason"] == "feedback_mandatory_first_side"
    print(f"Clear apple: {decision['reason']}, measured near points={decision['near_count']}; feedback requests side")


def test_banana_hw_hold_and_five_headless_previews(tmp_path):
    import cv2
    import yaml

    path = tmp_path/"trial.json"
    command = [sys.executable, str(ROOT/"scripts/run_sim_closed_loop.py"), "--family","single_side_occluded",
               "--target-object","banana","--scene-seed","0","--generator","E0","--count","32","--topk","32",
               "--guidance-scale","3.0","--repair-budget","0",
               "--preview","--viz-dir",str(tmp_path/"vis"),"--output",str(path)]
    proc = subprocess.run(command, env=dict(os.environ,DISPLAY="",WAYLAND_DISPLAY="",OPENBLAS_NUM_THREADS="1"),
                          capture_output=True,text=True,timeout=300)
    assert proc.returncode == 0, proc.stdout+proc.stderr
    r = json.loads(path.read_text())
    assert r["gate"]["triggered"] and r["gate"]["near_count"] >= 80
    assert [v["view"] for v in r["views"]] == ["initial","center","side"]
    initial,center,side = r["views"]
    assert not initial["fusion_used"] and center["fusion_used"] and side["fusion_used"]
    assert len(r["b1"])==2 and r["repair_budget"]==0
    T = np.asarray(center["T_base_camera"])
    np.testing.assert_allclose(T[:3,3],np.array(initial["target_center_base"])+[0,0,.35],atol=.001)
    np.testing.assert_allclose(T[:3,2],[0,0,-1],atol=.002)
    assert np.linalg.norm(np.subtract(center["q"],initial["q"]))>.1
    assert np.linalg.norm(np.subtract(side["q"],center["q"]))>.1
    grid = side["ranking"]
    assert len({(c["azimuth_deg"],c["tilt_deg"]) for c in grid})==64
    assert any(not c["roundtrip_clear"] for c in grid)
    assert grid[0]["utility"]==max(c["utility"] for c in grid if c["roundtrip_clear"])
    for c in grid:
        delta=np.subtract(c["target_center_base"],c["camera_position_base"])
        assert np.linalg.norm(delta)==pytest.approx(c["radius_m"])
        if c["roundtrip_clear"]:
            np.testing.assert_allclose(np.array(c["T_command"])[:3,2],delta/c["radius_m"],atol=1e-8)
    np.testing.assert_allclose(side["T_base_camera"],grid[0]["T_command"],atol=.002)
    np.testing.assert_allclose(r["T_base_camera"],initial["T_base_camera"])
    assert r["gate"]==center["gate"]
    assert r["b1"][-1]["surface_coverage"] > r["b1"][0]["surface_coverage"]
    directory = Path(r["viz_dir"])
    for name in ("01_initial","02_center","03_side","03_comparison","04_fusion","05_candidates","06_selected"):
        image = cv2.imread(str(directory/(name+".png")))
        assert image is not None and image[50:].std()>10
    for stage in ("04_fusion","05_candidates","06_selected"):
        request = json.loads((directory/(stage+".json")).read_text())
        assert request["frame"] == "base_link"
        with np.load(directory/request["array_file"],allow_pickle=False) as data:
            for geom in request["geometries"]:
                for field in geom["fields"].values():
                    assert np.isfinite(data[field]).all()
    candidates = json.loads((directory/"05_candidates.json").read_text())["candidates"]
    assert len(candidates) == 32 and all(c["candidate_id"] for c in candidates)
    final = json.loads((directory/"06_selected.json").read_text())
    v = next(v for v in r["refined_grasps"] if v["variant_id"] == r["selected_variant_id"])
    assert final["variant_id"] == v["variant_id"] and final["geometries"][-3]["kind"] == "mesh"
    assert v["two_finger_contact"] and v["physical_grasp_success"] and v["executed"]
    assert abs(v["release_tcp_dz_m"]-.08)<.001 and v["release_tcp_dxy_m"]<.001
    assert v["release_lift_dz_m"]>=.05
    assert v["stage_sim_s"]["hold"] == pytest.approx(1.)
    assert v["hold_trace"]["samples"]==501 and v["hold_trace"]["max_joint_error_deg"]<.5
    expected = yaml.safe_load((HARDWARE/"config/pipeline_orbbec.yaml").read_text())["grasp"]["post_grasp_hold_joints_deg"]
    np.testing.assert_allclose(np.rad2deg(v["post_grasp_hold_goal_rad"]),expected,atol=1e-10)
    np.testing.assert_allclose(np.rad2deg(v["hold_joints_measured_rad"]),expected,atol=.5,rtol=0)
    print(f"Banana + bottle E0 ({v['method']}): gate={r['gate']['near_count']}/80, "
          f"coverage={r['b1'][0]['surface_coverage']:.1%}->{r['b1'][-1]['surface_coverage']:.1%}, "
          f"TCP lift={1000*v['release_tcp_dz_m']:.2f} mm, payload lift={1000*v['release_lift_dz_m']:.2f} mm, final dz={1000*v['lift_dz_m']:.2f} mm, "
          f"hold joint error={v['hold_joint_max_error_deg']:.4f} deg, hold=1.0 s, Y_phys=True; five previews OK")



def test_measured_obstacle_layout_replay(tmp_path):
    from sim_backend.scenes import settled_obstacles
    manager = SimSceneManager()
    env = manager.build("single_side_occluded",0,target_object="banana")
    env.advance(1.)
    bottle = settled_obstacles(env)[0]
    assert .017 < bottle["settled_lateral_gap_m"] < .025
    bottle.update(height_m=.185,diameter_m=.054,nominal_side_gap_m=.032)
    file = tmp_path/"layout.json"
    file.write_text(json.dumps(dict(family="single_side_occluded",source="test fixture",obstacles=[bottle])))
    replay = manager.build("single_side_occluded",0,target_object="banana",obstacle_layout=file)
    replay.advance(1.)
    applied = settled_obstacles(replay)[0]
    np.testing.assert_allclose(replay.model.geom("side_bottle_geom").size[:2],[.027,.0925])
    assert applied["settled_lateral_gap_m"] > bottle["settled_lateral_gap_m"]+.009
    assert replay.layout_source=="test fixture"


@pytest.mark.parametrize("replan",[False,True],ids=["blocked_elbow","settled_fingertip"])
def test_recorded_e0_g31_approach_contact(replan,capsys):
    """Replay the reported raw GPU pose with the original versus collision-aware elbow route."""
    from types import SimpleNamespace
    from sim_backend import SimNeroGraspArm, SimWristCamera
    from sim_pipeline.fusion_nbv import observe, voxel
    from sim_pipeline.planner import Planner

    data = json.loads((ROOT/"tests/fixtures/banana_e0_g31.json").read_text())
    env = SimSceneManager().build("single_side_occluded",data["scene_seed"],target_object=data["target_object"])
    env.advance(1.)
    with SimWristCamera(env) as camera:
        t0,o0,_,_ = observe(env,camera,"center",None)
        SimNeroGraspArm(env).move_joints(data["side_q"])
        t1,o1,_,_ = observe(env,camera,"side",None)
    fused = SimpleNamespace(target_points_base=voxel(np.vstack([t0,t1]),.0025),
                            environment_points_base=voxel(np.vstack([o0,o1]),.004))
    planner = Planner(env,fused)
    row = planner.audit(data["candidate"])
    assert -.015 < row["table_clearance_m"] < 0 and row["full_path"]=="pass"
    if not replan:
        for name,q in data["original_q"].items():
            row["ik_stages"][name]["q"]=q
    planner.execute(row)
    log = capsys.readouterr().out
    stages = [e["stage"] for e in row["execution_events"] if e["status"]=="start"]
    if not replan:
        assert stages==["open","pregrasp","grasp"]
        assert row["physical_grasp_success"] is None and not row["executed"]
        assert "link5__collision" in log and "[中止] grasp" in log and "[4/7]" not in log
    else:
        assert stages==["open","pregrasp","grasp","close","lift","post_grasp_hold","hold"]
        assert row["approach_settle"]["table_contact"] and row["approach_settle"]["stable_s"]>=.05
        assert 0 < row["approach_settle"]["tcp_error_m"]<=.020
        assert log.index("[接触停稳]")<log.index("[4/7]")<log.index("[闭爪反馈]")<log.index("[5/7]")
        assert row["two_finger_contact"] and row["physical_grasp_success"]
        assert abs(row["release_tcp_dz_m"]-.08)<.002 and row["stage_sim_s"]["hold"]==pytest.approx(1.)
    print(log.strip())
