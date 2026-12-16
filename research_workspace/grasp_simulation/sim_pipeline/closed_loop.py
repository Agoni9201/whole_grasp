"""One reset, one measured prefix, one generation call, at most one physical attempt."""
from collections import Counter
from time import perf_counter, sleep
import uuid
from pathlib import Path

import numpy as np

from sim_backend import SimSceneManager
from sim_backend.scenes import settled_obstacles
from sim_framework.executor import UnifiedExecutor, _Motion
from .fusion_nbv import fuse
from .genx_bridge import generate
from .planner import Planner


def run_trial(family="single_clear",scene_seed=0,*,q_init=None,table="tilted",strategy="evidence_nbv",
              generator="E0",guidance_scale=None,checkpoint=None,seed=42,count=32,passes=1,topk=20,
              camera_mode="clean",strength=1.,repair_budget=0,return_clouds=False,viewer=False,keep_open=False,
              target_object="box",preview=False,viz_dir=None,gate_mode="proximity",hold_pose="hardware",
              obstacle_layout=None,table_margin=-0.015,filter_mode="table_only",residual_s_min=0):
    start=perf_counter()
    scene_id="sim-"+uuid.uuid4().hex
    visualizer=None
    if preview or viz_dir is not None:
        from .visualizer import TrialVisualizer
        visualizer=TrialVisualizer(Path(viz_dir or "outputs/previews")/scene_id, interactive=bool(viewer and preview))
    layout_id = ""
    if obstacle_layout is not None:
        from hashlib import sha256
        layout_id = ":" + sha256(Path(obstacle_layout).read_bytes()).hexdigest()[:16]
    env=SimSceneManager().build(family,scene_seed,table=table,q_init=q_init,viewer=viewer,target_object=target_object,obstacle_layout=obstacle_layout)
    try:
        initial_q=env.data.qpos[env.q_indices].copy()
        if viewer:
            print(f"[1/4] 场景 {family} (seed={scene_seed}) 物理静止中...", flush=True)
        env.advance(1.)
        layout = settled_obstacles(env)
        if viewer:
            print(f"[2/4] 腕部奥比相机采集 & NBV 策略 ({strategy})...", flush=True)
        f=fuse(env,strategy,camera_mode=camera_mode,noise_seed=seed,gate_mode=gate_mode,visualizer=visualizer)
        if visualizer:
            visualizer.fused(f,env.table_plane_base)
        q=env.data.qpos[env.q_indices].copy()
        q_stamp=env.data.time
        if viewer:
            cov = f.metrics[-1]["surface_coverage"] * 100.0
            print(f"[3/4] 视角数={len(f.views)} 表面覆盖率={cov:.1f}%，正在调用 {generator} (CUDA) 生成抓姿...", flush=True)
        proposed,model=generate(f.target_points_base,f.environment_points_base,q,env.table_plane_base,f.T_base_camera,
                                 generator=generator,guidance_scale=guidance_scale,checkpoint=checkpoint,seed=seed,
                                 count=count,passes=passes,topk=topk,strength=strength,residual_s_min=residual_s_min)
        planner=Planner(env,f,hold_pose=hold_pose,table_margin=table_margin,filter_mode=filter_mode)
        planning_q=planner.arm.get_joint_angles()
        planning_stamp=env.data.time
        raw=[planner.audit(r) for r in proposed]
        for r in raw:
            r.update(candidate_id=f"{scene_id}:g{r['generator_index']}",generation_scene_id=scene_id,variants=[])
        if visualizer:
            visualizer.candidates(raw)
        routes=[r for r in raw if r["retained_by_sampler_topk"] and r["full_path"]=="pass"]
        executor = UnifiedExecutor(env)

        def approach_passes(row):
            # Use the L1 contact audit on the actual joint segments executed by Planner.
            approach = [_Motion(stage, [np.asarray(row["ik_stages"][stage]["q"])])
                        for stage in ("pregrasp", "grasp")]
            try:
                executor._audit_approach(approach, planning_q, "target", table_touch=True)
            except (RuntimeError, ValueError) as error:
                row["approach_preflight_failure"] = str(error)
                return False
            return True

        refined=[]
        def variant(r,method):
            parent=raw[r["generator_index"]]
            v=dict(r,method=method,candidate_id=parent["candidate_id"],variant_id=f"{parent['candidate_id']}:v{len(parent['variants'])}",
                   planning_scene_id=scene_id,generation_scene_id=scene_id,generation_state_ref=dict(scene_id=scene_id,field="q_generation_start"))
            v.pop("variants",None)
            parent["variants"].append(v["variant_id"])
            refined.append(v)
            return v
        original = next((row for row in sorted(routes, key=lambda r: -r["genx_score"]) if approach_passes(row)), None)
        selected = variant(original, "validated_original") if original is not None else None
        if selected is None and repair_budget > 0:
            for correction in planner.repairs(raw)[:repair_budget]:
                v=variant(planner.audit(correction),correction["method"])
                if v["full_path"]=="pass" and approach_passes(v):
                    selected=v
                    break
        if visualizer:
            visualizer.selected(selected)
        if selected is not None:
            planner.execute(selected)
            if selected["method"]=="validated_original":
                raw[selected["generator_index"]].update({k:selected[k] for k in
                    ("executed","execution_started","physical_grasp_success","two_finger_contact","lift_dz_m","failure_category","failure_stage")})
        elif viewer:
            print("[4/4] 无通过完整路径检查的候选，本次未执行抓取。", flush=True)
        result=dict(scene_id=scene_id,parent_scene_id=f"mujoco:{family}:{target_object}:{table}:{scene_seed}{layout_id}",scene_family=family,
                    gate=f.views[1]["gate"],hold_pose=hold_pose,layout_source=env.layout_source,obstacle_layout=layout,
                    viz_dir=str(visualizer.directory.resolve()) if visualizer else None,
                    target_object=target_object,scene_seed=scene_seed,table=table,q_init=initial_q.tolist(),strategy=strategy,camera_mode=camera_mode,
                    T_base_camera=f.T_base_camera.tolist(),q_generation_start=q.tolist(),q_planning_start=planning_q.tolist(),
                    q_generation_time=q_stamp,q_planning_time=planning_stamp,table_plane_base=env.table_plane_base.tolist(),
                    views=f.views,b1=f.metrics,model=model,raw_grasps=raw,refined_grasps=refined,
                    selected_variant_id=selected["variant_id"] if selected else None,
                    selected_candidate_id=selected["candidate_id"] if selected else None,
                    executed=bool(selected and selected["executed"]),physical_grasp_success=selected["physical_grasp_success"] if selected else None,
                    trial_success=bool(selected and selected["physical_grasp_success"]),
                    two_finger_contact=bool(selected and selected.get("two_finger_contact")),
                    lift_dz_m=selected.get("lift_dz_m") if selected else None,sim_s=env.data.time,wall_s=perf_counter()-start,
                    raw_failures=dict(Counter(r["failure_category"] for r in raw if r["failure_category"])),
                    repair_budget=repair_budget)
        if viewer and keep_open and env.viewer is not None:
            print(f"[完成] Y_phys={result['physical_grasp_success']}，关闭 MuJoCo 窗口即可退出...", flush=True)
            while env.viewer.is_running():
                env.viewer.sync()
                sleep(0.05)
        return (result,f) if return_clouds else result
    finally:
        env.close()
