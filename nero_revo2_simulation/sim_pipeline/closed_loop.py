"""One reset, one measured prefix, up to two generation calls, at most one physical attempt."""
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
from .revo_opposition import PowerSweep, rank_opposition
from .revo_contact import order_routes, power_support


def audit_approach(executor, row, planning_q):
    pre = np.asarray(row["ik_stages"]["pregrasp"]["q"])
    grasp = row.get("grasp_waypoints_rad", [row["ik_stages"]["grasp"]["q"]])
    approach = [_Motion("pregrasp",[pre]), _Motion("grasp",list(np.asarray(grasp)))]
    executor._audit_approach(approach, planning_q, "target", table_touch=True)


def run_trial(family="single_clear",scene_seed=0,*,q_init=None,table="tilted",strategy="evidence_nbv",
              generator="E0",guidance_scale=None,checkpoint=None,seed=42,count=32,passes=1,topk=20,
              camera_mode="clean",strength=1.,repair_budget=0,return_clouds=False,viewer=False,keep_open=False,
              target_object="box",preview=False,viz_dir=None,gate_mode="proximity",hold_pose="hardware",
              obstacle_layout=None,table_margin=-0.015,filter_mode="table_only",residual_s_min=0,state_buffer=None,
              revo_contact_profile=None,revo_power_support=None,approach_mode="legacy",revo_opposition=False,
              revo_opposition_gate=False,revo_recovery_view=False):
    if revo_recovery_view and (not revo_opposition_gate or strategy!="evidence_nbv" or state_buffer is not None):
        raise ValueError("Revo recovery requires the power gate and evidence_nbv without state capture")
    if revo_opposition and (revo_contact_profile or revo_opposition_gate):
        raise ValueError("Choose one Revo ranking")
    if (revo_opposition or revo_opposition_gate) and (repair_budget or generator == "geometric_topdown"):
        raise ValueError("Power opposition requires original GenX poses without repair")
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
        recovery = dict(enabled=revo_recovery_view,shots=0,status="disabled")
        for attempt in range(1+int(revo_recovery_view)):
            q=env.data.qpos[env.q_indices].copy()
            q_stamp=env.data.time
            if viewer:
                cov = f.metrics[-1]["surface_coverage"] * 100.0
                print(f"[3/4] 视角数={len(f.views)} 表面覆盖率={cov:.1f}%，正在调用 {generator} (CUDA) 生成抓姿...", flush=True)
            planner=Planner(env,f,hold_pose=hold_pose,table_margin=table_margin,filter_mode=filter_mode,approach_mode=approach_mode)
            support = (power_support(revo_power_support, planner.support_center, planner.arm.preset)
                       if revo_power_support is not None else None)
            proposed,model=generate(f.target_points_base,f.environment_points_base,q,env.table_plane_base,f.T_base_camera,
                                     generator=generator,guidance_scale=guidance_scale,checkpoint=checkpoint,seed=seed,
                                     count=count,passes=passes,topk=topk,strength=strength,residual_s_min=residual_s_min,state_buffer=state_buffer,
                                     revo_support=support)
            planning_q=planner.arm.get_joint_angles()
            hand = dict(model="revo2_right", preset=planner.arm.preset,
                        control_names=[env.model.actuator(i).name for i in env.hand_controls],
                        open_q=env.open_q.tolist(), close_command_q=planner.arm.closure_target().tolist(),
                        initial_q6=env.data.qpos[env.hand_indices].tolist(),
                        T_link7_genx=env.T_link7_genx.tolist(), T_link7_tcp=env.T_link7_tcp.tolist())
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
                try:
                    audit_approach(executor, row, planning_q)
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
            ordered = routes
            if revo_opposition or revo_opposition_gate:
                sweep = PowerSweep(planner.arm)
                ordered = rank_opposition(routes, sweep, planner.object, gate_only=revo_opposition_gate)
                model["revo_opposition"] = dict(eligible_before=len(routes), bilateral=len(ordered),
                                                gate_only=revo_opposition_gate)
            if not revo_opposition:
                ordered = order_routes(ordered, planner.support_center, planner.plane, revo_contact_profile)
            if revo_contact_profile:
                from hashlib import sha256
                model["revo_contact_profile_sha256"] = sha256(Path(revo_contact_profile).read_bytes()).hexdigest()
            original = next((row for row in ordered if approach_passes(row)), None)
            if not revo_recovery_view:
                break
            if attempt:
                recovery.update(status="plan_recovered" if original else "exhausted")
                break
            if original is not None:
                recovery.update(status="initial_plan")
                break
            rejected = [r for r in routes if not r["revo_opposition"]["bilateral"] and approach_passes(r)]
            if not rejected:
                recovery.update(status="no_feasible_rejection")
                break
            from .revo_recovery import recover
            rejected = order_routes(rejected,planner.support_center,planner.plane,revo_contact_profile)
            recovery.update(first_q=q.tolist(),first_model=model,
                            rejected=[dict(index=r["generator_index"],scan=r["revo_opposition"]) for r in rejected])
            if not recover(env,f,sweep,rejected,recovery,camera_mode,seed,visualizer):
                break
            for r, previous in zip(rejected,recovery["rejected"]):
                previous["rescanned"] = sweep.evaluate(r["pose_base_asset"],f.target_points_base)
        selected = variant(original, "validated_original") if original is not None else None
        if selected is None and recovery["status"] == "exhausted":
            from .revo_recovery import recheck_previous
            row = recheck_previous(planner,sweep,rejected,revo_contact_profile,approach_passes,recovery)
            if row is not None:
                cid = f"{scene_id}:first:g{row['generator_index']}"
                selected = dict(row,method="revalidated_previous",candidate_id=cid,variant_id=cid+":v0",
                                planning_scene_id=scene_id,generation_scene_id=scene_id,
                                generation_state_ref=dict(scene_id=scene_id,field="recovery.first_q"))
                refined.append(selected)
                recovery.update(status="previous_recovered")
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
        result=dict(recovery=recovery,hand=hand,approach_mode=approach_mode,scene_id=scene_id,parent_scene_id=f"mujoco:{family}:{target_object}:{table}:{scene_seed}{layout_id}",scene_family=family,
                    gate=f.views[1]["gate"],hold_pose=hold_pose,layout_source=env.layout_source,obstacle_layout=layout,
                    viz_dir=str(visualizer.directory.resolve()) if visualizer else None,
                    target_object=target_object,scene_seed=scene_seed,table=table,q_init=initial_q.tolist(),strategy=strategy,camera_mode=camera_mode,gate_mode=gate_mode,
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
