"""Publish a complete, validated five-file capture atomically."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .revo_approach import approach_distance
from .closed_loop import run_trial
from .common import ASSET_TCP, REVO2_GRIPPER_NAME, DEFAULT_IK_URDF, HARDWARE, MARGIN, PRE
from real_nero_grasp.genx_training_log import persist_scene, points32
from tools.verify_genx_training_data import verify_scene


def export_scene(root, result, fused, states=None):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    sid=result["scene_id"]
    dest=root/sid
    if dest.exists():
        raise FileExistsError(dest)
    model=result["model"].copy()
    genx=model["generator"]!="geometric_topdown"
    if genx:
        identity=model["identity"]
        if identity.get("gripper") != REVO2_GRIPPER_NAME:
            raise ValueError("Refuse mismatched GenX hand identity")
        model.update(release=str(Path(model["genx_root"])/"ext/graspgenx_checkpoints/release"),
                     grasp_repr=identity["grasp_repr"],kappa=identity["kappa"],inference_steps=identity["inference_steps"])
    T=np.asarray(result["T_base_camera"])
    centered=np.asarray(model["T_base_genx_centered_camera"])
    local=np.eye(4)
    local[:3,3]=model["model_input_origin_camera_m"]
    err=float(np.max(np.abs(centered-T@local)))
    if err>=1e-12:
        raise ValueError(f"Centered frame mismatch {err}")
    raw=[dict(r,original_pose_sha256=sha256(np.asarray(r["pose_base_asset"],np.float64).tobytes()).hexdigest())
         for r in result["raw_grasps"]]
    refined=[r.copy() for r in result["refined_grasps"]]
    def qstate(key):
        return dict(value_rad=result[f"q_{key}_start"],status="available",simulation_s=result[f"q_{key}_time"],event=key)
    qg,qp=qstate("generation"),qstate("planning")
    teacher_states={"planning_start":qp}
    contexts=[]
    for r in refined:
        ids=[]
        calls=[]
        stage=r["ik_stages"].get("pregrasp")
        if stage:
            key=r["variant_id"]+":route"
            ids=[key]
            contexts.append(dict(context_id=key,initial_q_ref="planning_start",generation_scene_id=sid,
                                 generation_max_abs_delta_rad=float(np.max(np.abs(np.subtract(qp["value_rad"],qg["value_rad"])))),
                                 pregrasp_pose_base_tcp=r["pregrasp_pose_base_tcp"]))
            calls.append(dict(pose_base_tcp=r["pregrasp_pose_base_tcp"],pose_base_flange=r["pregrasp_pose_base_flange"],
                              seed_q_ref="planning_start",teacher_context_id=key,status=stage["status"]))
        r.update(teacher_context_ids=ids,pregrasp_ik_calls=calls,contact_metrics=[],
                 label_source="mujoco_sim",operator_visual_usable=None)
        r.setdefault("measured_pose_base_tcp",None)
        r.setdefault("measured_joints_rad",None)
    plane=np.asarray(result["table_plane_base"])
    urdf=Path(DEFAULT_IK_URDF)
    hand = result["hand"]
    if hand["model"] != REVO2_GRIPPER_NAME or not np.allclose(
            hand["T_link7_genx"] @ ASSET_TCP, hand["T_link7_tcp"], atol=1e-9, rtol=0):
        raise ValueError("Inconsistent Revo 2 frames")
    from sim_backend.arm import _xyzrpy
    meta=dict(schema_version=3,data_domain="mujoco_sim",scene_id=sid,parent_scene_id=result["parent_scene_id"],
              object_id=f"nero_sim_{result.get('target_object', 'box')}",scene_seed=result["scene_seed"],scene_family=result["scene_family"],
              obstacle_layout=result["obstacle_layout"],layout_source=result["layout_source"],hold_pose=result["hold_pose"],
              q_init=result["q_init"],view_strategy=result["strategy"],camera_mode=result["camera_mode"],gate_mode=result["gate_mode"],views=result["views"],b1=result["b1"],
              units=dict(length="m",joints="rad",rotation="4x4 rigid matrix"),pose_frame="base_link",
              gripper_reference="GenX canonical asset root",gripper_model=REVO2_GRIPPER_NAME,opening_m=None,hand=hand,
              q_generation_start=qg,q_planning_start=qp,
              joint_state_consistency={"generation_to_planning_max_abs_delta_rad":float(np.max(np.abs(np.subtract(qp["value_rad"],qg["value_rad"]))))},
              T_base_camera=T,T_base_object_points=np.eye(4),T_base_genx_centered_camera=centered,T_genx_asset_tcp=ASSET_TCP,
              frame_closure_max_abs=err,table_plane_base=plane,table_height_m=float(-(plane[:2]@centered[:2,3]+plane[3])/plane[2]),
              required_table_clearance_m=MARGIN,pregrasp_offset_m=PRE,genx_model=model,seed=model["seed"],
              environment_map=dict(frame="base_link",source="fused calibrated wrist measurements",includes_table=True),
              configuration=dict(approach_mode=result.get("approach_mode","legacy"),
                                 execution_pregrasp_offset_m=approach_distance(result.get("approach_mode","legacy")),
                                 tcp_offset=_xyzrpy(np.asarray(hand["T_link7_tcp"])).tolist(),ik_base_link="base_link",ik_tip_link="link7",
                                 graspgenx_num_grasps=model["count"],graspgenx_topk_per_pass=model["topk"]),
              configuration_files={"ik_urdf":{"path":"repo://whole-grasp/"+str(urdf.relative_to(HARDWARE)),
                                               "resolved_path":str(urdf),"sha256":sha256(urdf.read_bytes()).hexdigest()}},
              teacher_contexts=contexts,teacher_joint_states=teacher_states,teacher_context_complete=all(
                  r["teacher_context_ids"] for r in refined if r["full_path"]=="pass"),
              training_complete=genx,recording_errors=[],selected_variant_id=result["selected_variant_id"])
    with TemporaryDirectory(dir=root,prefix=".writing-") as tmp:
        folder=Path(tmp)/sid
        folder.mkdir()
        for name,p in (("object_points",fused.target_points_base),("environment_points",fused.environment_points_base)):
            p=points32(p)
            np.save(folder/(name+".npy"),p,allow_pickle=False)
            meta[name]=dict(available=True,frame="base_link",dtype="float32",count=len(p),sha256=sha256(p.tobytes()).hexdigest())
        if genx:
            inverse=np.linalg.inv(centered)
            reconstructed=(fused.target_points_base @ inverse[:3,:3].T + inverse[:3,3]).astype(np.float32)
            digest=sha256(reconstructed.tobytes()).hexdigest()
            if digest != model["model_centered_points_sha256"]:
                raise ValueError("Exported points do not reconstruct the actual CUDA input")
            meta["object_points"]["model_centered_points_sha256"]=digest
        meta["object_points"]["identical_across_sampler_passes"]=True
        if states is not None:
            steps = np.tile(np.arange(19,-1,-1), (model["passes"],1))
            shape = (*steps.shape, model["count"], 6)
            if (not np.array_equal(states["steps"], steps)
                    or states["x_t"].shape != shape or states["eps_base"].shape != shape
                    or states["eps_applied"].shape != shape
                    or states["observation"].shape[:3] != shape[:3]
                    or not all(np.isfinite(a).all() for a in states.values())):
                raise ValueError("Invalid Revo 2 denoising trace")
            # Keep the five compact files intact. The optional sidecar is keyed by scene ID.
            sidecar = root.parent/(root.name+"_states")/(sid+".npz")
            sidecar.parent.mkdir(exist_ok=True)
            if sidecar.exists():
                raise FileExistsError(sidecar)
            temp = Path(tmp)/sidecar.name
            np.savez_compressed(temp, scene_id=sid, **states)
            meta["denoising_trace"] = dict(path=str(Path("..")/".."/sidecar.parent.name/sidecar.name),
                        sha256=sha256(temp.read_bytes()).hexdigest(), frame="genx_centered_camera",
                        axes=["sampler_pass","denoising_step","sample_index","feature"])
        persist_scene(folder,meta,raw,refined)
        verify_scene(folder)
        if states is not None:
            temp.rename(sidecar)
        folder.rename(dest)
    return dest


def collect(root, family, scene_seed, q_init, *, capture_states=False, **options):
    states = {} if capture_states else None
    result,fused=run_trial(family,scene_seed,q_init=q_init,return_clouds=True,state_buffer=states,**options)
    return export_scene(root,result,fused,states)
