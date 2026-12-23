from pathlib import Path
def patch(name,pairs):
 p=Path('sim_pipeline')/(name+'.py')
 s=p.read_text()
 for x,y in pairs:
  assert x in s,x
  s=s.replace(x,y,1)
 p.write_text(s)
patch('gpu_worker',[
('    meta = dict(genx_model=model, gripper_model="nero_2f_100", opening_m=.1,','''    # FrozenGenX verifies the original release bundle. Keep its identity separate
    # from the hand actually supplied to the sweep-volume encoder at inference.
    meta = dict(genx_model=model, gripper_model=identity["gripper"], opening_m=identity["opening_m"],'''),
('    mode = r["generator"]','''    hand_dir = Path(__file__).resolve().parents[1] / "assets/x_grippers/revo2_right"
    hand_identity = dict(identity, gripper="revo2_right", opening_m=None,
                         asset_sha256={p.name: file_sha256(p) for p in hand_dir.iterdir() if p.is_file()},
                         sweep_sha256=hashlib.sha256(genx.volume.cpu().numpy().tobytes()).hexdigest())
    meta.update(gripper_model="revo2_right", opening_m=None)
    mode = r["generator"]'''),
('            adapter, ck_meta = load_adapter(ck_path, expected_genx=identity)','''            adapter, ck_meta = load_adapter(ck_path)
        if ck_meta["genx"] not in (identity, hand_identity):
            raise ValueError("Checkpoint does not match the release or the Revo 2 geometry")'''),
('    def obstacle_penetration(sweep, margin):','''    capture = r.get("capture_states", False)
    if capture and (not guided or r.get("profile_repeats")):
        raise ValueError("State capture requires one guided inference")
    states = []
    def obstacle_penetration(sweep, margin):'''),
('        eps = base\n','''        if capture:
            states.append((s, x.detach().clone(), base.detach().clone(),
                           observation[:, :object_dim].detach().clone()))
        eps = base
'''),
('    np.savez(folder/"result.npz",poses=poses,scores=scores)','''    if capture:
        steps, noisy, frozen, embedding = zip(*states)
        if list(steps) != list(range(19, -1, -1)) * r["passes"]:
            raise ValueError("Unexpected trajectory layout")
        def batches(values):
            return torch.stack(values).cpu().numpy().reshape(r["passes"], 20, r["count"], -1)
        np.savez_compressed(folder/"states.npz", steps=np.asarray(steps).reshape(-1,20),
                            x_t=batches(noisy), eps_base=batches(frozen),
                            observation=batches(embedding), geometry=geom.cpu().numpy())
    np.savez(folder/"result.npz",poses=poses,scores=scores)'''),
('identity=identity, step_trace=trace','''identity=hand_identity, frozen_release_identity=identity,
                  adapter_trained_gripper=ck_meta["genx"]["gripper"] if mode != "E0" else None,
                  step_trace=trace''')])
patch('genx_bridge',[
('tail_decay=False, tail_tcp_cap_mm=None):','tail_decay=False, tail_tcp_cap_mm=None, state_buffer=None):'),
('    if diagnostic is not None:', '''    if state_buffer is not None:
        if state_buffer or not scale or profile_repeats:
            raise ValueError("Provide an empty state buffer and positive guidance, without profiling")
        req["capture_states"] = True
    if diagnostic is not None:'''),
('            report = "report.json"', '''            if state_buffer is not None:
                with np.load(p/"states.npz", allow_pickle=False) as arrays:
                    state_buffer.update({key: arrays[key] for key in arrays.files})
            report = "report.json"''')])
patch('closed_loop',[
('residual_s_min=0):','residual_s_min=0,state_buffer=None):'),
('residual_s_min=residual_s_min)','residual_s_min=residual_s_min,state_buffer=state_buffer)'),
('        planning_q=planner.arm.get_joint_angles()', '''        planning_q=planner.arm.get_joint_angles()
        hand = dict(model="revo2_right", preset=planner.arm.preset,
                    control_names=[env.model.actuator(i).name for i in env.hand_controls],
                    open_q=env.open_q.tolist(), close_command_q=planner.arm.closure_target().tolist(),
                    initial_q6=env.data.qpos[env.hand_indices].tolist(),
                    T_link7_genx=env.T_link7_genx.tolist(), T_link7_tcp=env.T_link7_tcp.tolist())'''),
('result=dict(scene_id=scene_id','result=dict(hand=hand,scene_id=scene_id')])
patch('planner',[
('row["close_feedback"]=dict(force_n=feedback.force,opening_m=feedback.value)','''row["close_feedback"]=dict(force_n=feedback.force,compatibility_opening_m=feedback.value,
                                       q6_rad=feedback.q6.tolist(),target_forces_N=env.hand_forces("target"))'''),
('开口 {feedback.value*1000:.2f} mm，双指接触=', '六轴反馈 {feedback.q6.round(3)}，拇指对握='),
('            row["hold_joints_measured_rad"]','''            row["hold_hand_q6_rad"]=arm.get_hand_feedback().q6.tolist()
            row["hold_target_forces_N"]=env.hand_forces("target")
            row["hold_joints_measured_rad"]''')])
