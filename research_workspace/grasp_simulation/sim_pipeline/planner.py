"""Measured-cloud CAD audit and independent MuJoCo trajectory execution."""
from functools import lru_cache
from time import perf_counter

import yaml
import numpy as np
from manipulator_grasp.utils.continuous_motion import ContinuousJointCurve
import mujoco as mj
from scipy.spatial import ConvexHull, cKDTree

from sim_backend import NeroIK, SimNeroGraspArm, UnreachablePose
from .common import ASSET_TCP, HARDWARE, MARGIN, PRE, TABLE_FILTER_MARGIN
from .genx_bridge import model_root, topdown_tcp


def cad_mesh_path():
    rel = "assets/x_grippers/nero_2f_100/coll_mesh.obj"
    file = HARDWARE/"third_party/GraspGenX"/rel
    return model_root()/rel if file.stat().st_size < 1024 else file


@lru_cache(maxsize=1)
def cad_vertices():
    with cad_mesh_path().open() as handle:
        return np.unique([list(map(float,l.split()[1:4])) for l in handle if l.startswith("v ")],axis=0)


def swept_table_clearance(asset, tcp, plane):
    """Minimum CAD height over the straight pregrasp-to-grasp sweep."""
    normal, offset = plane[:3], plane[3]
    return float(np.min(cad_vertices() @ (asset[:3, :3].T @ normal))
                 + asset[:3, 3] @ normal + offset + min(0., -PRE * (normal @ tcp[:3, 0])))


class Planner:
    def __init__(self, env, fused, *, hold_pose="hardware", table_margin=TABLE_FILTER_MARGIN, filter_mode="table_only"):
        if hold_pose not in ("hardware","lift_only"):
            raise ValueError("Unknown hold protocol")
        if filter_mode not in ("table_only","full"):
            raise ValueError("Unknown filter_mode")
        self.table_margin = float(table_margin)
        self.filter_mode = filter_mode
        self.hold_q = None
        if hold_pose == "hardware":
            config = yaml.safe_load((HARDWARE/"config/pipeline_orbbec.yaml").read_text())
            self.hold_q = env.validate_q(np.deg2rad(config["grasp"]["post_grasp_hold_joints_deg"]))
        self.env = env
        self.arm = SimNeroGraspArm(env, gripper_max_force=.75)
        self.ik = NeroIK(env, global_seeds=3)
        self.plane = env.table_plane_base
        p = fused.environment_points_base
        self.obstacles = p[p@self.plane[:3]+self.plane[3]>.004]
        self.tree = cKDTree(self.obstacles)
        self.object = fused.target_points_base
        self.support_center = topdown_tcp(self.object,self.plane,0.)[:3,3]
        self.local_cad = cad_vertices()
        self.scratch = mj.MjData(env.model)
        self.geoms = []
        for gid in range(env.model.ngeom):
            geom = env.model.geom(gid)
            if not geom.name.endswith("__collision") or geom.name.startswith("base_link"):
                continue
            gtype = int(env.model.geom_type[gid])
            if gtype == int(mj.mjtGeom.mjGEOM_BOX):
                hx, hy, hz = (float(x) for x in env.model.geom_size[gid])
                verts = np.array(
                    [[sx * hx, sy * hy, sz * hz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
                    dtype=float,
                )
                planes = np.array(
                    [
                        [1.0, 0.0, 0.0, -hx],
                        [-1.0, 0.0, 0.0, -hx],
                        [0.0, 1.0, 0.0, -hy],
                        [0.0, -1.0, 0.0, -hy],
                        [0.0, 0.0, 1.0, -hz],
                        [0.0, 0.0, -1.0, -hz],
                    ],
                    dtype=float,
                )
                self.geoms.append((gid, verts, planes))
                continue
            if gtype != int(mj.mjtGeom.mjGEOM_MESH):
                continue
            mesh = env.model.mesh(geom.dataid.item())
            v = env.model.mesh_vert[mesh.vertadr.item():mesh.vertadr.item()+mesh.vertnum.item()].astype(float)
            hull = ConvexHull(v)
            self.geoms.append((gid,v[hull.vertices],hull.equations))

    def _configuration(self,q,*,arm_links_only=False):
        m, d = self.env.model,self.scratch
        d.qpos[:] = self.env.data.qpos
        d.qpos[self.env.q_indices] = q
        mj.mj_forward(m,d)
        # Only self-contacts are queried here. Environmental checks use the fused prefix.
        for c in d.contact:
            a,b = (m.geom(int(i)).name for i in c.geom)
            if a.endswith("__collision") and b.endswith("__collision") and c.dist < -.0005:
                return "robot_self_contact"
        padding = .013 if arm_links_only else .001
        tree = self.tree
        B = self.env.T_base_world
        for gid, vertices, planes in self.geoms:
            gname = m.geom(gid).name
            if arm_links_only and not (gname.startswith("link") or gname.startswith("orbbec_")):
                continue
            geom = d.geom(gid)
            R = B[:3,:3] @ geom.xmat.reshape(3,3)
            origin = B[:3,:3]@geom.xpos+B[:3,3]
            if (vertices @ (self.plane[:3]@R)).min()+self.plane[:3]@origin+self.plane[3] < min(.0005, self.table_margin):
                return "robot_table"
            idx = tree.query_ball_point(origin,m.geom_rbound[gid]+padding)
            if idx:
                local = (tree.data[idx]-origin)@R
                near = np.all((local>=vertices.min(0)-padding)&(local<=vertices.max(0)+padding),axis=1)
                if near.any() and np.any(np.all(local[near]@planes[:,:3].T+planes[:,3] <= padding,axis=1)):
                    return "robot_obstacle"
        return None

    def audit(self, candidate):
        start = perf_counter()
        asset = np.array(candidate["pose_base_asset"])
        tcp = asset@ASSET_TCP
        approach = tcp[:3,0]
        pre = tcp.copy()
        pre[:3,3] -= PRE*approach
        lift = tcp.copy()
        lift[2,3] += .08
        clearance = swept_table_clearance(asset, tcp, self.plane)
        # The KD-tree is over CAD vertices so obstacle sparsity cannot discard a close sample.
        gap = None
        if len(self.obstacles):
            nearby = self.obstacles[self.tree.query_ball_point(tcp[:3,3],.30)]
            if len(nearby):
                tree = cKDTree(self.local_cad)
                gap = min(float(tree.query((nearby-asset[:3,3]+h*approach)@asset[:3,:3])[0].min())
                          for h in np.linspace(0.,PRE,12))
        row = dict(candidate,table_clearance_m=float(clearance),table="pass" if clearance>=self.table_margin else "fail",
                   collision="pass" if gap is None or gap>=.0015 else "fail", min_obstacle_cad_gap_m=gap,
                   pregrasp_pose_base_tcp=pre.tolist(),pregrasp_pose_base_flange=(pre@np.linalg.inv(self.env.T_link7_tcp)).tolist(),
                   pose_base_tcp=tcp.tolist(),pose_base_link7=(tcp@np.linalg.inv(self.env.T_link7_tcp)).tolist(),
                   ik="not_checked",full_path="not_checked",validation_status="not_validated",
                   failure_category=None,failure_stage=None,ik_stages={},executed=False,execution_started=False,
                   physical_grasp_success=None,stage_wall_s={})
        def fail(category,stage):
            row.update(validation_status="fail",failure_category=category,failure_stage=stage)
            row["stage_wall_s"]["audit_total"]=perf_counter()-start
            return row
        row["stage_wall_s"]["endpoint_geometry"]=perf_counter()-start
        if row["table"]=="fail":
            return fail("table_collision","table")
        if self.filter_mode == "full" and row["collision"]=="fail":
            return fail("obstacle_collision","collision")
        load_local = (self.support_center-tcp[:3,3]) @ tcp[:3,:3]
        row["estimated_load_center_tcp_m"] = load_local.tolist()
        if self.filter_mode == "full" and (load_local[0] > .011 or abs(load_local[1]) > .014):
            return fail("off_center_contact","contact")
        q0 = self.arm.get_joint_angles()
        qs = [q0]
        for stage, target in (("pregrasp",pre),("grasp",tcp),("lift",lift)):
            clock=perf_counter()
            try:
                previous = qs[-1]
                goal = self.ik.solve(target,previous)
                if len(self.obstacles):
                    # Preserve the generator pose and table-only admission policy. Prefer
                    # an alternate elbow branch for this pose if the nearest branch hits clutter.
                    def clear_arm(candidate):
                        nodes = np.linspace(previous,candidate,int(np.ceil(np.max(np.abs(candidate-previous))/.035))+1)
                        return all(self._configuration(q,arm_links_only=True) is None for q in nodes)
                    if not clear_arm(goal):
                        try:
                            goal = self.ik.solve(target,previous,accept_solution=clear_arm,first_feasible=True)
                        except UnreachablePose:
                            pass
                qs.append(goal)
            except UnreachablePose:
                row["ik"]="fail"
                row["ik_stages"][stage]={"status":"fail"}
                row["stage_wall_s"][stage+"_ik"]=perf_counter()-clock
                return fail("ik_unreachable",stage)
            row["ik_stages"][stage]={"status":"pass","q":qs[-1].tolist()}
            row["stage_wall_s"][stage+"_ik"]=perf_counter()-clock
        row["ik"]="pass"
        clock=perf_counter()
        stages = ["pregrasp","grasp","lift"]
        if self.hold_q is not None:
            qs.append(self.hold_q)
            stages.append("post_grasp_hold")
            row["post_grasp_hold_goal_rad"] = self.hold_q.tolist()
        lift_route = []
        for stage,a,b in zip(stages,qs,qs[1:]):
            jump=float(np.max(np.abs(b-a)))
            if stage!="post_grasp_hold" and jump>(2.6 if stage=="pregrasp" else .95):
                row["full_path"]="fail"
                return fail("joint_jump",stage)
            path = np.linspace(a,b,max(2,int(np.ceil(jump/.018))+1))
            if stage=="lift":
                # Resolve a straight Cartesian lift with fixed wrist orientation.
                try:
                    seed = a
                    for dz in (.02,.04,.06):
                        intermediate = tcp.copy()
                        intermediate[2,3] += dz
                        seed = self.ik.solve(intermediate,seed)
                        lift_route.append(seed)
                except UnreachablePose:
                    row["full_path"]="fail"
                    return fail("ik_unreachable",stage)
                lift_route.append(b)
                knots = [a,*lift_route]
                if np.max(np.abs(np.diff(knots,axis=0))) > .95:
                    row["full_path"]="fail"
                    return fail("joint_jump",stage)
                curve = ContinuousJointCurve(knots,self.env.lower,self.env.upper,.3,.65,1.4)
                path = curve.position(np.linspace(0,curve.duration,int(np.ceil(curve.duration*.65/.018))+1))
                row["lift_waypoints_rad"] = np.asarray(lift_route).tolist()
            if self.filter_mode == "full":
                for q in path:
                    problem=self._configuration(q)
                    if not problem and stage in ("lift","post_grasp_hold"):
                        now = self.env.T_base_tcp(q)@np.linalg.inv(tcp)
                        payload = self.object@now[:3,:3].T+now[:3,3]
                        if stage=="post_grasp_hold" and (payload@self.plane[:3]+self.plane[3]).min() < .002:
                            problem="payload_table"
                        if self.tree.query(payload)[0].min()<.0015:
                            problem="payload_obstacle"
                    if problem:
                        row["full_path"]="fail"
                        return fail(problem,stage)
        row.update(full_path="pass",validation_status="pass")
        row["stage_wall_s"].update(path=perf_counter()-clock,audit_total=perf_counter()-start)
        return row

    def execute(self,row):
        env,arm=self.env,self.arm
        initial=env.body_position_base("target")[2]
        row.update(execution_started=True, two_finger_contact=False,physical_grasp_success=False,
                   lift_dz_m=0.,stage_sim_s={},execution_events=[])
        labels = dict(open="[1/7] 张爪",pregrasp="[2/7] 移动至预抓位",grasp="[3/7] 接近至抓取位",
                      close="[4/7] 力控闭爪",lift="[5/7] 垂直抬升 8 cm",
                      post_grasp_hold="[6/7] 运动至真机持物位",hold="[7/7] 保持 1.0 s")
        def event(stage,status,message):
            row["execution_events"].append(dict(stage=stage,status=status,sim_time_s=float(env.data.time),message=message))
            print(f"[4/4]{message}",flush=True)
        def act(name,fn,*args,**kwargs):
            event(name,"start",labels[name])
            wall,sim=perf_counter(),env.data.time
            try:
                return fn(*args,**kwargs)
            finally:
                row["stage_wall_s"][name]=perf_counter()-wall
                row["stage_sim_s"][name]=env.data.time-sim
        stage="open"
        try:
            act(stage,arm.open_gripper,.1,.5)
            for stage in ("pregrasp","grasp"):
                act(stage,arm.move_joints,row["ik_stages"][stage]["q"],allow_table_contact_settle=(stage=="grasp"))
            row["approach_settle"]=arm.last_approach
            if arm.last_approach["table_contact"]:
                event(stage,"contact_settled",f"[接触停稳] TCP 距指令 {1000*arm.last_approach['tcp_error_m']:.2f} mm")
            row["executed"]=True
            row["measured_pose_base_tcp"]=env.T_base_tcp().tolist()
            row["measured_joints_rad"]=arm.get_joint_angles().tolist()
            stage="close"
            feedback=act(stage,arm.close_gripper,0.,.75)
            row["close_feedback"]=dict(force_n=feedback.force,opening_m=feedback.value)
            row["two_finger_contact"]=env.check_two_finger_contact("target")
            event(stage,"feedback",f"[闭爪反馈] {feedback.force:.3f} N，开口 {feedback.value*1000:.2f} mm，双指接触={row['two_finger_contact']}")
            if not row["two_finger_contact"]:
                row.update(failure_category="missing_target_contact",failure_stage=stage)
                return
            stage="lift"
            before_lift = env.T_base_tcp()[:3,3].copy()
            def lift_from_feedback():
                # The contact endpoint differs from the sampled pose. Lift vertically from feedback.
                seed = arm.get_joint_angles()
                measured = env.T_base_tcp()
                route = []
                for dz in (.02,.04,.06,.08):
                    lift = measured.copy()
                    lift[2,3] += dz
                    previous = seed
                    seed = self.ik.solve(lift,seed,first_feasible=True)
                    if np.max(np.abs(seed-previous))>.95:
                        raise RuntimeError("Discontinuous contact-release lift")
                    route.append(seed)
                if self.filter_mode=="full":
                    curve = ContinuousJointCurve([arm.get_joint_angles(),*route],env.lower,env.upper,.3,.65,1.4)
                    for node in curve.position(np.linspace(0,curve.duration,int(np.ceil(curve.duration*.65/.018))+1)):
                        problem = self._configuration(node)
                        if problem:
                            raise RuntimeError(f"Contact-release path rejected: {problem}")
                row["measured_lift_waypoints_rad"]=np.asarray(route).tolist()
                arm.move_joint_waypoints(route)
            act(stage,lift_from_feedback)
            displacement = env.T_base_tcp()[:3,3]-before_lift
            row["release_tcp_dz_m"] = float(displacement[2])
            row["release_tcp_dxy_m"] = float(np.linalg.norm(displacement[:2]))
            row["release_lift_dz_m"]=float(env.body_position_base("target")[2]-initial)
            if row["release_lift_dz_m"] < .05 or not env.check_two_finger_contact("target"):
                row.update(failure_category="lost_payload",failure_stage=stage)
                return
            if self.hold_q is not None:
                stage="post_grasp_hold"
                act(stage,arm.move_joints,row["post_grasp_hold_goal_rad"],velocity=.45,acceleration=.8)
            stage="hold"
            row["hold_trace"] = {}
            row["physical_grasp_success"]=act(stage,env.check_lift_hold_success,"target",initial,lift_dz_m=.05,
                                             hold_s=1.,joint_goal=self.hold_q,report=row["hold_trace"])
            row["hold_joints_measured_rad"]=arm.get_joint_angles().tolist()
            if self.hold_q is not None:
                row["hold_joint_max_error_deg"]=float(np.rad2deg(np.max(np.abs(arm.get_joint_angles()-self.hold_q))))
                if row["hold_joint_max_error_deg"] > .5:
                    row.update(physical_grasp_success=False,failure_category="hold_pose_tracking",failure_stage=stage)
                    return
            if not row["physical_grasp_success"]:
                row.update(failure_category="lost_payload",failure_stage=stage)
        except (RuntimeError,UnreachablePose) as err:
            row.update(failure_category="motion_tracking",failure_stage=stage,execution_error=str(err))
        finally:
            if stage=="grasp":
                row["approach_settle"]=arm.last_approach
            if row.get("failure_stage"):
                reason = row.get("execution_error") or row["failure_category"]
                event(stage,"aborted",f"[中止] {stage}: {reason}")
            else:
                event(stage,"finished","[完成] 持物验证通过")
            row["lift_dz_m"]=float(env.body_position_base("target")[2]-initial)
            if not row["executed"]:
                row["physical_grasp_success"]=None

    def repairs(self, raw):
        """Bounded, observation-only pose corrections in the same parent family."""
        from scipy.spatial.transform import Rotation
        from .genx_bridge import topdown_tcp

        nominal = topdown_tcp(self.object,self.plane,0.)
        center = nominal[:3,3]
        nearby = self.obstacles[np.linalg.norm(self.obstacles[:,:2]-center[:2],axis=1)<.105]
        away = np.zeros(2)
        if len(nearby):
            away = center[:2]-np.median(nearby[:,:2],axis=0)
            away /= max(np.linalg.norm(away),1e-9)
        axis = np.r_[-away[1],away[0],0]
        tilts = [Rotation.from_rotvec(axis*np.deg2rad(a)).as_matrix()
                 for a in ((0,10,20) if len(nearby) else (0,))]
        values,vectors = np.linalg.eigh(np.cov(self.object[:,:2].T))
        elongation = np.sqrt(values[-1]/max(values[0],1e-12))
        variants = []
        for parent in raw:
            if not parent["retained_by_sampler_topk"]:
                continue
            original = np.asarray(parent["pose_base_asset"])@ASSET_TCP
            if original[2,0]>-.7:
                continue
            jaw = original[:2,2]
            yaw = np.arctan2(-jaw[0],jaw[1])
            for shift in (0.,-15.,15.,-25.,25.):
                for swap in (0.,np.pi):
                    for tilt in tilts:
                        goal = topdown_tcp(self.object,self.plane,yaw+swap+np.deg2rad(shift))
                        goal[:3,:3] = tilt@goal[:3,:3]
                        goal[:2,3] += .003*away
                        # Raise just enough to clear the lowest open-jaw CAD vertex
                        # on the measured tilted plane. Keep the same parent repair budget.
                        asset = goal @ np.linalg.inv(ASSET_TCP)
                        bottom = np.min(self.local_cad @ (asset[:3,:3].T @ self.plane[:3]))
                        clearance = bottom + self.plane[:3]@asset[:3,3] + self.plane[3]
                        goal[2,3] += max(0.,MARGIN+.0005-clearance)/self.plane[2]
                        dp = np.linalg.norm(goal[:3,3]-original[:3,3])
                        symmetry = np.diag([1,-1,-1]) if swap else np.eye(3)
                        ang = Rotation.from_matrix(goal[:3,:3].T@original[:3,:3]@symmetry).magnitude()
                        if dp>.022 or ang>np.deg2rad(30):
                            continue
                        variants.append(dict(generator_index=parent["generator_index"],genx_score=parent["genx_score"],
                                             method="bounded_contact_repair",pose_base_asset=(goal@np.linalg.inv(ASSET_TCP)).tolist(),
                                             correction_m=float(dp),correction_rad_mod_symmetry=float(ang),jaw_swap=bool(swap),
                                             jaw_blocker_alignment=abs(float(away@goal[:2,2])),
                                             along_object=abs(float(vectors[:,-1]@goal[:2,2])) if elongation>1.7 else 0.))
        return sorted(variants,key=lambda v:(round(v["along_object"]+.25*v["jaw_blocker_alignment"],3),-v["genx_score"],v["correction_rad_mod_symmetry"],v["jaw_swap"]))
