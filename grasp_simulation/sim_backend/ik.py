"""Seeded inverse kinematics on the calibrated MJCF chain; output is seven radians."""
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .env import ASSETS, as_transform


class UnreachablePose(ValueError):
    """No in-limit solution attained the requested pose tolerance."""


class NeroIK:
    def __init__(self, env, *, backend="dls", seed=0, global_seeds=8):
        self.env = env
        self.data = mj.MjData(env.model)
        self.link = env.model.body("nero_link7").id
        self.global_seeds = np.random.default_rng(seed).uniform(env.lower, env.upper, (global_seeds, 7))
        self.trac = None
        if backend == "trac_ik":
            from trac_ik import TracIK
            self.trac = TracIK(base_link_name="base_link", tip_link_name="link7",
                               urdf_path=str(ASSETS / "agilex_nero/nero_description/urdf/nero_description.urdf"),
                               timeout=.025, epsilon=1e-5, solver_type="Distance")
        elif backend != "dls":
            raise ValueError("Expected dls or trac_ik")

    def _dls(self, target, seed):
        env, d = self.env, self.data
        q = seed.copy()
        jac = np.empty((6, env.model.nv))
        b = d.body(self.link)
        # Scale rotation into length units when forming the DLS normal equations.
        for _ in range(110):
            d.qpos[env.q_indices] = q
            mj.mj_kinematics(env.model, d)
            mj.mj_comPos(env.model, d)
            dp = target[:3, 3] - b.xpos
            dr = Rotation.from_matrix(target[:3, :3] @ b.xmat.reshape(3, 3).T).as_rotvec()
            if np.linalg.norm(dp) < .00008 and np.linalg.norm(dr) < .0005:
                return q
            mj.mj_jacBody(env.model, d, jac[:3], jac[3:], self.link)
            J = jac[:, env.dof_indices].copy()
            J[3:] *= .25
            error = np.r_[dp, .25 * dr]
            dq = J.T @ np.linalg.solve(J @ J.T + .012**2 * np.eye(6), error)
            updated = np.clip(q + dq / max(1., np.max(np.abs(dq))/.18), env.lower, env.upper)
            if np.linalg.norm(updated-q) < 1e-8:
                break
            q = updated
        return None

    def solve(self, target, q_current=None, *, frame="tcp", first_feasible=False, accept_solution=None):
        env = self.env
        if q_current is None:
            with env.lock:
                q_current = env.data.qpos[env.q_indices]
        q = env.clamp_measured_q(q_current)
        requested = as_transform(target)
        if frame not in ("link7", "tcp"):
            raise ValueError("Expected link7 or tcp")
        flange = requested if frame == "link7" else requested @ np.linalg.inv(env.T_link7_tcp)
        world = env.T_world_base @ flange
        neutral = np.zeros(7)
        seeds = [q, neutral, *(q + k*(neutral-q) for k in (.25, .5, .75, -.25, 1.25)), *self.global_seeds]
        if accept_solution is not None:
            # Swivel the redundant elbow about the shoulder to explore the same flange pose.
            for angle in (.45,-.45,.9,-.9,1.35,-1.35):
                swivel = q.copy()
                swivel[2] += angle
                swivel[4] -= angle/2
                seeds.append(np.clip(swivel,env.lower,env.upper))
        best, best_cost = None, np.inf
        for seed in seeds:
            if np.any(seed < env.lower) or np.any(seed > env.upper):
                continue
            if self.trac is None:
                sol = self._dls(world, seed)
            else:
                sol = self.trac.ik(flange[:3, 3], flange[:3, :3], seed_jnt_values=seed)
            if sol is None:
                continue
            try:
                sol = env.validate_q(sol)
            except ValueError:
                continue
            actual = env.T_base_tcp(sol) if frame == "tcp" else env.T_base_link7(sol)
            dp = np.linalg.norm(actual[:3, 3] - requested[:3, 3])
            dr = Rotation.from_matrix(requested[:3, :3] @ actual[:3, :3].T).magnitude()
            if dp >= .0005 or dr >= np.deg2rad(.25):
                continue
            delta = (sol - q) * [1., 1., 1., 1., 1., 1., .35]
            cost = np.linalg.norm(delta) + .25 * np.max(np.abs(delta))
            if cost < best_cost and (accept_solution is None or accept_solution(sol)):
                best, best_cost = sol.copy(), cost
                if first_feasible or cost == 0:
                    break
        if best is None:
            raise UnreachablePose(f"No in-limit solution for {frame} at {requested[:3, 3]}")
        return best
