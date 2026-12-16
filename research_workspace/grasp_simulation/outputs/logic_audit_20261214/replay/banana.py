"""Offline MuJoCo audit replay. Run from grasp_simulation with PYTHONPATH=."""

import os
os.environ.setdefault("MUJOCO_GL", "egl")

def main():
    import numpy as np, mujoco as mj
    from sim_framework.layout_loader import load_layout
    from sim_framework.state_machine import ThreeLayerController, FrameworkConfig
    e = load_layout('layouts/real_banana_between_packs.yaml')
    try:
        e.advance(1.2)
        c = ThreeLayerController(e, FrameworkConfig(vlm_mode='rule'))
        arm = c.executor.arm
        move = arm.move_joint_waypoints

        def wrapped(path, **kw):
            try:
                return move(path, **kw)
            except RuntimeError:
                print('joint max error rad', max(abs(arm.get_joint_angles() - path[-1])), 'tcp error mm', np.linalg.norm(e.T_base_tcp(path[-1])[:3, 3] - e.T_base_tcp()[:3, 3]) * 1000)
                for idx, pair in enumerate(e.data.contact):
                    ids = e.model.geom_bodyid[pair.geom]
                    names = [e.model.body(int(i)).name for i in ids]
                    f = np.zeros(6)
                    mj.mj_contactForce(e.model, e.data, idx, f)
                    print('contact', names, round(pair.dist * 1000, 3), 'mm', round(f[0], 3), 'N')
                raise
        arm.move_joint_waypoints = wrapped
        execute = c.executor.execute_pick

        def show(name, candidate, **kw):
            r = execute(name, candidate, **kw)
            print(name, candidate.candidate_id, 'preflight only', bool(kw.get('preflight_only')), 'audit passed', r.preflight_passed, 'error', r.failure_stage, r.failure_reason)
            return r
        c.executor.execute_pick = show
        res = c.run_episode('real_banana_between_packs')
        print(res.status, res.decision_log[-1].get('retract_failure_reason'))
    finally:
        e.close()


if __name__ == "__main__":
    main()
