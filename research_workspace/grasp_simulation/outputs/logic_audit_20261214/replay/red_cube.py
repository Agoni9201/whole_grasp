"""Offline MuJoCo audit replay. Run from grasp_simulation with PYTHONPATH=."""

import os
os.environ.setdefault("MUJOCO_GL", "egl")

def main():
    from sim_framework.layout_loader import load_layout
    from sim_framework.state_machine import ThreeLayerController, FrameworkConfig
    env = load_layout('layouts/real_red_cube_partial_stack.yaml')
    try:
        env.advance(1.2)
        c = ThreeLayerController(env, FrameworkConfig(vlm_mode='rule', max_trajectory_preflights=16))
        execute = c.executor.execute_pick

        def traced(body, candidate, **kw):
            r = execute(body, candidate, **kw)
            print(body, candidate.candidate_id, 'preflight' if kw.get('preflight_only') else 'execute', r.preflight_passed, r.failure_reason, r.lift_dz_m, r.hold_trace)
            return r
        c.executor.execute_pick = traced
        r = c.run_episode('real_red_cube_partial_stack')
        print(r.status, r.cleared_objects)
    finally:
        env.close()


if __name__ == "__main__":
    main()
