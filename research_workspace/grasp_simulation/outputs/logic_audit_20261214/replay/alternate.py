"""Offline MuJoCo audit replay. Run from grasp_simulation with PYTHONPATH=."""

import os
os.environ.setdefault("MUJOCO_GL", "egl")

def main():
    from sim_framework.state_machine import ThreeLayerController, FrameworkConfig
    from sim_framework.contracts import VLMDecision
    from sim_framework.layout_loader import load_layout
    import numpy as np
    from scipy.spatial.transform import Rotation
    env = load_layout('layouts/real_tomato_corridor.yaml')
    try:
        env.advance(1.2)
        c = ThreeLayerController(env, FrameworkConfig(vlm_mode='rule'))
        past = []
        orig = c.arbiter.decide

        def decide(*a, **kw):
            if len(past) >= 3:
                return VLMDecision('ABORT', [], 'stop', 0.0, 'rule')
            return VLMDecision('ATTEMPT_GRASP', [], 'try another', 0.0, 'rule')
        c.arbiter.decide = decide
        run = c.executor.execute_pick

        def similar(a, b):
            delta = np.linalg.norm(a[:3, 3] - b[:3, 3])
            theta = Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()
            return delta <= 0.01 and theta <= np.deg2rad(20.0)

        def trace(name, candidate, **kw):
            r = run(name, candidate, **kw)
            if not kw.get('preflight_only'):
                past.append(np.asarray(candidate.pose_base_tcp))
                print('execute', candidate.candidate_id, past[-1][:3, 3].tolist(), r.success, r.failure_reason, r.lift_dz_m)
            return r
        c.executor.execute_pick = trace
        gen = c.generator.generate

        def filt(*a, **kw):
            rows = gen(*a, **kw)
            return [r for r in rows if not any((similar(np.asarray(r.pose_base_tcp), p) for p in past))]
        c.generator.generate = filt
        r = c.run_episode('real_tomato_corridor')
        print(r.status, r.total_clear_rounds, r.total_side_views)
    finally:
        env.close()


if __name__ == "__main__":
    main()
