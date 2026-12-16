"""Offline MuJoCo audit replay. Run from grasp_simulation with PYTHONPATH=."""

import os
os.environ.setdefault("MUJOCO_GL", "egl")

def main():
    from unittest.mock import patch
    import numpy as np
    from sim_framework.state_machine import ThreeLayerController, FrameworkConfig, run_three_layer_episode
    from sim_framework.layout_loader import load_layout
    from sim_backend import SimSceneManager
    from sim_framework._grasp_probe import GraspProbe
    from dataclasses import replace
    for scene in ['S2_Moderate_Blind', 'real_cucumber_clutter']:
        env = SimSceneManager().build(scene, 0) if scene.startswith('S') else load_layout('layouts/' + scene + '.yaml')
        try:
            env.advance(1.2)
            c = ThreeLayerController(env, FrameworkConfig(vlm_mode='rule', nbv_mode='single_view'))
            b = c.bridge
            b._capture('initial')
            first = c.archive.frames[0]
            for flag in ['unaltered', 'remove_shadow_only', 'duplicate']:
                if flag == 'duplicate':
                    c.archive.add_frame(replace(first, view_label='copy'))
                from contextlib import nullcontext
                with patch('sim_framework._grasp_probe._shadow_witnesses', return_value=np.empty((0, 3))) if flag == 'remove_shadow_only' else nullcontext():
                    fb, x = b.acquire_and_select(c.target_id, max_side_views=0)
                    trace = b.last_trace['probe_rounds'][0]
                    print(scene, flag, fb.status, fb.failure_reason, 'chosen', x.candidate_id if x else '-', 'supported', [r['candidate_id'] for r in trace['candidates'] if r['outcome'] == 'supported'], 'failures', trace['trajectory_failures'])
                if flag == 'duplicate' and scene.startswith('S'):
                    r = c.executor.execute_pick('target', x)
                    print('duplicate execution', r.success, r.lift_dz_m, r.hold_trace)
        finally:
            env.close()
    for limit in [6, 16]:
        r = run_three_layer_episode('real_red_cube_partial_stack', layout='layouts/real_red_cube_partial_stack.yaml', config=FrameworkConfig(vlm_mode='rule', max_trajectory_preflights=limit))
        print('preflight_limit', limit, r.status, r.cleared_objects, [(s['decision']['action'], s.get('feedback', {}).get('failure_reason')) for s in r.decision_log])


if __name__ == "__main__":
    main()
