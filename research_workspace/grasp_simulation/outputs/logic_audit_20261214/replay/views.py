"""Offline MuJoCo audit replay. Run from grasp_simulation with PYTHONPATH=."""

import os
os.environ.setdefault("MUJOCO_GL", "egl")

def main():
    from sim_backend import SimSceneManager
    from sim_framework.state_machine import ThreeLayerController, FrameworkConfig
    from sim_framework.layout_loader import load_layout

    def inspect(scene, mode):
        env = SimSceneManager().build(scene, 0) if scene.startswith('S') else load_layout('layouts/' + scene + '.yaml')
        try:
            env.advance(1.2)
            c = ThreeLayerController(env, FrameworkConfig(vlm_mode='rule', nbv_mode=mode))
            b = c.bridge
            acquire = b.acquire_and_select

            def traced(i, **kw):
                before = [f.view_label for f in c.archive.frames]
                fb, x = acquire(i, **kw)
                print(mode, scene, i, before, '->', [f.view_label for f in c.archive.frames], fb.status, fb.failure_reason, fb.used_side_views, [(r['candidate_count'], r['selected_id']) for r in b.last_trace['probe_rounds']])
                return (fb, x)
            b.acquire_and_select = traced
            r = c.run_episode(scene)
            print(mode, scene, r.status, r.total_side_views)
        finally:
            env.close()
    inspect('S4_MultiLayer', 'single_view')
    inspect('S4_MultiLayer', 'fixed_3view')


if __name__ == "__main__":
    main()
