"""Offline MuJoCo audit replay. Run from grasp_simulation with PYTHONPATH=."""

import os
os.environ.setdefault("MUJOCO_GL", "egl")

def main():
    from pathlib import Path
    from sim_framework.state_machine import ThreeLayerController, FrameworkConfig
    from sim_framework.layout_loader import load_layout
    from sim_framework.vlm_arbiter import build_instance_summaries
    import numpy as np, json, traceback

    def inspect_layout(f):
        env = load_layout(f)
        try:
            env.advance(1.2)
            c = ThreeLayerController(env, FrameworkConfig(vlm_mode='rule'))
            b = c.bridge
            decide = c.arbiter.decide

            def traced_decide(rgb, ss, tid, **kw):
                d = decide(rgb, ss, tid, **kw)
                print('L3', c.archive.frames[-1].view_label, 'queue', d.candidate_queue, d.reason, 'visible', [(s.instance_id, s.body_name, round(s.z_max_base, 3)) for s in ss])
                return d
            c.arbiter.decide = traced_decide
            acquire = b.acquire_and_select

            def inspect(i, **kw):
                fb, cand = acquire(i, **kw)
                print('L2', i, fb.status, fb.failure_reason, fb.blocking_ratio, fb.used_side_views, 'selected', cand.candidate_id if cand else '-', [(r['candidate_count'], r['endpoint_ik_checked'], r['trajectory_preflight_checked']) for r in b.last_trace['probe_rounds']])
                return (fb, cand)
            b.acquire_and_select = inspect
            execute = c.executor.execute_pick

            def pick(name, cand, **kw):
                r = execute(name, cand, **kw)
                if not kw.get('preflight_only'):
                    print('L1', name, r.success, r.failure_stage, r.failure_reason, 'target displacement or max other mm', None if r.max_other_body_displacement_m is None else round(1000 * r.max_other_body_displacement_m, 3))
                return r
            c.executor.execute_pick = pick
            r = c.run_episode(f.stem)
            print('status', r.status, r.total_clear_rounds, r.cleared_objects)
            print(json.dumps(r.to_dict(), ensure_ascii=False))
        finally:
            env.close()
    for f in sorted(Path('layouts').glob('*.yaml')):
        print('###', f)
        try:
            inspect_layout(f)
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    main()
