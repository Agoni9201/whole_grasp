"""Offline MuJoCo audit replay. Run from grasp_simulation with PYTHONPATH=."""

import os
os.environ.setdefault("MUJOCO_GL", "egl")

def main():
    from dataclasses import replace
    from io import BytesIO
    from unittest.mock import patch
    import json
    import numpy as np
    from sim_framework.state_machine import ThreeLayerController, FrameworkConfig
    from sim_framework.contracts import PerceptionGraspFeedback
    from sim_framework.vlm_arbiter import VLMArbiter, build_instance_summaries
    from sim_framework.layout_loader import load_layout
    from sim_backend import SimSceneManager
    from pathlib import Path
    for path in sorted(Path('layouts').glob('*.yaml')):
        e = load_layout(path)
        try:
            poses = {n: e.body_position_base(n) for n in e.object_names}
            e.advance(1.2)
            for n in e.object_names:
                if np.linalg.norm(poses[n] - e.body_position_base(n)) > 0.01:
                    print(path.stem, n, 'initial xyz mm', np.round(1000 * poses[n], 2), 'settled xyz mm', np.round(1000 * e.body_position_base(n), 2))
        finally:
            e.close()
    for path in ('S2_Moderate_Blind', 'S3_Heavy_Blocked', 'real_cucumber_clutter'):
        env = SimSceneManager().build(path, 0) if path.startswith('S') else load_layout('layouts/' + path + '.yaml')
        try:
            env.advance(1.2)
            c = ThreeLayerController(env, FrameworkConfig(vlm_mode='rule'))
            b = c.bridge
            b._capture('initial')
            a = c.archive
            f = a.frames[0]
            t = c.target_id
            ss = build_instance_summaries(env, f, t)
            print(path, 'first decision', c.arbiter.decide(None, ss, t, cleared_ids=set(), failed_ids=set()).to_dict())
            for j in range(2):
                fb, chosen = b.acquire_and_select(t, max_side_views=0)
                rows = b.last_trace['probe_rounds'][0]['candidates']
                print(path, 'frames', len(a.frames), 'status', fb.status, fb.failure_reason, 'supported', sum((r['outcome'] == 'supported' for r in rows)), 'selected', chosen.candidate_id if chosen else None)
                if j == 0:
                    a.add_frame(replace(f, view_label='copy'))
            if path == 'S2_Moderate_Blind':
                print('K', f.K.tolist(), 'physical u,v half-extent approx', np.array([320, 180]) / np.diag(f.K)[:2])
                api = VLMArbiter(FrameworkConfig(vlm_mode='vlm', fast_gate=False), api_base='https://mock.invalid', api_key='dummy')
                for q in ([999], [t], [], [15, 15], None):
                    body = json.dumps({'choices': [{'message': {'content': json.dumps({'action': 'CLEAR_OBSTACLE', 'candidate_queue': q})}}]}).encode()
                    with patch('urllib.request.urlopen', return_value=BytesIO(body)):
                        try:
                            d = api.decide(f.rgb, ss, t, cleared_ids=set(), failed_ids=set())
                            print('mock queue', q, 'accepted', d.candidate_queue)
                            for i in d.candidate_queue:
                                env.model.body(i)
                        except Exception as ex:
                            print('mock queue', q, 'error', type(ex).__name__, str(ex)[:110])
            if path == 'real_cucumber_clutter':
                for reason, ratio in [('EXECUTION_FAILED', {}), ('IK_UNREACHABLE', {}), ('OBSTACLE_BLOCKED', {'15': 1.0})]:
                    fb = PerceptionGraspFeedback(t, 'UNGRASPABLE', True, 0, reason, list(map(int, ratio)), ratio)
                    print('mock feedback', reason, ratio, 'ranked', c.arbiter.decide(None, ss, t, cleared_ids=set(), failed_ids=set(), feedback=fb).candidate_queue)
        finally:
            env.close()


if __name__ == "__main__":
    main()
