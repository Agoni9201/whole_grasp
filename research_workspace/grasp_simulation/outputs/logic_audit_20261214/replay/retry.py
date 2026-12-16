"""Offline MuJoCo audit replay. Run from grasp_simulation with PYTHONPATH=."""

import os
os.environ.setdefault("MUJOCO_GL", "egl")

def main():
    from sim_framework.state_machine import ThreeLayerController, FrameworkConfig, ExecutionResult
    from sim_framework.contracts import VLMDecision, PerceptionGraspFeedback
    from sim_framework.layout_loader import load_layout
    from unittest.mock import Mock
    from types import SimpleNamespace
    import numpy as np
    env = load_layout('layouts/real_tomato_corridor.yaml')
    try:
        env.advance(1.2)
        c = ThreeLayerController(env, FrameworkConfig(vlm_mode='rule'))
        ids = [int(env.model.body(n).id) for n in env.object_names if n != 'target']
        c.arbiter.decide = Mock(side_effect=[VLMDecision('CLEAR_OBSTACLE', ids, 'mock', 0.0, 'rule') for _ in range(2)])
        events = []

        def acquire(i, **kw):
            events.append(('probe', i, [f.view_label for f in c.archive.frames]))
            if i == ids[0]:
                return (PerceptionGraspFeedback(i, 'GRASPABLE', True), object())
            return (PerceptionGraspFeedback(i, 'UNGRASPABLE', False), None)
        c.bridge.acquire_and_select = acquire

        def fail(name, *a, **kw):
            events.append(('simulated execution failure', name))
            return (ExecutionResult(name, 'clear_obstacle', 'mock', execution_started=True, preflight_passed=True, failure_stage='lift', failure_reason='lost_payload_during_lift'), [])
        c._execute_candidates = fail
        c.executor.retract_to_observation = lambda name: events.append(('recover', name))
        print('mock retry result', c.run_episode('real_tomato_corridor').status, events)
    finally:
        env.close()
    env = load_layout('layouts/real_tomato_corridor.yaml')
    try:
        env.advance(1.2)
        c = ThreeLayerController(env, FrameworkConfig(vlm_mode='rule'))
        orig = c.arbiter.decide

        def decide(*a, **kw):
            d = orig(*a, **kw)
            fb = kw.get('feedback')
            if fb:
                print('original rule', d.candidate_queue, fb.to_dict())
            if fb and fb.failure_reason == 'EXECUTION_FAILED':
                tried.append(None)
                return VLMDecision('ATTEMPT_GRASP', [], 'repeat after failed grasp', 0.0, 'rule') if len(tried) == 1 else VLMDecision('ABORT', [], 'stop', 0.0, 'rule')
            return d
        tried = []
        c.arbiter.decide = decide
        r = c.run_episode('real_tomato_corridor')
        for s in r.decision_log:
            ex = s.get('execution') or {}
            print(s['decision']['action'], ex.get('candidate_id'), ex.get('failure_reason'), ex.get('lift_dz_m'))
        print('one extra target retry', r.status, r.cleared_objects)
    finally:
        env.close()


if __name__ == "__main__":
    main()
