"""CPU-only check on saved final poses. Run via grasp_simulation/.venv/bin/python."""
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from diag_guidance import OpenGripperCollision, measure_contact, load_layout, ASSET_TCP
from sim_backend import NeroIK

def blocks(name):
    data = json.loads((HERE.parent / name).read_text())
    return {(r['layout'], r['seed']): r for r in data['runs']}

a = blocks('diag_b0_b1_b2_b3_ours_complete.json')
b = blocks('diag_phase4_stage2_1207_reg_j15.json')
assert a.keys() == b.keys()
for layout in sorted({k[0] for k in a}):
    env = load_layout(ROOT / 'layouts' / (layout+'.yaml'), scene_seed=0)
    try:
        env.advance(1.2)
        checker = OpenGripperCollision(env)
        ik = NeroIK(env, global_seeds=0)
        to_link7 = ASSET_TCP @ np.linalg.inv(env.T_link7_tcp)
        # Exploratory offsets motivated by apple. Apply symmetrically to both arms on all layouts.
        for name, source, method in [('B1', a, 'B1_genx_j15'), ('Ours', b, 'teacher')]:
            offsets = (0, -10, 5, 10)
            for offset in offsets:
                diff, hits = Counter(), Counter()
                for key in sorted(k for k in a if k[0] == layout):
                    q = np.array(b[key]['observation_q'])
                    for c in source[key]['methods'][method]['candidates']:
                        pose = np.array(c['pose_base_asset'])
                        plane = np.array(b[key]['table_plane_base'])
                        assert np.isclose(np.linalg.norm(plane[:3]), 1.)
                        pose[:3,3] += offset * 0.001 * plane[:3]
                        updated = measure_contact({'pose_base_asset':pose}, checker)
                        depths = updated['collision_depth_mm']
                        hits['target'] += int(depths.get('target',0) > .5)
                        hits['table'] += int(depths.get('table',0) > .5)
                        hits['obs'] += int(any(n not in ('table','target') and v > .5 for n,v in depths.items()))
                        target = env.T_world_base @ pose @ to_link7
                        updated['ik_reachable'] = ik._dls(target, q) is not None
                        updated['eff_ik'] = updated['effective'] and updated['ik_reachable']
                        for flag in ['collides','both_jaws_contact','effective','ik_reachable','eff_ik']:
                            ref = c[flag] if flag != 'eff_ik' else c['effective'] and c['ik_reachable']
                            diff[flag] += int(updated[flag] != ref)
                            hits[flag] += int(updated[flag])
                record = dict(layout=layout, arm=name, offset_mm=offset, counts=dict(hits))
                if offset == 0:
                    record['changed_flags'] = dict(diff)
                print(json.dumps(record), flush=True)
                if offset == 0 and any(diff.values()):
                    raise ValueError('Zero offset differs from archive')
    finally:
        env.close()
