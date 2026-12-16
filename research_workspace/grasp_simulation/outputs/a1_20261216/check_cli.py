"""Check the saved outputs of both offline CLI entry points against the A1 weights."""
import json,hashlib
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[3]
out=root/'genx_adapter/outputs/stage1_1207_reg_a1_20261216'
def read(p):
    return json.loads(p.read_text())
sha=hashlib.sha256((out/'best.pt').read_bytes()).hexdigest()
val=read(out/'split_manifest.json')['splits']['val']
info=read(out/'infer_val.json')
report=read(out/'eval_val/eval_summary.json')
assert info['weights_sha256']==report['weights_sha256']==sha
assert report['use_recorded_table_plane'] and report['scenes']['val']==val
assert len(val)==13 and len(info['runs'])==52
data={r['scene_id']:r for p in (root/'data/train1207').rglob('scene_meta.json') for r in [read(p)]}
for sid in val:
    m=data[sid]
    plane=m['configuration'].get('table_plane') or [0.,0.,1.,-m['table_height_m']]
    center=np.array(m['T_base_genx_centered_camera'])[:3,3]
    expected=np.r_[plane[:3],-plane[3],center@plane[:3]+plane[3],m['required_table_clearance_m']]
    records=[r for r in info['runs'] if r['scene_id']==sid]
    assert sorted(r['strength'] for r in records)==[0.,.1,.5,1.]
    for r in records:
        np.testing.assert_allclose(r['scene_geometry'][17:23],expected,atol=1e-7,rtol=0)
        assert r['initial_noise_equal'] and r['seed']==42 and len(r['candidates'])==128
assert len(report['by_split_lambda'])==1
r=report['by_split_lambda'][0]
assert r['runs']==13 and r['all128']['n']==1664 and r['top40']['n']==520 and r['lambda']==1
print('OK: 52 inference batches x 128 candidates, table features verified on all 13 validation scenes.')
print('A1 recorded-plane Stage 1 (no J15, seed 42) validation:',r)
