"""Record the original training labels, correction severity, independent physical observations, and P1 weights."""
from pathlib import Path
from collections import Counter
import json, sys, csv, hashlib
import numpy as np
from types import SimpleNamespace
import torch,yaml
here=Path(__file__).resolve().parent
root=here.parents[2]
sys.path[:0]=[str(root),str(root/'whole_grasp_latest')]
from genx_adapter.dataset_1201 import load_scene
from genx_adapter.scripts.audit_compact import read_pose,error_norms
from genx_adapter.data import scene_inputs
from tools.verify_genx_training_data import verify_scene
from genx_adapter.model import load_adapter
from genx_adapter.evaluate_m2 import geometry_context,table_clearance

def read(p):
    return json.loads(p.read_text())
def report(name,rows):
    with (here/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def run():
    a1=here.parent/'stage1_1207_reg_a1_20261216'
    _,meta=load_adapter(a1/'best.pt')
    splits=meta['splits']
    assert len(set().union(*splits.values()))==sum(map(len,splits.values()))
    sources={}
    for folder in ('train1207','test1207'):
        for p in sorted((root/'data'/folder).rglob('scene_meta.json')):
            m=read(p)
            assert m['scene_id'] not in sources
            sources[m['scene_id']]=p
    manifest=[]; rows=[]; seen=set(); labels=set()
    for name in ('train','val','test'):
        for sid in splits[name]:
            p=sources[sid]
            m=read(p)
            folder=p.parent
            files=['scene_meta.json','object_points.npy','environment_points.npy','raw_grasps.json','refined_grasps.json']
            payloads={f:(folder/f).read_bytes() for f in files}
            scene_inputs(payloads,root/'whole-grasp')
            assert m['training_complete'] and not m['recording_errors']
            sha=hashlib.sha256
            objsha=m['object_points']['sha256']
            assert objsha not in seen
            seen.add(objsha)
            raw=read(folder/'raw_grasps.json')
            assert len({c['candidate_id'] for c in raw})==len(raw)
            for c in raw:
                assert sha(np.asarray(c['pose_base_asset'],dtype=np.float64).tobytes()).hexdigest()==c['original_pose_sha256']
            refined=read(folder/'refined_grasps.json')
            assert len({c['variant_id'] for c in refined})==len(refined)
            byte_delta=sum(len(x) for x in payloads.values())-m['storage_bytes']
            try:
                verify_scene(folder)
            except AssertionError as e:
                if 'recorded bytes do not match actual files' not in str(e) or byte_delta==0:raise
            manifest.append(dict(split=name,scene=sid,capture=p.parts[-5],object=m['object_id'],
                                 byte_delta=byte_delta,**{f:sha(v).hexdigest() for f,v in payloads.items()}))
            if name!='train':continue
            base=load_scene(p,root/'whole-grasp',use_recorded_table_plane=True)
            filtered=load_scene(p,root/'whole-grasp',use_recorded_table_plane=True,mask_failed=True)
            vertices,_,_,_,height,margin,offset=geometry_context(m,root/'whole-grasp')
            plane=m['configuration'].get('table_plane') or [0.,0.,1.,-height]
            by_id={r['variant_id']:r for r in refined}
            original={r['candidate_id']:r for r in raw}
            pairs=iter(zip(base.b_pairs,filtered.b_pairs,strict=True))
            for a,b in zip(base.a_targets,filtered.a_targets,strict=True):
                r=by_id[a.variant_id]
                assert r['planning_scene_id']==r['generation_scene_id']==sid
                assert a.candidate_id==r['candidate_id'] and a.variant_id==b.variant_id and torch.equal(a.pose_good_centered,b.pose_good_centered)
                assert a.variant_id in original[a.candidate_id]['variants']
                assert r['validation_status']==r['ik']==r['collision']==r['full_path']=='pass'
                assert a.variant_id not in labels
                labels.add(a.variant_id)
                result=r['physical_grasp_success']
                assert b.weight==(0. if result is False else a.weight)
                observation=r.get('physical_observation') or {}
                if isinstance(observation,str): observation=dict(source="text",reason=observation)
                if result is not None:assert r['executed']
                g=read_pose(r['pose_base_asset'])
                initial=read_pose(original[a.candidate_id]['pose_base_asset'])
                t,d=error_norms(initial,g)
                mm,deg=1000*t,np.degrees(d)
                correction=bool(mm>.5 or deg>.5)
                if correction:
                    old,new=next(pairs)
                    assert torch.equal(old.pose_good_centered,a.pose_good_centered) and torch.equal(new.pose_good_centered,b.pose_good_centered)
                    assert new.weight==b.weight and old.weight==a.weight and np.isclose(new.trans_mm,mm) and np.isclose(new.rot_deg,deg)
                gap=table_clearance(g,vertices,plane,0.)
                swept=table_clearance(g,vertices,plane,offset)
                rows.append(dict(scene=sid,capture=p.parts[-5],object=m['object_id'],candidate=a.candidate_id,variant=a.variant_id,
                    method=a.method,executed=r['executed'],physical={True:'success',False:'failed',None:'unknown'}[result],
                    software=r['software_grasp_success'],reason=observation.get('reason'),source=observation.get('source'),
                    close_contact=(r.get('close_observed') or {}).get('contact_confirmed'),contact_check=r['contact_geometry'],
                    correction=correction,translation_mm=round(mm,4),rotation_deg=round(deg,4),large=mm>60 or deg>35,
                    endpoint_gap_mm=round(gap*1000,4),margin_mm=1000*margin,endpoint_below=gap+1e-7<margin,
                    straight_below=swept+1e-7<margin,weight_a1=a.weight,weight_p1=b.weight))
            assert next(pairs,None) is None
    report('captures.csv',manifest)
    report('labels.csv',rows)
    report('failed.csv',[r for r in rows if r['physical']=='failed'])
    report('corrections.csv',[r for r in rows if r['correction']])
    print('source scenes',len(sources),'assigned',len(manifest),'unique object hashes',len(seen),'bytes differ',Counter(m['split']for m in manifest if m['byte_delta']))
    print('failures',Counter(r['reason'] for r in rows if r['physical']=='failed'))
    for key,group in [('all',rows),('correction',[r for r in rows if r['correction']]),('large correction',[r for r in rows if r['large']]),('endpoint below',[r for r in rows if r['endpoint_below']]),('straight below',[r for r in rows if r['straight_below']]),('manual',[r for r in rows if r['method'].startswith('manual')])]:
        print(key,len(group),Counter(r['physical']for r in group),'active',sum(r['weight_p1']>0 for r in group))
    print('active scenes',len({r['scene'] for r in rows if r['weight_p1']}),'active objects',len({r['object'] for r in rows if r['weight_p1']}))
    print('manual overrides of software failure',sum(r['physical']=='success' and r['software'] is False for r in rows))
    print('distinct sources',len({r['candidate'] for r in rows}))
    print('A/B counts',len(rows),sum(r['correction'] for r in rows))
if __name__=='__main__':run()
