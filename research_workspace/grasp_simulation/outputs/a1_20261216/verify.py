"""Prove the data delta and score both frozen adapters with identical recorded-plane conditions."""
from pathlib import Path
from types import SimpleNamespace
import sys,json,torch
here=Path(__file__).resolve().parent
root=here.parents[2]
sys.path.insert(0,str(root))
from genx_adapter.dataset_1201 import load_1201_splits
from genx_adapter.train_stage1 import cache_split,noise_batch,joint_loss,minimum_correction_step
from genx_adapter.frozen_genx import FrozenGenX,file_sha256
from genx_adapter.model import load_adapter,ConditionalResMLP
from genx_adapter.data import scene_geometry

def identical(a,b):
    if isinstance(a,torch.Tensor):
        return torch.equal(a,b)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(identical(x,y) for x,y in zip(a,b))
    return a==b

@torch.no_grad()
def verify():
    dirs=[root/'genx_adapter/outputs'/x for x in ('stage1_1207_reg','stage1_1207_reg_a1_20261216')]
    (a0,m0),(a1,m1)=[load_adapter(d/'best.pt') for d in dirs]
    assert m0['genx']==m1['genx'] and a0.config==a1.config
    assert m1['training']==dict(m0['training'],use_recorded_table_plane=True)
    assert m1['features']==dict(m0['features'],use_recorded_table_plane=True)
    assert (dirs[0]/'split_manifest.json').read_bytes()==(dirs[1]/'split_manifest.json').read_bytes()
    for d,meta in zip(dirs,(m0,m1)):
        metrics=list(map(json.loads,(d/'metrics.jsonl').read_text().splitlines()))
        best=min(metrics,key=lambda r:r['val_ema_loss'])
        assert len(metrics)==500 and best['epoch']==meta['epoch'] and best['val_ema_loss']==meta['val_ema_loss']
        print(d.name,meta['epoch'],meta['val_ema_loss'],file_sha256(d/'best.pt'))
    cfg=SimpleNamespace(**m1['training'])
    batches=[]
    for registered,meta in [(False,m0),(True,m1)]:
        data=load_1201_splits(cfg.train_root,cfg.test_root,cfg.whole_grasp,
                            expected_splits=meta['splits'],use_recorded_table_plane=registered)
        assert data[3]==meta['features']
        batches.append(data)
    for split,old,new in zip(('train','val','test'),batches[0][:3],batches[1][:3],strict=True):
        changed=0
        for s,t in zip(old,new,strict=True):
            assert s.scene_id==t.scene_id and identical(s.a_targets,t.a_targets) and identical(s.b_pairs,t.b_pairs)
            assert torch.equal(s.points,t.points) and torch.equal(s.geometry[22:39],t.geometry[22:39])
            assert torch.equal(s.geometry[66:],t.geometry[66:])
            assert torch.isfinite(t.geometry).all()
            tilted=t.meta['configuration'].get('table_plane') is not None
            assert (not torch.equal(s.geometry,t.geometry))==tilted
            changed+=int(tilted)
        print(split,len(old),'changed',changed,'targets, pairs, weights, object points, joints and frames unchanged')
    train,val=batches[1][:2]
    torch.manual_seed(cfg.seed)
    dev=torch.device('cpu')
    genx=FrozenGenX(Path(cfg.whole_grasp)/'third_party/GraspGenX',[s.meta for s in train+val],dev)
    assert genx.identity==m1['genx']
    first,_=genx.prepare_scene(train[0],ConditionalResMLP(a1.config),cfg.seed)
    clean,corr=cache_split(genx,val,first,train[0].scene_id)
    opts=dict(correction_min=minimum_correction_step(genx,cfg.corr_min_sigma),c_max=cfg.corr_clip_norm)
    rows=[]
    for seed in range(43,48):
        rng=torch.Generator(device=dev).manual_seed(seed)
        fixed=[noise_batch(genx,group,torch.arange(len(group.weight)).repeat_interleave(cfg.val_repeats),rng,**kw)
               for group,kw in ((clean,{}),(corr,opts))]
        for tag,adapter in [('A0',a0),('A1',a1)]:
            x,y,z=joint_loss(adapter,fixed,cfg)
            rows.append(dict(seed=seed,arm=tag,clean=x.item(),corr=y.item(),total=z.item()))
    for tag in ('A0','A1'):
        print(tag,'same-bank validation', {k:sum(r[k] for r in rows if r['arm']==tag)/5 for k in ('clean','corr','total')})
    (here/'validation.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    verify()
