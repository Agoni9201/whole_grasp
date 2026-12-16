"""Common held-out denoising probes. Never use the diagnostic to select epochs."""
from pathlib import Path
from types import SimpleNamespace
import sys,json,torch,csv
here=Path(__file__).resolve().parent
root=here.parents[2]
sys.path.insert(0,str(root))
from genx_adapter.dataset_1201 import load_1201_splits,training_views
from genx_adapter.train_stage1 import cache_split,noise_batch,joint_loss,minimum_correction_step
from genx_adapter.frozen_genx import FrozenGenX,file_sha256
from genx_adapter.model import load_adapter,ConditionalResMLP

def read(p):
    return json.loads(p.read_text())

@torch.no_grad()
def main():
    names={'A1':'reg_a1','P1':'p1','D10':'p1_drop10'}
    models={}
    with (here/'failed.csv').open() as f:
        failed={r['variant'] for r in csv.DictReader(f)}
    for tag,name in names.items():
        folder=here.parent/f'stage1_1207_{name}_20261216'
        model,m=load_adapter(folder/'best.pt')
        models[tag]=model.eval()
        manifest=read(folder/'split_manifest.json')
        info=read(folder/'summary.json')
        assert info['frozen_unchanged'] and info['zero_init_parity']['per_step_noise_prediction_exact']
        metrics=list(map(json.loads,(folder/'metrics.jsonl').read_text().splitlines()))
        best=min(metrics,key=lambda r:r['val_ema_loss'])
        assert len(metrics)==500 and best['epoch']==m['epoch'] and best['val_ema_loss']==m['val_ema_loss']
        assert load_adapter(folder/'last.pt')[1]['epoch']==500
        if tag=='A1':
            base=m
            reference=manifest
        else:
            assert all(m[k]==base[k] for k in ['genx','features','splits']) and model.config==models['A1'].config
            assert m['training']==dict(base['training'],mask_failed_training=True,**({'train_object_drop':.1} if tag=='D10' else {}))
            assert manifest['splits']==reference['splits']
            assert all(manifest['audit'][k]==v for k,v in reference['audit'].items())
            assert set(manifest['audit']['active_train']['masked_variants'])==failed
            if tag=='P1': first_epoch=metrics[0]
            else:
                diff=max(abs(first_epoch[k]-metrics[0][k]) for k in first_epoch)
                print("epoch 1 max delta",diff)
                assert diff < 1e-6
        print(tag,best['epoch'],best['val_ema_loss'],file_sha256(folder/'best.pt'),flush=True)
    cfg=SimpleNamespace(**base['training'])
    train,val,_,features,_=load_1201_splits(cfg.train_root,None,cfg.whole_grasp,
        expected_splits={k:v for k,v in base['splits'].items() if k!='test'},use_recorded_table_plane=True)
    assert features==base['features']
    masked=training_views(val,SimpleNamespace(**base['training'],mask_failed_training=True))
    torch.manual_seed(cfg.seed)
    dev=torch.device('cpu')
    genx=FrozenGenX(Path(cfg.whole_grasp)/'third_party/GraspGenX',[s.meta for s in train+val],dev)
    assert genx.identity==base['genx']
    first,_=genx.prepare_scene(train[0],ConditionalResMLP(models['A1'].config),cfg.seed)
    clean,corr=cache_split(genx,val,first,train[0].scene_id)
    opts=dict(correction_min=minimum_correction_step(genx,cfg.corr_min_sigma),c_max=cfg.corr_clip_norm)
    masks=[torch.tensor([t.weight for s in masked for t in getattr(s,k)]) for k in ('a_targets','b_pairs')]
    print('val',[(len(w),int((w==0).sum())) for w in masks])
    rows=[]
    for seed in range(43,48):
        rng=torch.Generator(device=dev).manual_seed(seed)
        fixed=[noise_batch(genx,group,torch.arange(len(group.weight)).repeat_interleave(cfg.val_repeats),rng,**kw)
               for group,kw in ((clean,{}),(corr,opts))]
        for mode in ('full','masked'):
            groups=fixed if mode=='full' else [(b,w.repeat_interleave(cfg.val_repeats)) for (b,_),w in zip(fixed,masks)]
            for tag,adapter in models.items():
                x,y,z=joint_loss(adapter,groups,cfg)
                rows.append(dict(seed=seed,arm=tag,mode=mode,clean=x.item(),corr=y.item(),total=z.item()))
    for mode in ('full','masked'):
        for tag in names:
            print(mode,tag,{k:sum(r[k] for r in rows if r['arm']==tag and r['mode']==mode)/5 for k in ('clean','corr','total')})
    (here/'validation.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
