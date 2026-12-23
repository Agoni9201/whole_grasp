"""Frozen release E0. Run only with the CUDA interpreter."""
import hashlib
import os
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GENX = ROOT.parent/'whole_grasp_latest/third_party/GraspGenX'
CHECKPOINTS = ROOT.parent/'whole-grasp/third_party/GraspGenX/ext/graspgenx_checkpoints'
WEIGHTS = {
    'gen/epoch_736.pth':'8b55f31cdb8340a573b4df27b027c15cff326bd6debcb389bf631d2aaab7ac44',
    'dis/epoch_1056.pth':'cbf3f3bdb2e4c03fca8486ed24de0e6a8a859e6bd22bce2f1434a610335abd3e',
}

def run(folder):
    os.environ['GRASPGENX_CHECKPOINT_DIR'] = str(CHECKPOINTS)
    os.environ['GRASPGENX_GRIPPER_CFG_DIR'] = str(GENX/'ext/gripper_descriptions')
    sys.path.insert(0,str(GENX))
    import torch
    from graspgenx.models.grasp_gen import GraspGen
    from graspgenx.utils.checkpoint_io import load_model_cfg
    from graspgenx.x_grippers import resolve_gripper_info

    release = CHECKPOINTS/'release'
    for name,digest in WEIGHTS.items():
        with (release/name).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                raise ValueError(f'Unexpected E0 weights: {name}')
    hand = resolve_gripper_info('revo2_right',str(ROOT/'assets'))
    sweep = np.r_[hand.sweep_volume,hand.sweep_volume_mid].astype(np.float32)
    cfg = load_model_cfg(str(release/'gen'),str(release/'dis'),gen_pth='epoch_736.pth',dis_pth='epoch_1056.pth')
    model = GraspGen.from_config(cfg.diffusion,cfg.discriminator)
    model.load_state_dict(cfg.eval.gen_checkpoint,cfg.eval.dis_checkpoint)
    model.requires_grad_(False).eval().cuda()
    if model.grasp_generator.gripper_backbone!='sweep_volume_v2':
        raise ValueError('Expected the released sweep volume encoder')
    with np.load(folder/'input.npz') as req:
        model.grasp_generator.num_grasps_per_object = int(req['count'])
        torch.manual_seed(int(req['seed']))
        with torch.no_grad():
            result,_,_ = model.infer(dict(points=torch.from_numpy(req['points'][None]).cuda(),
                sweep_volume_open_and_mid=torch.from_numpy(sweep[None]).cuda()))
    np.savez(folder/'result.npz',poses=result['grasps_pred'][0].cpu().numpy(),
             scores=result['grasp_confidence'][0,:,0].cpu().numpy())

if __name__=='__main__':
    run(Path(sys.argv[1]))
