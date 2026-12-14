"""Read-only preflight performed before any SDK arm connection."""
from pathlib import Path
import subprocess

import numpy as np

# 自检
def grasp_preflight(args):
    # The standalone gripper test returns before any capture or planning.
    if getattr(args, 'gripper_test', None) is not None and not getattr(args, 'ik_test_current', False):
        return
    from real_nero_grasp.mgpc_completion import validate_mgpc_configuration
    validate_mgpc_configuration(args)
    from real_nero_grasp.camera_self_mask import validate_self_mask_settings
    validate_self_mask_settings(args)
    if not getattr(args, 'execute', False):
        return
    from tools.real_nero_point_test import handeye_transform
    transform = handeye_transform(args.calib_json, args.handeye_convention)
    if not np.isfinite(transform).all():
        raise ValueError('Non-finite wrist calibration')
    for path in (args.yolo_weights, args.ik_urdf):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    if getattr(args, 'grasp_generator', 'graspnet') == 'graspgenx':
        from real_nero_grasp.graspgenx_integration import graspgenx_worker_launch
        from real_nero_grasp.gripper_geometry import open_finger_cad
        command, env = graspgenx_worker_launch(args, '--check')
        result = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            detail = result.stderr.strip().splitlines()
            raise RuntimeError(f"GraspGenX worker preflight failed: {detail[-1] if detail else result.returncode}")
        print('[preflight][graspgenx] worker CUDA and generator/discriminator checkpoints verified')
        from real_nero_grasp.genx_preload import start_graspgenx_preload
        start_graspgenx_preload(args)
        open_finger_cad(args)
    else:
        root = Path(__file__).resolve().parents[1]
        checkpoint = root / 'logs/log_rs/checkpoint-rs.tar'
        if not checkpoint.is_file() or checkpoint.stat().st_size < 1000:
            raise FileNotFoundError(f'Missing real GraspNet checkpoint: {checkpoint}')
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('GraspNet requires CUDA. Fix PyTorch/driver compatibility before --execute.')
        from real_nero_grasp.visualization import get_graspnet_helpers
        get_graspnet_helpers()
    from real_nero_grasp.ik_solver import _get_ik_solver
    _get_ik_solver(args)
