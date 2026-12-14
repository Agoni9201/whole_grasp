"""Offline RGB-D replay; center mask is reconstructed, not an archived original."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import mock
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from real_nero_grasp import perception
from real_nero_grasp.cli import parse_args
from real_nero_grasp.depth_processing import depth_to_xyz_image
from real_nero_grasp.target_appearance import remember_target

DEST = Path(__file__).resolve().parent
RUN = ROOT / 'logs/genx_collect_v2/train/box_20261206_125538/workflow/2026-12-06_12-55-39_021023_p150146'
def load(stamp):
    folder = RUN / 'pointcloud_diagnostics/views' / stamp
    metadata = json.loads((folder / 'view.json').read_text())
    depth = np.load(folder / 'depth_m.npy')
    with np.load(folder / 'after_gripper.npz') as z:
        valid = np.unpackbits(z['valid'], count=depth.size).astype(bool).reshape(depth.shape)
        filtered = np.full(depth.shape, np.nan, np.float32)
        filtered[valid] = z['depth_m']
    intr = SimpleNamespace(**metadata['intrinsics'])
    return cv2.imread(str(folder / 'color.png')), depth_to_xyz_image(filtered, intr), intr, np.array(metadata['T_base_camera'])

sys.argv = ['offline', '--config', str(ROOT / 'config/pipeline_orbbec.yaml'), '--calib-json', '/tmp/unused.json', '--target-class', 'box']
args = parse_args()
args.yolo_conf = .05
args.target_class = None
center, xyz, intr, T = load('2026-12-06_12-56-27_510623')
mask_file = DEST / 'center_mask.npy'
if not mask_file.exists():
    from ultralytics import YOLO
    model = YOLO(str(ROOT / 'models/food18_visible_dual_v2_nov25_best.pt'))
    class CPUModel:
        def predict(self, *a, **kw):
            return model.predict(*a, device='cpu', **kw)
    with mock.patch('ultralytics.YOLO', lambda *_: CPUModel()):
        instances, _ = perception.infer_yolo_instances(center, args, output_vis_path=str(DEST / 'center_yolo.png'))
    scored = []
    for inst in instances:
        if not perception._class_matches(inst['label'], 'box'):
            continue
        mask = perception.mask_for_instance(inst, xyz, args)
        points = xyz[mask > 0]
        points = points[np.isfinite(points).all(axis=1)]
        location = np.median(points, axis=0) @ T[:3, :3].T + T[:3, 3]
        scored.append((np.linalg.norm(location - [-.4084, .2833, .0443]), mask))
    np.save(mask_file, min(scored, key=lambda pair: pair[0])[1] > 0)
mask = np.load(mask_file)
memory = remember_target(center, xyz, mask, {'label': 'box'}, args, T_base_camera=T)
bgr, side_xyz, side_intr, side_T = load('2026-12-06_12-57-31_498570')
from real_nero_grasp.target_memory_segmentation import segment_target_from_memory
recovered, report = segment_target_from_memory([memory], bgr, side_xyz, side_T, side_intr, args)
(DEST / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2), flush=True)
if recovered is not None:
    np.save(DEST / 'recovered_mask.npy', recovered)
    inst = {'label': 'box', 'score': 0., 'mask': recovered.astype(np.uint8)}
    perception.save_selected_target_visuals(bgr, recovered, inst, str(DEST))
    np.savez_compressed(DEST / 'recovered_cloud.npz', points_camera=side_xyz[recovered], T_base_camera=side_T)
    result = perception.capture_active_projected_target_cloud(
        args, {'label': 'box'}, side_T, memory.center_xyz, 'active_side1',
        memory_references=(memory,),
        capture_rgbd_xyz_frame_hook=lambda _: (bgr, side_xyz, side_intr, str(DEST)),
        infer_yolo_instances_hook=lambda *_a, **_kw: ([], None),
        apply_near_field_filter_hook=lambda value, *_a, **_kw: value,
        refine_xyz_inside_visible_mask_hook=lambda value, *_a, **_kw: value,
    )
    assert result[5]['active_memory_segmentation']
    (DEST / 'capture_replay.json').write_text(json.dumps({
        'source_run': RUN.name, 'reference': 'CPU-reconstructed center YOLO mask; original mask unavailable',
        'current_detector_candidates': 0, 'selection': result[5]['selection'],
        'target_points': len(result[1].points), 'scene_points': len(result[2].points),
        'note': 'Offline perception replay only; does not bypass later workspace/fusion/path checks',
    }, indent=2) + '\n')
