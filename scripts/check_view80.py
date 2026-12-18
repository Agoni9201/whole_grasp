"""Offline preflight. Synthetic clouds only. No cameras, controllers, or VLM."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from genx_adapter.experiment import PROFILES, VIEW80_SHA, A0_SHA


NERO = Path('third_party/GraspGenX/assets/x_grippers/nero_2f_100')
MESHES = {
    'coll_mesh.obj': ('b3625dc781edba754c39f54e6d620c6e90cfc78d902280f618ac1335e03a9c53', 1992502),
    'meshes/gripper_base.stl': ('041b1c8ffa29bff9a5e9350ec9d3e1a0129a5abcba1f347b29b5ad7367ba5f5a', 1837884),
    'meshes/gripper_flange.stl': ('186697a73e7cafd9fd41d96f1eea9b34b444c058b9561fb2e3ea439c835ae2e8', 665184),
    'meshes/gripper_link1.stl': ('475a7d8db056524d7659fadf5a2c307d62791047b6214d733dfc7846ed1c613d', 104384),
    'meshes/gripper_link2.stl': ('3f88d534a85e28a33ef7d2061adacbd1d25214aa9325f9e464aad0f9e4b74606', 104384),
    'vis_mesh.obj': ('b3625dc781edba754c39f54e6d620c6e90cfc78d902280f618ac1335e03a9c53', 1992502),
}


def verify_meshes(source=None):
    """Restore only exact pointers for the six existing Nero meshes, if explicitly requested."""
    for name, (sha, size) in MESHES.items():
        path = ROOT / NERO / name
        raw = path.read_bytes()
        if len(raw) == size and hashlib.sha256(raw).hexdigest() == sha:
            continue
        pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{sha}\nsize {size}\n"
        if raw != pointer.encode() or path.is_symlink():
            raise ValueError(f"Unexpected Nero mesh, refusing to overwrite: {path}")
        if source is None:
            raise ValueError(f"Unresolved Git LFS pointer: {path}. Use git lfs pull or --restore-nero-from.")
        mesh = source / NERO / name
        blob = mesh.read_bytes()
        if len(blob) != size or hashlib.sha256(blob).hexdigest() != sha:
            raise ValueError(f"Incorrect Nero source mesh: {mesh}")
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(blob)
        Path(tmp.name).replace(path)
        print("Restored", name)


def verify_assets():
    from genx_adapter.replay_model import load_view80
    from real_nero_grasp.probabilistic_nbv import load_candidate_pool
    pool = load_candidate_pool(ROOT / 'config/probabilistic_nbv.yaml', for_selection=True)
    if len(pool.candidates) != 85:
        raise ValueError("Expected 85 observation poses")
    print('NBV selection pool:', len(pool.candidates))
    bundle = ROOT / 'genx_adapter'
    manifest = json.loads((bundle / 'MODEL_MANIFEST.json').read_text())
    for key, digest in [('view80', VIEW80_SHA), ('stage1_1207_reg', A0_SHA)]:
        spec = manifest['checkpoints'][key]
        path = bundle / spec['file']
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec['sha256'] or spec['sha256'] != digest:
            raise ValueError(f'Unexpected Adapter file {path}')
    net, meta = load_view80(bundle / manifest['checkpoints']['view80']['file'])
    print('View80 loaded on CPU:', sum(p.numel() for p in net.parameters()), 'parameters')
    root = ROOT / 'third_party/GraspGenX'
    identity = meta['genx']
    files = {root / name: h for name, h in identity['source_sha256'].items()}
    files.update({root / 'assets/x_grippers/nero_2f_100' / k: h for k,h in identity['asset_sha256'].items()})
    for name, folder in [('generator','gen'),('discriminator','dis')]:
        release = root / 'ext/graspgenx_checkpoints/release' / folder
        files[release / 'config.yaml'] = identity['config_sha256'][folder]
        files[release / identity['checkpoint_names'][name]] = identity['checkpoint_sha256'][name]
    errors = []
    for path, expected in files.items():
        if not path.is_file():
            errors.append(f'Missing {path}')
            continue
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(2**20), b''):
                digest.update(block)
        if digest.hexdigest() != expected:
            errors.append(f'Incorrect SHA-256 or unresolved Git LFS pointer: {path}')
    if errors:
        raise SystemExit('\n'.join(errors))
    print('GraspGenX, Nero asset, configs and release hashes verified', flush=True)


def smoke(worker, name):
    from unittest.mock import patch
    from real_nero_grasp.cli import parse_args
    from real_nero_grasp.probabilistic_nbv import export_four_state_sdf
    from real_nero_grasp.probabilistic_nbv.voxel_map import VoxelMap
    from real_nero_grasp.graspgenx_integration import generate_graspgenx_candidates
    flags = ['offline', '--phase', 'grasp', '--config', str(ROOT/'config/pipeline_orbbec.yaml'),
             '--calib-json', 'unused.json', '--grasp-generator','graspgenx',
             '--genx-adapter-model',name,'--graspgenx-python',str(worker),
             '--graspgenx-num-grasps','32','--graspgenx-topk-per-pass','32']
    with patch.object(sys, 'argv', flags):
        args = parse_args()
    T = np.diag([1.,-1.,-1.,1.])
    T[:3,3] = [-.4, .1, .6]
    rng = np.random.default_rng(42)
    points = rng.uniform([-.04,-.025,.53],[.04,.025,.58],(1500,3))
    env = rng.uniform([-.6,-.1,0.],[-.2,.3,.002],(2500,3))
    q = np.deg2rad([0.,5.,0.,74.,0.,0.,70.])
    voxel_map = VoxelMap(np.array([-.4,.1,0.]), np.array(args.table_plane))
    field = export_four_state_sdf(voxel_map, points @ T[:3,:3].T + T[:3,3])
    with TemporaryDirectory() as folder:
        try:
            data = generate_graspgenx_candidates(
                SimpleNamespace(points=points), T, args, folder, proposal_only=True, four_state_sdf=field,
                adapter_context=lambda: (dict(status='available', value_rad=q.tolist()),env))
        except Exception:
            log = Path(folder) / 'graspgenx/worker.log'
            if log.exists():
                print(log.read_text(errors='replace')[-2400:], file=sys.stderr)
            raise
        info = data['adapter']
        if info["obstacle_sdf_source"] != "nbv_four_state_voxel_map":
            raise RuntimeError("Missing four-state map")
        rows = data['training_raw_candidates']
        if len(rows) != 64 or not np.isfinite([row['pose_camera'] for row in rows]).all():
            raise ValueError('Expected two complete finite passes')
        np.testing.assert_array_equal(info['q_generation_start_rad'],q)
        from real_nero_grasp.probabilistic_nbv.genx_potential import GenXPotentialAdapter
        snapshot = GenXPotentialAdapter(lambda version: data, args=args, min_normalized_score=0.
                                        ).get_or_compute(voxel_map, T, scene_key='synthetic')
        if not snapshot.ready or snapshot.raw_count != 64:
            raise RuntimeError(f"NBV candidate mapping failed: {snapshot.reason}")
        print(name, 'NBV candidates:', snapshot.filtered_count, flush=True)
        print(name, len(rows), 'poses, residual/J15/plane steps:', info['residual_steps'],
              info['guided_steps'], sum(len(p['table_projection']) for p in info['passes']), flush=True)

        args.graspgenx_table_first = True
        _, retained = generate_graspgenx_candidates(
            SimpleNamespace(points=points), T, args, Path(folder)/"final", four_state_sdf=field,
            adapter_context=lambda: (dict(status='available', value_rad=q.tolist()),env))
        priorities = [row["experiment_priority"] for row in retained]
        if not priorities or priorities != sorted(priorities, reverse=True):
            raise RuntimeError("Final experiment ranking failed")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker-python', type=Path, help='Also run synthetic GPU inference for all three arms')
    parser.add_argument('--restore-nero-from', type=Path, help='Existing checkout with verified Nero meshes')
    opts = parser.parse_args()
    verify_meshes(opts.restore_nero_from)
    verify_assets()
    if opts.worker_python:
        for name in PROFILES:
            smoke(opts.worker_python.absolute(), name)
