"""Read-only zero-Adapter startup checks on train/validation scenes, with no optimizer."""
import argparse
import json
from pathlib import Path

import torch

from .data import load_scenes
from .frozen_genx import FrozenGenX
from .model import ConditionalResMLP
from .round2 import DEFAULT_MANIFEST, inspect_dataset, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--whole-grasp', type=Path, default=Path('whole-grasp'))
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists; select a new report path')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable in this process; no checks or training started')
    torch.set_num_threads(2)
    torch.manual_seed(42)
    inspect_dataset(args.manifest)
    manifest = json.loads(args.manifest.read_text())
    audit = args.manifest.parent / manifest['audit']
    scenes = [s for split in ('train', 'validation')
              for s in load_scenes(args.manifest, audit, args.whole_grasp, split=split)[0]]
    device = torch.device('cuda:0' if args.device == 'cuda' else 'cpu')
    genx = FrozenGenX(args.whole_grasp / 'third_party/GraspGenX', [s.meta for s in scenes], device)
    before = genx.frozen_state()
    adapter = ConditionalResMLP().to(device)
    records = []
    for scene in scenes:
        _, parity = genx.prepare_scene(scene, adapter, 42)
        records.append(parity)
        print(json.dumps(parity, ensure_ascii=False), flush=True)
    after = genx.frozen_state()
    if before != after:
        raise RuntimeError('frozen GenX state changed during startup checks')
    if any(p.grad is not None for p in adapter.parameters()):
        raise RuntimeError('unexpected Adapter gradients in read-only checks')
    write_json(args.output, {'device': args.device, 'optimizer_steps': 0, 'test_scenes_excluded': True,
                            'genx_state_before': before, 'genx_state_after': after, 'scenes': records})


if __name__ == '__main__':
    main()
