"""Second-round preflight, paired native sampling and offline evaluation. Never starts training."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
import torch

from .data import load_scenes
from .evaluate_m2 import angles, audit_candidate, geometry_context
from .frozen_genx import FrozenGenX, file_sha256
from .infer import sample
from .model import ConditionalResMLP, load_adapter


DEFAULT_MANIFEST = Path('genx_adapter/outputs/clean_20261124/manifest.json')
DEFAULT_E1 = Path('genx_adapter/outputs/m1/adapter.pt')
STRENGTHS = [0.1, 0.25, 0.5, 0.75, 1.0]
SEEDS = [42, 43, 44]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def inspect_dataset(path):
    manifest = json.loads(path.read_text())
    if manifest.get('format') != 'genx_adapter_clean_v1':
        raise ValueError('not an audited clean manifest')
    audit = path.parent / manifest['audit']
    if file_sha256(audit) != manifest['audit_sha256']:
        raise ValueError('audit hash differs from manifest')
    rows = [json.loads(line) for line in audit.read_text().splitlines() if line.strip()]
    counts = Counter(r['split'] for r in rows)
    if counts != {'train': 63, 'validation': 5, 'test': 1}:
        raise ValueError(f'round 2 expects 63/5/1 targets, got {dict(counts)}')
    if len({r['variant_id'] for r in rows}) != len(rows):
        raise ValueError('duplicate variant IDs')
    scenes = {s['scene_id']: s for s in manifest['scenes']}
    if len(scenes) != len(manifest['scenes']):
        raise ValueError('duplicate scene IDs')
    families, seen_scenes = defaultdict(set), defaultdict(set)
    for row in rows:
        if (row['split'] != scenes[row['scene_id']]['split'] or row['category'] != 'A'
                or row['manual_refined'] is not True or row['ik_feasible'] is not True
                or row['ik_recheck']['status'] != 'pass'):
            raise ValueError('target admission or scene split is inconsistent')
        families[(row['scene_id'], row['candidate_id'])].add(row['split'])
        seen_scenes[row['scene_id']].add(row['split'])
    if any(len(v) != 1 for v in [*families.values(), *seen_scenes.values()]):
        raise ValueError('scene or candidate-family leakage')
    # Check all retained evidence, including failures and unknown variants, as well as A.
    for name in ('all_variants.jsonl', 'all_original_candidates.jsonl', 'B_failure_correction_pairs.jsonl',
                 'C_failed_candidates.jsonl', 'D_quarantine.jsonl'):
        for line in (path.parent / name).read_text().splitlines():
            row = json.loads(line)
            if 'scene_id' in row and row['split'] != scenes[row['scene_id']]['split']:
                raise ValueError(f'{name}: a record crosses its scene split')
    return {'manifest': str(path.resolve()), 'manifest_sha256': file_sha256(path),
            'audit_sha256': manifest['audit_sha256'], 'scene_and_candidate_groups_disjoint': True,
            'splits': {split: {'targets': counts[split],
                               'scene_ids': sorted(sid for sid, v in seen_scenes.items() if split in v),
                               'candidate_groups': sum(split in v for v in families.values())}
                       for split in ('train', 'validation', 'test')},
            'by_object': {obj: dict(Counter(r['split'] for r in rows if r['object_class'] == obj))
                          for obj in sorted({r['object_class'] for r in rows})}}


def check(args):
    result = inspect_dataset(args.manifest)
    adapter, meta = load_adapter(args.e1)
    if sum(p.numel() for p in adapter.parameters()) != 694662:
        raise ValueError('M1 architecture is not the expected Adapter')
    index = json.loads(args.manifest.read_text())
    rows = [json.loads(line) for line in (args.manifest.parent / index['audit']).read_text().splitlines()]
    legacy_ids = {r['variant_id'] for r in rows if r['legacy_M1_record']}
    if set(meta['training_targets']) != legacy_ids or meta['features'] != index['features']:
        raise ValueError('E1 must be the historical full-48 M1 checkpoint')
    result.update(E1=str(args.e1.resolve()), E1_sha256=file_sha256(args.e1),
                  adapter_parameters=694662, training_started=False)
    write_json(args.output / 'preflight.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def initial_digest(initial):
    return sha256(initial.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def experiment_grid(split, selection=None):
    if split == 'selection':
        return [('GenX', 0.0), *[(method, strength) for method in ('E1', 'E2', 'E3') for strength in STRENGTHS]]
    if selection is None:
        raise ValueError('test evaluation requires a locked selection file')
    # Each method's lambda is frozen on validation before opening test results.
    return [(method, selection['per_method'][method]['strength']) for method in ('GenX', 'E1', 'E2', 'E3')]


def validate_test_selection(locked, digests, manifest_sha256):
    """Keep exact identity checks, but identify incomplete manual selection files."""
    if not isinstance(locked, dict):
        raise ValueError('test requires a locked selection JSON object')
    problems = []
    recorded = locked.get('weights_sha256')
    if not isinstance(recorded, dict):
        problems.append('weights_sha256 must contain E1/E2/E3 checkpoint hashes')
    else:
        missing = sorted(set(digests) - set(recorded))
        extra = sorted(set(recorded) - set(digests))
        changed = sorted(k for k in set(recorded) & set(digests) if recorded[k] != digests[k])
        if missing:
            problems.append(f'missing checkpoint hashes: {missing}')
        if extra:
            problems.append(f'unexpected checkpoint hashes: {extra}')
        if changed:
            problems.append(f'checkpoint hash mismatch: {changed}')
    if locked.get('manifest_sha256') != manifest_sha256:
        problems.append('manifest_sha256 does not match the current dataset manifest')
    methods = locked.get('per_method')
    if not isinstance(methods, dict):
        problems.append('per_method must contain GenX/E1/E2/E3 strengths')
    else:
        for method in ('GenX', 'E1', 'E2', 'E3'):
            entry = methods.get(method)
            if not isinstance(entry, dict) or 'strength' not in entry:
                problems.append(f'missing locked lambda: {method}')
                continue
            strength = entry['strength']
            if (isinstance(strength, bool) or not isinstance(strength, (int, float))
                    or not np.isfinite(strength) or not 0 <= strength <= 1):
                problems.append(f'invalid locked lambda: {method}={strength!r}')
            elif method == 'GenX' and strength != 0:
                problems.append('GenX baseline must have lambda=0')
    if problems:
        raise ValueError('invalid locked test selection: ' + '; '.join(problems))


def generate(args):
    inspected = inspect_dataset(args.manifest)
    if args.device == 'cpu':
        torch.set_num_threads(2)
    elif not torch.cuda.is_available():
        raise ValueError('CUDA unavailable')
    device = torch.device('cuda:0' if args.device == 'cuda' else 'cpu')
    manifest = json.loads(args.manifest.read_text())
    audit = args.manifest.parent / manifest['audit']
    splits = ('train', 'validation') if args.split == 'selection' else ('test',)
    loaded = [(*load_scenes(args.manifest, audit, args.whole_grasp, split=split), split) for split in splits]
    features = loaded[0][1]
    scenes = [(s, split) for captures, current, split in loaded for s in captures]
    if any(current != features for _, current, _ in loaded):
        raise ValueError('feature metadata differs across splits')
    paths = {'E1': args.e1.resolve(), 'E2': args.e2.resolve(), 'E3': args.e3.resolve()}
    digests = {key: file_sha256(path) for key, path in paths.items()}
    locked = json.loads(args.selection.read_text()) if args.selection else None
    if args.split == 'test':
        validate_test_selection(locked, digests, inspected['manifest_sha256'])
    grid = experiment_grid(args.split, locked)
    config = {'format': 'genx-adapter-round2-generation-v1', 'dataset': inspected,
              'manifest': str(args.manifest.resolve()), 'whole_grasp': str(args.whole_grasp.resolve()),
              'weights': {k: str(v) for k, v in paths.items()}, 'weights_sha256': digests,
              'phase': args.split, 'seeds': SEEDS, 'grid': grid,
              'inference_steps': 20, 'candidates': 128, 'sampler_passes': 2, 'per_pass': 64,
              'top40_policy': 'original two sampler passes, discriminator Top-20 per pass',
              'timing_scope': 'native point encoder, 2x20 denoising steps and original scorer; excludes model load, warmup and offline checks',
              'selection_sha256': file_sha256(args.selection) if args.selection else None,
              'device': args.device}
    index_path = args.output / 'generation_manifest.json'
    previous = json.loads(index_path.read_text()) if index_path.exists() else None
    if previous and previous['configuration'] != json.loads(json.dumps(config)):
        raise ValueError('output contains a different generation experiment; use a new directory')
    genx = FrozenGenX(args.whole_grasp / 'third_party/GraspGenX', [s.meta for s, _ in scenes], device)
    before = genx.frozen_state()
    adapters = {'GenX': ConditionalResMLP().to(device).eval().requires_grad_(False)}
    for method, path in paths.items():
        adapter, meta = load_adapter(path, expected_genx=genx.identity)
        if meta['features'] != features or sum(p.numel() for p in adapter.parameters()) != 694662:
            raise ValueError(f'{method}: incompatible Adapter')
        if method != 'E1':
            targets = {v for captures, _, split in loaded if split == 'train' for s in captures for v in s.variant_ids}
            if not targets:
                train, _ = load_scenes(args.manifest, audit, args.whole_grasp, split='train')
                targets = {v for s in train for v in s.variant_ids}
            if set(meta['training_targets']) != targets or meta.get('manifest_sha256') != inspected['manifest_sha256']:
                raise ValueError(f'{method}: checkpoint was not trained on this exact 63-target split')
            expected_initialization = 'from_scratch' if method == 'E2' else 'M1_finetune'
            if meta.get('initialization') != expected_initialization:
                raise ValueError(f'{method}: checkpoint initialization differs from the experiment')
            if method == 'E3' and meta.get('initialization_sha256') != digests['E1']:
                raise ValueError('E3 was not initialized from the locked E1 checkpoint')
        else:
            records = [json.loads(line) for line in audit.read_text().splitlines()]
            if set(meta['training_targets']) != {r['variant_id'] for r in records if r['legacy_M1_record']}:
                raise ValueError('E1 must remain the historical full-48 M1 checkpoint')
        adapters[method] = adapter.to(device).eval().requires_grad_(False)
    results = []
    previous_runs = {r['key']: r for r in previous['runs']} if previous else {}
    expected_count = len(scenes) * len(SEEDS) * len(grid)
    for scene, split in scenes:
        # Warm-up uses the actual current point cloud and the native encoder, without Adapter correction.
        for method, adapter in adapters.items():
            strength = next(strength for name, strength in grid if name == method)
            sample(genx, scene, adapter, strength, SEEDS[0], 64, 2, require_nonzero=False)
        for seed in SEEDS:
            baseline_noise = None
            for method, strength in grid:
                key = sha256(f'{scene.scene_id}|{seed}|{method}|{strength}'.encode()).hexdigest()[:20]
                relative = f'runs/{key}.json'
                path = args.output / relative
                if key in previous_runs:
                    if file_sha256(path) != previous_runs[key]['sha256']:
                        raise ValueError('saved generation run was modified')
                    run = json.loads(path.read_text())
                else:
                    poses, scores, initial, trace, elapsed, embeddings = sample(
                        genx, scene, adapters[method], strength, seed, 64, 2, require_nonzero=False)
                    noise_hash = initial_digest(initial)
                    if baseline_noise is not None and noise_hash != baseline_noise:
                        raise ValueError('paired initial noise differs between methods/strengths')
                    retained = set()
                    for offset in (0, 64):
                        retained.update(offset + int(i) for i in np.argsort(-scores[offset:offset + 64], kind='stable')[:20])
                    order = np.argsort(-scores, kind='stable')
                    candidates = [{'sample_index': int(i % 64), 'sampler_pass': int(i // 64),
                                   'rank': rank, 'score': float(scores[i]), 'pose_base_asset': poses[i].tolist(),
                                   'retained_by_topk': int(i) in retained} for rank, i in enumerate(order, 1)]
                    run = {'scene_id': scene.scene_id, 'object_class': scene.object_class, 'split': split,
                           'method': method, 'strength': strength, 'seed': seed, 'initial_noise_sha256': noise_hash,
                           'generation_seconds': elapsed, 'trace': trace, 'object_embeddings': embeddings,
                           'candidates': candidates}
                    write_json(path, run)
                if baseline_noise is None:
                    baseline_noise = run['initial_noise_sha256']
                elif baseline_noise != run['initial_noise_sha256']:
                    raise ValueError('saved run has different paired noise')
                results.append({'key': key, 'file': relative, 'sha256': file_sha256(path)})
                write_json(index_path, {'configuration': config, 'runs': results,
                                        'expected_runs': expected_count, 'complete': False})
                print(f'{split} {scene.scene_id} seed={seed} {method} lambda={strength}: saved 128 candidates', flush=True)
    after = genx.frozen_state()
    if before != after:
        raise RuntimeError('GenX parameters or buffers changed during generation')
    write_json(index_path, {'configuration': config, 'runs': results, 'expected_runs': expected_count,
                            'complete': True, 'genx_state_before': before, 'genx_state_after': after})


def pool_metrics(rows):
    n = len(rows)
    if not n:
        raise ValueError('empty candidate pool')
    matrices = np.array([r['pose_base_asset'] for r in rows])
    pair = np.triu_indices(n, 1)
    rot = matrices[:, :3, :3]
    feasible = [r['table_pass'] and r['ik']['status'] == 'pass' for r in rows]
    unknown = [r['table_pass'] and r['ik']['status'] != 'pass' for r in rows]
    return {'n': n, 'table_pass_count': sum(r['table_pass'] for r in rows),
            'table_pass_rate': sum(r['table_pass'] for r in rows) / n,
            'table_contact_count': sum(r['table_contact'] for r in rows),
            'table_rejected_count': sum(not r['table_pass'] for r in rows),
            'endpoint_ik_pass_count': sum(r['ik']['status'] == 'pass' for r in rows),
            'endpoint_ik_pass_rate': sum(r['ik']['status'] == 'pass' for r in rows) / n,
            'endpoint_ik_unknown_count': sum(r['ik']['status'] != 'pass' for r in rows),
            'joint_pass_count': sum(feasible), 'joint_pass_rate': sum(feasible) / n,
            'joint_unknown_count': sum(unknown),
            'joint_known_negative_count': sum(not r['table_pass'] for r in rows),
            'feasible_at_1': bool(feasible[0]), 'feasible_at_5': any(feasible[:5]),
            'best_feasible_rank': next((i for i, v in enumerate(feasible, 1) if v), None),
            'genx_score_mean': float(np.mean([r['score'] for r in rows])),
            'genx_score_top1': rows[0]['score'],
            'translation_diversity_median_mm': float(np.median(pdist(matrices[:, :3, 3])) * 1000) if n > 1 else 0.0,
            'rotation_diversity_median_deg': float(np.median(angles(rot[pair[0]], rot[pair[1]]))) if n > 1 else 0.0,
            'full_environment_collision': 'unknown', 'full_path': 'unknown'}


def evaluate(args):
    generated = json.loads(args.generation.read_text())
    if not generated.get('complete') or len(generated['runs']) != generated['expected_runs']:
        raise ValueError('generation is incomplete')
    config = generated['configuration']
    manifest_path = Path(config['manifest'])
    if file_sha256(manifest_path) != config['dataset']['manifest_sha256']:
        raise ValueError('dataset changed after generation')
    manifest = json.loads(manifest_path.read_text())
    audit = manifest_path.parent / manifest['audit']
    phases = ('train', 'validation') if config['phase'] == 'selection' else ('test',)
    scenes = [s for split in phases for s in load_scenes(
        manifest_path, audit, Path(config['whole_grasp']), split=split)[0]]
    contexts = {s.scene_id: geometry_context(s.meta, Path(config['whole_grasp'])) for s in scenes}
    binding = {'generation_sha256': file_sha256(args.generation), 'workers': args.workers,
               'ik': 'M0.5 bounded SciPy URDF solver, q_generation_start, unsuccessful solve=unknown',
               'table': 'complete open gripper CAD, fixed-orientation straight approach, recorded clearance margin'}
    binding_path = args.output / 'evaluation_config.json'
    if binding_path.exists() and json.loads(binding_path.read_text()) != binding:
        raise ValueError('evaluation directory belongs to a different experiment/worker setting')
    write_json(binding_path, binding)
    summaries = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for entry in generated['runs']:
            path = args.generation.parent / entry['file']
            if file_sha256(path) != entry['sha256']:
                raise ValueError('generation run hash mismatch')
            run = json.loads(path.read_text())
            cache = args.output / 'candidate_checks' / f"{entry['key']}.json"
            if cache.exists():
                saved = json.loads(cache.read_text())
                if saved['generation_run_sha256'] != entry['sha256']:
                    raise ValueError('evaluation cache has a different generation run')
                checked = saved['candidates']
            else:
                checked = list(pool.map(audit_candidate,
                    ((row, *contexts[run['scene_id']]) for row in run['candidates']), chunksize=8))
                for candidate in checked:
                    ik_pass = candidate['ik']['status'] == 'pass'
                    candidate.update(ik_feasible=True if ik_pass else 'unknown',
                                     joint_feasible=(False if not candidate['table_pass'] else True if ik_pass else 'unknown'),
                                     full_environment_collision='unknown', full_path_feasible='unknown')
                write_json(cache, {'generation_run_sha256': entry['sha256'], 'candidates': checked})
            if len(checked) != 128 or sum(r['retained_by_topk'] for r in checked) != 40:
                raise ValueError('candidate or retained budget changed')
            row = {k: run[k] for k in ('scene_id', 'object_class', 'split', 'seed', 'method', 'strength', 'generation_seconds')}
            row.update(all128=pool_metrics(checked), top40=pool_metrics([r for r in checked if r['retained_by_topk']]),
                       global_top40=pool_metrics(checked[:40]),
                       checks_seconds=sum(r['table_seconds'] + r['endpoint_ik_seconds'] for r in checked))
            summaries.append(row)
            write_json(args.output / 'metrics.json', {'configuration': config, 'evaluation': binding,
                                                     'complete': False, 'runs': summaries})
            print(f"{run['method']} {run['scene_id']} seed={run['seed']} lambda={run['strength']}: "
                  f"joint={row['all128']['joint_pass_count']}/128, top40={row['top40']['joint_pass_count']}/40", flush=True)
    write_json(args.output / 'metrics.json', {'configuration': config, 'evaluation': binding,
                                            'complete': True, 'runs': summaries})


def aggregate(runs):
    groups = defaultdict(list)
    for run in runs:
        groups[(run['split'], run['method'], run['strength'])].append(run)
    result = []
    for (split, method, strength), rows in sorted(groups.items()):
        summary = {'split': split, 'method': method, 'strength': strength, 'runs': len(rows),
                   'scenes': len({r['scene_id'] for r in rows}),
                   'generation_seconds': float(np.mean([r['generation_seconds'] for r in rows]))}
        for pool in ('all128', 'top40', 'global_top40'):
            summary[pool] = {key: float(np.mean([r[pool][key] for r in rows])) for key in (
                'table_pass_rate', 'endpoint_ik_pass_rate', 'joint_pass_rate', 'joint_pass_count',
                'joint_unknown_count', 'feasible_at_1', 'feasible_at_5', 'genx_score_mean',
                'translation_diversity_median_mm', 'rotation_diversity_median_deg')}
        result.append(summary)
    return result


def select(args):
    metrics = json.loads(args.metrics.read_text())
    if not metrics.get('complete') or metrics['configuration']['phase'] != 'selection':
        raise ValueError('selection needs completed train/validation results')
    if any(r['split'] == 'test' for r in metrics['runs']):
        raise ValueError('test data must not enter configuration selection')
    grouped = aggregate(metrics['runs'])
    validation = [r for r in grouped if r['split'] == 'validation']
    def objective(row):
        return (row['all128']['joint_pass_rate'], row['top40']['joint_pass_rate'],
                row['top40']['genx_score_mean'], row['all128']['translation_diversity_median_mm'],
                -row['strength'])
    per_method = {method: max((r for r in validation if r['method'] == method), key=objective)
                  for method in ('GenX', 'E1', 'E2', 'E3')}
    selected = max(per_method.values(), key=objective)
    result = {'selection_source': str(args.metrics.resolve()),
                            'selection_metrics_sha256': file_sha256(args.metrics),
                            'manifest_sha256': metrics['configuration']['dataset']['manifest_sha256'],
                            'weights_sha256': metrics['configuration']['weights_sha256'],
                            'rule': 'validation all128 joint rate, then top40 joint rate, quality score, diversity, smaller lambda',
                            'test_used_for_selection': False, 'per_method': per_method, 'selected': selected,
              'all_train_validation_aggregates': grouped}
    if args.output.exists() and json.loads(args.output.read_text()) != result:
        raise ValueError('selection already locked; use a new path for a different experiment')
    write_json(args.output, result)
    print(f"Locked {selected['method']} lambda={selected['strength']} using validation only.")


def report(args):
    selection = json.loads(args.selection.read_text())
    testing = json.loads(args.test_metrics.read_text()) if args.test_metrics else None
    lines = ['# 第二轮去噪残差 Adapter 实验报告', '',
             '数据按完整场景划分为训练63条、验证5条、测试1条。测试场景及候选组不参与训练和参数选择。', '',
             '## 训练与收敛', '',
             '| 实验 | 初始化 | 完成 epoch | 最优 epoch | 初始验证 MSE | 最优验证 MSE | 最后验证 MSE |',
             '|---|---|---:|---:|---:|---:|---:|']
    import csv
    training_notes = []
    training_summaries = {}
    for method, initialization in (('E2', '从零'), ('E3', '原M1')):
        run = args.run_root / method
        metrics = json.loads((run / 'metrics.json').read_text())
        history = list(csv.DictReader((run / 'validation.csv').open()))
        best = metrics['folds'][0]['best_validation']
        training_summaries[method] = best
        lines.append(f"| {method} | {initialization} | {history[-1]['epoch']} | {best['epoch']} | "
                     f"{float(history[0]['val_loss']):.6g} | {best['val_loss']:.6g} | {float(history[-1]['val_loss']):.6g} |")
        training_notes.append(f"{method} 冻结检查 `{metrics['genx_eval_no_grad_no_parameter_change']}`，"
                              f"早停 `{metrics['folds'][0]['early_stopped']}`。曲线见 `{method}/loss_curves.png`、"
                              f"`{method}/training_diagnostics.png`；分场景、候选组和时间步见 `{method}/validation_diagnostics.jsonl`。")
        initial = history[0]
        changes = {key: f'{100 * (best[key] / float(initial[key]) - 1):+.2f}%' if float(initial[key]) else 'n/a'
                   for key in ('val_loss', 'val_position_mse', 'val_rotation_mse')}
        training_notes.append(f"{method} 最优轮相对初始轮的验证误差变化为总计 {changes['val_loss']}、"
                              f"位置 {changes['val_position_mse']}、旋转 {changes['val_rotation_mse']}。"
                              f"完成时实际学习率为 {history[-1]['learning_rate']}。"
                              '早停只表示当前固定噪声验证损失在规定轮数内未刷新，不能单独认定执行任务已收敛。')
        if method == 'E3':
            training_notes.append(f"E3 第0轮在同一固定验证噪声上的 loss={float(initial['val_loss']):.6g}，"
                                  '可作为E1的噪声残差误差基线。')
    for note in training_notes:
        lines += ['', note, '']
    better_noise = min(training_summaries, key=lambda m: training_summaries[m]['val_loss'])
    lines += [f"固定验证噪声误差较低的是 {better_noise}，生成任务中的优劣另由下面的完整去噪对照判断。", '']
    lines += ['## 验证集完整去噪结果', '',
              '每场128条，原20步，64条×2轮，原判别器每轮Top-20组成40条候选池。42/43/44为配对采样种子，不是三个独立场景。', '',
              '| 方法 | λ | 全128桌面通过率 | 全128终点IK复现率 | 全128双通过率 | Top40双通过率 | Top40 Feasible@1 | Top40原分均值 | 平移多样性mm | 旋转多样性° | 生成秒/场 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    rows = [r for r in selection['all_train_validation_aggregates'] if r['split'] == 'validation']
    def append_rows(rows):
        for row in rows:
            a, p = row['all128'], row['top40']
            lines.append(f"| {row['method']} | {row['strength']} | {a['table_pass_rate']:.2%} | "
                         f"{a['endpoint_ik_pass_rate']:.2%} | {a['joint_pass_rate']:.2%} | {p['joint_pass_rate']:.2%} | "
                         f"{p['feasible_at_1']:.2%} | {p['genx_score_mean']:.4f} | "
                         f"{a['translation_diversity_median_mm']:.2f} | {a['rotation_diversity_median_deg']:.2f} | {row['generation_seconds']:.3f} |")
    append_rows(rows)
    chosen = selection['selected']
    lines += ['', f"验证集锁定配置为 `{chosen['method']}`、λ=`{chosen['strength']}`。"
              f"选择依据：{selection['rule']}。抓取质量与多样性的变化仍需和双约束通过率一起审阅。", '']
    if testing:
        if (not testing.get('complete') or testing['configuration']['phase'] != 'test'
                or testing['configuration']['selection_sha256'] != file_sha256(args.selection)):
            raise ValueError('test results do not match the locked configuration')
        lines += ['## 锁定配置后的独立测试', '', '测试仅一个新场景、一条人工合格目标，结果不代表新物体类别泛化。', '',
                  '| 方法 | λ | 全128桌面通过率 | 全128终点IK复现率 | 全128双通过率 | Top40双通过率 | Top40 Feasible@1 | Top40原分均值 | 平移多样性mm | 旋转多样性° | 生成秒/场 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        append_rows(aggregate(testing['runs']))
        final_rows = {r['method']: r for r in aggregate(testing['runs'])}
        lines += ['', '各方法使用验证集已锁定的各自λ，以下差异均为独立测试场景的种子均值。', '']
        for method in ('E2', 'E3'):
            row = final_rows[method]['all128']
            for reference in ('GenX', 'E1'):
                baseline = final_rows[reference]['all128']
                lines.append(f"- {method} 相对 {reference} 的全部128条桌面通过率变化 "
                             f"{100 * (row['table_pass_rate'] - baseline['table_pass_rate']):+.2f} 个百分点，"
                             f"终点IK复现率变化 {100 * (row['endpoint_ik_pass_rate'] - baseline['endpoint_ik_pass_rate']):+.2f} 个百分点，"
                             f"双通过率变化 {100 * (row['joint_pass_rate'] - baseline['joint_pass_rate']):+.2f} 个百分点；"
                             f"原分均值变化 {row['genx_score_mean'] - baseline['genx_score_mean']:+.4f}，"
                             f"平移多样性变化 {row['translation_diversity_median_mm'] - baseline['translation_diversity_median_mm']:+.2f} mm，"
                             f"旋转多样性变化 {row['rotation_diversity_median_deg'] - baseline['rotation_diversity_median_deg']:+.2f}°。")
    else:
        lines += ['独立测试尚未提供，泛化与任务收益结论待测试完成。', '']
    lines += ['', '## 解释边界', '',
              '- 验证最优 checkpoint 表示固定噪声监督误差最低，不能单独证明任务收敛。应联合查看旋转/位置分项、训练/验证间隙和完整去噪指标。',
              '- 终点IK采用M0.5有界SciPy求解器及q_generation_start。未复现保留unknown，率值是已证实通过数量除以候选数，不能把其补集称为不可达率。',
              '- 桌面接触、桌面安全余量拒绝分别记录。完整夹爪CAD的固定朝向接近检查不等于全机械臂环境碰撞或完整路径验证，后二者保持unknown。',
              '- 原GenX分数仅是抓取质量代理，多样性下降和质量评分退化须与双通过率一起报告。没有实抓成功率改善的证据。',
              '- E1来自原48条M1；E2、E3在63条上接受新的优化预算。因此对比同时改变了数据与训练预算，不能把全部收益单独归因于扩充数据。',
              '- GenX、Discriminator、点云/夹爪编码器和网络结构均保持原版本；仅训练694,662个Adapter参数。', '']
    write_path = args.run_root / 'SECOND_ROUND_ADAPTER_REPORT.md'
    write_path.write_text('\n'.join(lines))
    print(write_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    pre = sub.add_parser('check', help='Read-only dataset and E1 checkpoint preflight; no training or generation.')
    pre.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    pre.add_argument('--e1', type=Path, default=DEFAULT_E1)
    pre.add_argument('--output', type=Path, required=True)
    pre.set_defaults(func=check)
    gen = sub.add_parser('generate', help='Native 20-step paired generation, resumable per complete run.')
    gen.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    gen.add_argument('--whole-grasp', type=Path, default=Path('whole-grasp'))
    gen.add_argument('--e1', type=Path, default=DEFAULT_E1)
    gen.add_argument('--e2', type=Path, required=True)
    gen.add_argument('--e3', type=Path, required=True)
    gen.add_argument('--split', choices=('selection', 'test'), required=True)
    gen.add_argument('--selection', type=Path)
    gen.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    gen.add_argument('--output', type=Path, required=True)
    gen.set_defaults(func=generate)
    ev = sub.add_parser('evaluate', help='Resumable offline CAD and endpoint IK checks.')
    ev.add_argument('--generation', type=Path, required=True)
    ev.add_argument('--workers', type=int, default=8)
    ev.add_argument('--output', type=Path, required=True)
    ev.set_defaults(func=evaluate)
    sel = sub.add_parser('select', help='Lock each method\'s lambda using validation only.')
    sel.add_argument('--metrics', type=Path, required=True)
    sel.add_argument('--output', type=Path, required=True)
    sel.set_defaults(func=select)
    rep = sub.add_parser('report', help='Summarize completed runs, without inventing unmeasured results.')
    rep.add_argument('--run-root', type=Path, required=True)
    rep.add_argument('--selection', type=Path, required=True)
    rep.add_argument('--test-metrics', type=Path)
    rep.set_defaults(func=report)
    args = parser.parse_args()
    if getattr(args, 'workers', 1) < 1:
        parser.error('workers must be positive')
    args.func(args)


if __name__ == '__main__':
    main()
