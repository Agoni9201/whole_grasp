"""Validate compact captures and index reliable targets for the existing Adapter."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .data import scene_inputs
from .evaluate_m2 import geometry_context, table_clearance
from .frozen_genx import file_sha256
from .scripts.audit_compact import error_norms, fk, pose, read_capture, read_pose, replay, xml_pose


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_jsonl(path, rows):
    with path.open('w') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def unique_rows(rows, key):
    result = {r[key]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f'duplicate {key}')
    return result


def original_failure(raw, variants, cad):
    evidence = []
    for field in ('table', 'ik', 'collision', 'full_path'):
        if raw.get(field) == 'fail':
            evidence.append({'stage': field, 'source': 'raw_capture', 'reason': raw.get('failure_reason')
                             or raw.get('failure_category') or raw.get('failure_stage')})
    if cad['status'] == 'fail':
        evidence.append({'stage': 'table', 'source': 'offline_full_open_CAD',
                         'reason': 'minimum_table_clearance_below_scene_margin'})
    for variant in variants:
        try:
            same = np.allclose(read_pose(variant['pose_base_asset']), read_pose(raw['pose_base_asset']), rtol=0, atol=1e-6)
        except (KeyError, ValueError):
            same = False
        if same and (variant.get('validation_status') == 'fail' or variant.get('open_path') == 'fail'):
            evidence.append({'stage': variant.get('failure_category') or variant.get('failure_stage') or 'open_path',
                             'source': 'captured_same_pose_variant', 'variant_id': variant['variant_id'],
                             'reason': variant.get('failure_reason') or variant.get('failure_evidence')})
    return evidence


def cad_result(matrix, context, include_pregrasp=False):
    vertices, _, _, _, height, margin, pregrasp = context
    clearance = table_clearance(matrix, vertices, height, pregrasp if include_pregrasp else 0.)
    return {'status': 'pass' if clearance >= margin else 'fail',
            'clearance_m': clearance, 'margin_m': margin, 'table_contact': clearance <= 0,
            'scope': 'open_gripper_fixed_orientation_approach' if include_pregrasp else 'full_open_gripper_endpoint'}


def check_variant(task):
    row, parent, meta, context, policy = task
    vertices, chain, asset_to_tip, seed, _, _, _ = context
    check = {'coordinate': {'status': 'unknown'}, 'fk': {'status': 'unknown'},
             'table': {'status': 'unknown'}, 'ik': {'status': 'unknown'},
             'environment_collision': {'status': 'unknown', 'reason': 'original collision backend unavailable'},
             'full_path': {'status': 'unknown', 'reason': 'original TRAC-IK/full-arm planning backend unavailable'}}
    reasons = []
    change = None
    target_centered = None
    method = row.get('method')
    manual = method == 'manual_visual' and row.get('operator_visual_usable') is True
    if not manual:
        reasons.append('manual_visual_confirmation_missing')
    try:
        if row.get('candidate_id') != parent.get('candidate_id'):
            raise ValueError('candidate association mismatch')
        sid = meta['scene_id']
        if (row.get('generation_scene_id') != sid or row.get('planning_scene_id') != sid
                or row.get('generation_state_ref') != {'scene_id': sid, 'field': 'q_generation_start'}):
            raise ValueError('scene or generation state association mismatch')
        target = read_pose(row['pose_base_asset'])
        raw = read_pose(parent['pose_base_asset'])
        asset_tcp = read_pose(meta['T_genx_asset_tcp'])
        supplied_tcp = row.get('measured_pose_base_tcp', row.get('edited_pose_base_tcp'))
        if supplied_tcp is not None:
            tcp = read_pose(supplied_tcp)
            err = error_norms(target @ asset_tcp, tcp)
            if max(err) > 1e-6:
                raise ValueError('asset/TCP reference point mismatch')
        delta = np.linalg.inv(raw) @ target
        change = {'delta_in_original_asset': delta.tolist(),
                  'translation_m': float(np.linalg.norm(delta[:3, 3])),
                  'rotation_deg': float(np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude()))}
        target_centered = (np.linalg.inv(read_pose(meta['T_base_genx_centered_camera'])) @ target).tolist()
        check['coordinate'] = {'status': 'pass'}
        check['table'] = cad_result(target, context)
        check['table_approach'] = cad_result(target, context, True)
        if check['table']['status'] != 'pass':
            reasons.append('full_gripper_table_clearance_failed')
        measured = row.get('measured_joints_rad')
        if measured is None or row.get('measured_pose_base_tcp') is None:
            reasons.append('measured_joints_or_TCP_missing')
            check['fk'] = {'status': 'unknown', 'reason': 'measured joints/TCP missing'}
        else:
            q = np.asarray(measured)
            limits = np.array([[j[3], j[4]] for j in chain])
            if q.shape != (7,) or not np.isfinite(q).all() or np.any((q < limits[:, 0]) | (q > limits[:, 1])):
                raise ValueError('measured joints invalid or outside limits')
            err = error_norms(fk(chain, q), read_pose(row['measured_pose_base_tcp']) @
                              np.linalg.inv(pose(meta['configuration']['tcp_offset'][:3],
                                                 meta['configuration']['tcp_offset'][3:])))
            consistent = err[0] <= policy['fk_position_tolerance_m'] and err[1] <= policy['fk_rotation_tolerance_rad']
            check['fk'] = {'status': 'pass' if consistent else 'fail', 'position_error_m': err[0],
                           'rotation_error_rad': err[1]}
            if not consistent:
                reasons.append('measured_FK_mismatch')
        # Only human measurements and human offline drafts need endpoint replays.
        if method in ('manual_visual', 'offline_operator_edit'):
            check['ik'] = replay(chain, target @ asset_to_tip, seed, 'q_generation_start')
        else:
            check['ik'] = {'status': 'unknown', 'reason': 'automatic variant retained as source evidence only'}
        if check['ik']['status'] != 'pass':
            reasons.append('endpoint_IK_not_reproduced' if check['ik']['status'] == 'not_reproduced'
                           else 'endpoint_IK_unknown')
        if row.get('table') == 'pass' and check['table']['status'] == 'fail':
            reasons.append('captured_table_label_conflicts_with_recheck')
        if manual and (row.get('validation_status') == 'fail' or any(
            row.get(k) == 'fail' for k in ('ik', 'collision', 'open_path', 'full_path')
        )):
            reasons.append('manual_record_contains_captured_failure')
        if method == 'offline_operator_edit' and parent.get('original_pose_sha256') != row.get('original_pose_sha256'):
            reasons.append('draft_original_pose_hash_mismatch')
    except (KeyError, ValueError, TypeError, np.linalg.LinAlgError) as error:
        check['coordinate'] = {'status': 'fail', 'reason': str(error)}
        reasons.append('coordinate_or_required_field_error:' + str(error))
    return {'checks': check, 'quarantine_reasons': reasons,
            'pose_change': change, 'refined_pose_genx_centered_asset': target_centered,
            'manual_refined': manual, 'clean_target_eligible': not reasons}


def validate_scene(files, whole_grasp):
    meta, clouds, geometry, features = scene_inputs(files, whole_grasp)
    context = geometry_context(meta, whole_grasp)
    q = meta['q_generation_start']
    p = meta['q_planning_start']
    generation_started = meta['genx_model']['generation_started_monotonic']
    if not (q['read_started_monotonic'] <= q['read_completed_monotonic'] <= generation_started
            <= p['read_started_monotonic'] <= p['read_completed_monotonic']):
        raise ValueError('generation/planning timestamps inconsistent')
    camera = read_pose(meta['T_base_camera'])
    centered = read_pose(meta['T_base_genx_centered_camera'])
    recomputed = camera @ pose(meta['genx_model']['model_input_origin_camera_m'], [0, 0, 0])
    if not np.allclose(centered, recomputed, rtol=0, atol=1e-8):
        raise ValueError('centered-camera transform inconsistent')
    if not np.allclose(read_pose(meta['T_base_object_points']), np.eye(4), rtol=0, atol=1e-8):
        raise ValueError('base point-cloud reference inconsistent')
    for path, digest in meta['genx_model']['source_sha256'].items():
        if file_sha256(whole_grasp / 'third_party/GraspGenX' / path) != digest:
            raise ValueError('GenX code identity mismatch')
    asset = whole_grasp / 'third_party/GraspGenX/assets/x_grippers' / meta['gripper_model']
    offset = meta['configuration']['tcp_offset']
    lt = pose(offset[:3], offset[3:])
    source = ET.parse(whole_grasp / 'models/nero_with_gripper.urdf')
    gripper = ET.parse(asset / 'gripper.urdf')
    derived = (xml_pose(gripper.find("./joint[@name='world_to_gripper_flange']/origin")) @
               np.linalg.inv(xml_pose(source.find("./joint[@name='gripper_flange_joint']/origin"))) @ lt)
    if not np.allclose(derived, read_pose(meta['T_genx_asset_tcp']), rtol=0, atol=1e-8):
        raise ValueError('asset/TCP transform inconsistent with URDF')
    raw = json.loads(files['raw_grasps.json'])
    variants = json.loads(files['refined_grasps.json'])
    unique_rows(raw, 'candidate_id')
    unique_rows(variants, 'variant_id')
    if any(r['generation_scene_id'] != meta['scene_id'] for r in raw):
        raise ValueError('raw candidate scene mismatch')
    return meta, clouds, geometry, features, context, raw, variants


HELD_OUT_SCENE_SPLITS = {
    '2026-11-24_15-25-33_746901_p914895/scene_0001': 'validation',
    '2026-11-24_16-10-02_318048_p932774/scene_0001': 'test',
}


def choose_split(meta):
    # All candidates and variants from a scene stay together, including unknown records.
    return HELD_OUT_SCENE_SPLITS.get(meta['scene_id'], 'train')


def describe(values):
    if not values:
        return {'n': 0}
    return {'n': len(values), 'min': float(np.min(values)), 'median': float(np.median(values)),
            'p95': float(np.quantile(values, .95)), 'max': float(np.max(values))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, nargs='+', default=[
        Path('data/cucumber/cucumber_genx_residual.zip'), Path('data/radish/radish_genx_residual.zip'),
        Path('data/tomato/tomato_genx_residual.zip'), Path('data/banana/scene_0001.zip'),
        Path('data/radish/scene_0001.zip')])
    parser.add_argument('--whole-grasp', type=Path, default=Path('whole-grasp'))
    parser.add_argument('--legacy-audit', type=Path, default=Path('genx_adapter/docs/M05_MANUAL_RECORDS.jsonl'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--fk-position-tolerance-m', type=float, default=.001)
    parser.add_argument('--fk-rotation-tolerance-deg', type=float, default=.5)
    args = parser.parse_args()
    if args.workers < 1 or args.fk_position_tolerance_m <= 0 or args.fk_rotation_tolerance_deg <= 0:
        parser.error('workers and FK tolerances must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    original_hashes = {str(p.resolve()): file_sha256(p) for p in args.archives}
    old = unique_rows([json.loads(line) for line in args.legacy_audit.read_text().splitlines()], 'variant_id')
    policy = {'manual_confirmation': 'manual_visual and operator_visual_usable=true',
              'required_checks': ['coordinate', 'fk', 'full_open_gripper_endpoint_table_margin', 'endpoint_IK_from_q_generation_start'],
              'full_path_required_for_clean_target': False,
              'fk_position_tolerance_m': args.fk_position_tolerance_m,
              'fk_rotation_tolerance_rad': float(np.deg2rad(args.fk_rotation_tolerance_deg)),
              'ik': {'backend': 'existing M0.5 bounded SciPy URDF solver', 'position_tolerance_m': 1e-5,
                     'rotation_tolerance_rad': 1e-5, 'no_solution_status': 'not_reproduced'},
              'split': 'specified complete scenes held out; all other scenes=train; no candidate-level random split',
              'held_out_scenes': dict(HELD_OUT_SCENE_SPLITS)}
    records, raw_records, scene_entries, scene_reports, archive_issues = [], [], [], [], []
    seen_scenes, seen_variants = set(), set()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for archive in args.archives:
            with ZipFile(archive) as z:
                if z.testzip() is not None:
                    raise ValueError(f'CRC error in {archive}')
                names = z.namelist()
                prefixes = sorted(n[:-len('scene_meta.json')] for n in names if n.endswith('/scene_meta.json'))
                compact_runs = {str(PurePosixPath(prefix).parent) for prefix in prefixes}
                for name in names:
                    if name.endswith('/experiment_result.json') and str(PurePosixPath(name).parent) not in compact_runs:
                        exp = json.loads(z.read(name))
                        archive_issues.append({'record_kind': 'run_without_compact_scene', 'archive': str(archive),
                                               'member': name, 'outcome': exp.get('outcome'),
                                               'quarantine_reasons': ['scene_pointclouds_and_candidate_records_missing']})
                for prefix in prefixes:
                    sid = prefix.rstrip('/')
                    try:
                        files = read_capture(archive, prefix)
                        meta_original = json.loads(files['scene_meta.json'])
                        sid = meta_original['scene_id']
                        if sid in seen_scenes:
                            raise ValueError('duplicate scene ID across archives')
                        seen_scenes.add(sid)
                        meta, clouds, geometry, features, context, raw, variants = validate_scene(files, args.whole_grasp)
                    except (KeyError, ValueError, TypeError, np.linalg.LinAlgError) as error:
                        archive_issues.append({'record_kind': 'invalid_scene', 'scene_id': sid,
                                               'archive': str(archive), 'prefix': prefix,
                                               'quarantine_reasons': [str(error)]})
                        continue
                    # Original compact exports have the object identity in the enclosing experiment record.
                    experiment = str(PurePosixPath(prefix).parent / 'experiment_result.json')
                    result = json.loads(z.read(experiment)) if experiment in names else json.loads(
                        archive.with_name('experiment_result.json').read_text())
                    object_class = result['target']['selected_label']
                    split = choose_split({'scene_id': sid})
                    entry = {'scene_id': sid, 'object_class': object_class, 'split': split,
                             'archive': os.path.relpath(archive.resolve(), args.output.resolve()), 'prefix': prefix,
                             'file_sha256': {key: sha256(value).hexdigest() for key, value in files.items()},
                             'z_env': geometry[:17].tolist(), 'z_table': geometry[17:23].tolist(),
                             'q_cur': geometry[23:30].tolist(), 'z_frame': geometry[30:39].tolist(),
                             'generation_start': meta['q_generation_start'], 'planning_start': meta['q_planning_start']}
                    scene_entries.append(entry)
                    by_id = unique_rows(raw, 'candidate_id')
                    variant_parents = {}
                    for variant in variants:
                        variant_parents.setdefault(variant.get('candidate_id'), []).append(variant)
                    cad = {}
                    for candidate in raw:
                        cid = candidate['candidate_id']
                        try:
                            if not np.isfinite(candidate['genx_score']) or not 0 <= candidate['genx_score'] <= 1:
                                raise ValueError('invalid original score')
                            matrix = read_pose(candidate['pose_base_asset'])
                            cad[cid] = cad_result(matrix, context, True)
                            evidence = original_failure(candidate, variant_parents.get(cid, []), cad[cid])
                            raw_reasons = []
                        except (KeyError, ValueError) as error:
                            cad[cid] = {'status': 'unknown', 'reason': str(error)}
                            evidence, raw_reasons = [], [str(error)]
                        raw_records.append({'record_kind': 'original_candidate', 'scene_id': sid,
                                            'object_class': object_class, 'split': split, 'candidate_id': cid,
                                            'source_record': candidate, 'linked_variants': [r['variant_id'] for r in variant_parents.get(cid, [])],
                                            'offline_table': cad[cid], 'failure_evidence': evidence,
                                            'category': 'C' if evidence else 'D',
                                            'quarantine_reasons': raw_reasons or ([] if evidence else ['original_endpoint_or_path_not_validated'])})
                    valid_variants = []
                    for row in variants:
                        vid = row['variant_id']
                        if vid in seen_variants:
                            raise ValueError('duplicate variant identity across scene sources')
                        seen_variants.add(vid)
                        if row.get('candidate_id') not in by_id:
                            records.append({'record_kind': 'refined_variant', 'scene_id': sid, 'variant_id': vid,
                                            'source_record': row, 'category': 'D',
                                            'quarantine_reasons': ['original_candidate_missing']})
                            continue
                        valid_variants.append(row)
                    tasks = ((row, by_id[row['candidate_id']], meta, context, policy) for row in valid_variants)
                    checked = list(pool.map(check_variant, tasks, chunksize=1))
                    for row, recheck in zip(valid_variants, checked, strict=True):
                        parent = by_id[row['candidate_id']]
                        source_failures = original_failure(parent, variant_parents[row['candidate_id']], cad[row['candidate_id']])
                        record = {
                            'record_kind': 'refined_variant', 'scene_id': sid, 'object_class': object_class,
                            'candidate_id': row['candidate_id'], 'variant_id': row['variant_id'], 'split': split,
                            'source_archive': str(archive), 'source_prefix': prefix,
                            'original_pose_base_asset': parent['pose_base_asset'], 'original_genx_score': parent['genx_score'],
                            'refined_pose_base_asset': row.get('pose_base_asset'), 'refined_pose_base_tcp': row.get('measured_pose_base_tcp'),
                            'q_generation_start': meta['q_generation_start'], 'q_planning_start': meta['q_planning_start'],
                            'generation_state_ref': row.get('generation_state_ref'),
                            'measured_joints_rad': row.get('measured_joints_rad'),
                            'source_record': row, 'original_failure_evidence': source_failures,
                            'category': 'A' if recheck['clean_target_eligible'] else 'D', **recheck,
                            'ik_feasible': True if recheck['checks']['ik']['status'] == 'pass' else 'unknown',
                            'ik_recheck': recheck['checks']['ik'],
                            'human_confirmed': recheck['manual_refined'],
                            'full_path_feasible': 'unknown',
                            'physical_success': row.get('physical_grasp_success') if row.get('physical_grasp_success') is not None else 'unknown',
                            'runtime_executed': 'unknown',
                            'label_source': row.get('label_source'),
                            'legacy_M1_record': row['variant_id'] in old,
                        }
                        if record['legacy_M1_record'] and old[row['variant_id']]['refined_pose_base_asset'] != row['pose_base_asset']:
                            record['category'] = 'D'
                            record['quarantine_reasons'].append('legacy_audit_pose_disagrees')
                        records.append(record)
                    scene_rows = [r for r in records if r['scene_id'] == sid]
                    good = [r for r in scene_rows if r['category'] == 'A']
                    report = {'scene_id': sid, 'object_class': object_class, 'split': split,
                              'raw_candidates': len(raw), 'variants': len(variants),
                              'methods': dict(Counter(r.get('method') for r in variants)),
                              'manual_visual_records': sum(r.get('method') == 'manual_visual' for r in variants),
                              'A': len(good), 'A_independent_candidates': len({r['candidate_id'] for r in good}),
                              'B': sum(bool(r['original_failure_evidence']) for r in good),
                              'C': sum(r['scene_id'] == sid and r['category'] == 'C' for r in raw_records),
                              'D_refined': len(scene_rows) - len(good),
                              'quarantine_reasons': dict(Counter(reason for r in scene_rows for reason in r['quarantine_reasons'])),
                              'original_failures': dict(Counter(stage for r in raw_records if r['scene_id'] == sid
                                                               for stage in {e['stage'] for e in r['failure_evidence']}))}
                    scene_reports.append(report)
                    print(f"{object_class} {sid}: A={report['A']}, B={report['B']}, D variants={report['D_refined']}", flush=True)
    # Encode exactly the clean targets using GenX's existing codec; no model optimization.
    sys.path.insert(0, str(args.whole_grasp / 'third_party/GraspGenX'))
    from graspgenx.utils.transformations import matrix_to_rt
    good = [r for r in records if r['category'] == 'A']
    for record in good:
        meta_entry = next(s for s in scene_entries if s['scene_id'] == record['scene_id'])
        with ZipFile((args.output / meta_entry['archive']).resolve()) as archive:
            meta = json.loads(archive.read(meta_entry['prefix'] + 'scene_meta.json'))
        record['x0_star'] = matrix_to_rt(torch.tensor([record['refined_pose_genx_centered_asset']], dtype=torch.float32),
                                       meta['genx_model']['grasp_repr'], meta['genx_model']['kappa'])[0].tolist()
    paired = [{**r, 'category': 'B', 'clean_target_variant_id': r['variant_id']} for r in good if r['original_failure_evidence']]
    failed = [r for r in raw_records if r['category'] == 'C']
    quarantined = [r for r in records + raw_records if r['category'] == 'D'] + archive_issues
    write_jsonl(args.output / 'A_clean_targets.jsonl', good)
    write_jsonl(args.output / 'B_failure_correction_pairs.jsonl', paired)
    write_jsonl(args.output / 'C_failed_candidates.jsonl', failed)
    write_jsonl(args.output / 'D_quarantine.jsonl', quarantined)
    write_jsonl(args.output / 'all_variants.jsonl', records)
    write_jsonl(args.output / 'all_original_candidates.jsonl', raw_records)
    for entry in scene_entries:
        entry['trainable_count'] = sum(r['scene_id'] == entry['scene_id'] for r in good)
    manifest = {'format': 'genx_adapter_clean_v1', 'audit': 'A_clean_targets.jsonl',
                'audit_sha256': file_sha256(args.output / 'A_clean_targets.jsonl'),
                'scenes': scene_entries, 'policy': policy, 'sources_sha256': original_hashes,
                'features': features, 'legacy_audit_sha256': file_sha256(args.legacy_audit)}
    write_json(args.output / 'manifest.json', manifest)
    write_json(args.output / 'scene_statistics.json', scene_reports)
    all_changes = [r['pose_change'] for r in records if r.get('pose_change') and r.get('source_record', {}).get('method')
                   in ('manual_visual', 'offline_operator_edit')]
    summary = {'A': len(good), 'A_legacy': sum(r['legacy_M1_record'] for r in good),
               'A_new': sum(not r['legacy_M1_record'] for r in good), 'B': len(paired), 'C': len(failed),
               'D': len(quarantined), 'D_refined': sum(r['category'] == 'D' for r in records),
               'raw_total': len(raw_records), 'variant_total': len(records),
               'manual_visual_total': sum(r.get('source_record', {}).get('method') == 'manual_visual' for r in records),
               'A_independent_candidates': len({r['candidate_id'] for r in good}),
               'D_by_kind': dict(Counter(r['record_kind'] for r in quarantined)),
               'manual_quarantine': [{'variant_id': r['variant_id'], 'reasons': r['quarantine_reasons'],
                                      'ik': r['ik_recheck']} for r in records
                                     if r.get('source_record', {}).get('method') == 'manual_visual' and r['category'] == 'D'],
               'by_split': {split: {'scenes': sum(e['split'] == split and e['trainable_count'] > 0 for e in scene_entries),
                                    'A': sum(r['split'] == split for r in good), 'B': sum(r['split'] == split for r in paired)}
                            for split in ('train', 'validation', 'test')},
               'change_translation_m': describe([v['translation_m'] for v in all_changes]),
               'change_rotation_deg': describe([v['rotation_deg'] for v in all_changes]),
               'clean_change_translation_m': describe([r['pose_change']['translation_m'] for r in good]),
               'clean_change_rotation_deg': describe([r['pose_change']['rotation_deg'] for r in good]),
               'deps_available': {k: importlib.util.find_spec(k) is not None for k in ('trac_ik', 'pinocchio', 'fcl', 'open3d')},
               'policy': policy}
    write_json(args.output / 'summary.json', summary)
    if any(file_sha256(Path(path)) != digest for path, digest in original_hashes.items()):
        raise RuntimeError('source archive changed during processing')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
