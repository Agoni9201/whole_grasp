"""Join frozen candidate generation and offline geometry checks for M3."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from .frozen_genx import file_sha256


SPLIT = {42: "train", 43: "validation", 44: "test"}
FEATURES = [["object", 512], ["pose_r3_so3", 6], ["environment", 17], ["table", 6],
            ["joints", 7], ["base_frame", 9], ["genx_score", 1]]


def group_key(group):
    return group["scene_id"], group["seed"], group.get("strength", group.get("lambda"))


def candidate_key(row):
    return row["sampler_pass"], row["sample_index"]


def unique_index(rows, key):
    result = {key(row): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate source keys")
    return result


def assemble_group(source, checked_rows, split):
    key = group_key(source)
    scene, seed, strength = key
    candidates = unique_index(source["candidates"], candidate_key)
    labels = unique_index(checked_rows, candidate_key)
    if set(candidates) != set(labels) or len(candidates) != 128:
        raise ValueError(f"{key}: incomplete candidate join")
    if sorted(r["rank"] for r in candidates.values()) != list(range(1, 129)):
        raise ValueError(f"{key}: invalid source rank")
    vectors, rows = [], []
    embeddings = np.asarray(source["object_embeddings"])
    geometry = np.asarray(source["scene_geometry"])
    if embeddings.shape != (2, 512) or geometry.shape != (39,):
        raise ValueError(f"{key}: unexpected feature shape")
    for pair, candidate in candidates.items():
        checked = labels[pair]
        if any(checked[field] != value for field, value in candidate.items()):
            raise ValueError(f"{key}/{pair}: checked candidate payload mismatch")
        ik = checked["ik"]["status"]
        if ik not in {"pass", "not_reproduced"}:
            raise ValueError("unexpected IK status")
        label = 0 if not checked["table_pass"] else 1 if ik == "pass" else None
        vec = np.r_[embeddings[pair[0]], candidate["pose_code"], geometry, candidate["score"]]
        if vec.shape != (558,) or not np.isfinite(vec).all():
            raise ValueError(f"{key}/{pair}: invalid training feature")
        vectors.append(vec)
        rows.append({"scene_id": scene, "scene": source["object_class"], "seed": seed,
                     "lambda": strength, "sampler_pass": pair[0], "sample_index": pair[1],
                     "split": split, **candidate,
                     "q_generation_start_rad": source["q_generation_start_rad"],
                     "table_contact": checked["table_contact"], "table_pass": checked["table_pass"],
                     "ik": ik, "joint_label": label, "full_path": checked["direct_full_path"]})
    if sum(r["retained_by_topk"] for r in rows) != 40:
        raise ValueError("expected 40 retained candidates")
    return vectors, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path("genx_adapter/outputs/m2/generation.json"))
    args = parser.parse_args()
    generation = args.run / "generation.json"
    checks = args.run / "candidate_checks.json"
    bundle = json.loads(generation.read_text())
    generated = unique_index(bundle["runs"], group_key)
    evaluated = unique_index(json.loads(checks.read_text()), group_key)
    reference = json.loads(args.reference.read_text())
    if any(bundle[k] != reference[k] for k in ("weights_sha256", "genx_state_sha256")):
        raise ValueError("frozen GenX or Adapter identity differs from M2")
    original = unique_index(reference["runs"], group_key)
    if (set(generated) != set(evaluated) or len(generated) != 24
            or {k[1] for k in generated} != set(SPLIT)):
        raise ValueError("expected paired checks for three seeds and both scenes")
    vectors, rows, groups, replay = [], [], [], []
    pairs = {}
    for key, source in generated.items():
        scene, seed, strength = key
        candidates = unique_index(source["candidates"], candidate_key)
        if key in original:
            previous = unique_index(original[key]["candidates"], candidate_key)
            if set(previous) != set(candidates):
                raise ValueError("replay candidate keys differ")
            pose_error = max(float(np.max(np.abs(np.asarray(v["pose_base_asset"]) -
                                                previous[k]["pose_base_asset"]))) for k, v in candidates.items())
            score_error = max(abs(v["score"] - previous[k]["score"]) for k, v in candidates.items())
            replay.append({"scene": source["object_class"], "lambda": strength,
                           "pose_max_abs": pose_error, "score_max_abs": score_error,
                           "retention_identical": all(v["retained_by_topk"] == previous[k]["retained_by_topk"]
                                                     for k, v in candidates.items()),
                           "within_tolerance": max(pose_error, score_error) <= 1e-5})
        group_vectors, group_rows = assemble_group(source, evaluated[key]["candidates"], SPLIT[seed])
        totals, retained_totals = Counter(), Counter()
        for row in group_rows:
            target = "unknown" if row["joint_label"] is None else str(row["joint_label"])
            totals[target] += 1
            if row["retained_by_topk"]:
                retained_totals[target] += 1
            pair_key = (scene, seed, *candidate_key(row))
            pairs.setdefault(pair_key, set()).add((SPLIT[seed], strength))
        rows.extend(group_rows)
        vectors.extend(group_vectors)
        if sum(retained_totals.values()) != 40:
            raise ValueError("expected 40 retained candidates")
        groups.append({"scene": source["object_class"], "seed": seed,
                       "lambda": strength, "full": dict(totals), "retained": dict(retained_totals)})
    for variants in pairs.values():
        if len({s for s, _ in variants}) != 1 or {v for _, v in variants} != {0, .1, .5, 1}:
            raise ValueError("split leakage or incomplete lambda pairing")
    torch.save(torch.tensor(np.asarray(vectors), dtype=torch.float32), args.run / "features.pt")
    with (args.run / "candidates.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    manifest = {"split_seeds": {split: seed for seed, split in SPLIT.items()},
                "rows": len(rows), "pair_groups": len(pairs), "groups": groups,
                "feature_layout": FEATURES, "seed42_replay": replay,
                "sha256": {**{p.name: file_sha256(p) for p in
                              (checks, generation, args.run / "features.pt", args.run / "candidates.jsonl")},
                           "reference_generation": file_sha256(args.reference)}}
    (args.run / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(rows)} joined candidates, {len(pairs)} paired groups; seed42 matches "
          f"{sum(r['within_tolerance'] for r in replay)}/{len(replay)} groups")


if __name__ == "__main__":
    main()
