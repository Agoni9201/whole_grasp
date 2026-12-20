"""Diagnose GenX rankings using the existing M2 offline proxy labels."""
import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import rankdata


KS = (1, 5, 10, 20)


def distribution(scores):
    if not scores:
        return {"n": 0, "mean": None, "p25": None, "median": None, "p75": None}
    q25, median, q75 = np.quantile(scores, [.25, .50, .75])
    return {"n": len(scores), "mean": mean(scores), "p25": float(q25),
            "median": float(median), "p75": float(q75)}


def auc(positive, negative):
    if not positive or not negative:
        return None
    ranks = rankdata(positive + negative, method="average")
    n = len(positive)
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * len(negative)))


def diagnose(rows):
    yes = [r for r in rows if r["table_pass"] and r["ik"]["status"] == "pass"]
    definite_no = [r for r in rows if not r["table_pass"]]
    unresolved = [r for r in rows if r["table_pass"] and r["ik"]["status"] == "not_reproduced"]
    positive = [r["score"] for r in yes]
    negative = [r["score"] for r in definite_no]
    unknown = [r["score"] for r in unresolved]
    feasible_ranks = [i for i, r in enumerate(rows, 1) if r["table_pass"] and r["ik"]["status"] == "pass"]
    return {
        "n": len(rows), "confirmed_proxy_pass": len(yes), "table_reject": len(definite_no),
        "table_pass_ik_not_reproduced": len(unresolved),
        "best_feasible_rank": feasible_ranks[0] if feasible_ranks else None,
        "best_feasible_full_rank": yes[0]["rank"] if yes else None,
        "top1_score": rows[0]["score"],
        "best_feasible_score": yes[0]["score"] if yes else None,
        "oracle_best_candidate": {"sampler_pass": yes[0]["sampler_pass"],
                                  "sample_index": yes[0]["sample_index"]} if yes else None,
        "feasible_at": {str(k): any(rank <= k for rank in feasible_ranks) for k in KS},
        "feasible_count_at": {str(k): sum(rank <= k for rank in feasible_ranks) for k in KS},
        "oracle_hits": {str(k): bool(yes) for k in (1, 5)},
        "oracle_counts": {str(k): min(k, len(yes)) for k in (1, 5)},
        "auroc_proxy_observed_pass": auc(positive, negative + unknown),
        "auroc_excluding_unresolved": auc(positive, negative),
        "score_distribution": {"proxy_pass": distribution(positive),
                               "proxy_no_observed_pass": distribution(negative + unknown),
                               "table_reject": distribution(negative),
                               "table_pass_ik_not_reproduced": distribution(unknown)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("genx_adapter/outputs/m2"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = {k: args.input / f"{k}.json" for k in ("generation", "candidate_checks", "metrics")}
    generated = {(r["scene_id"], r["strength"]): r for r in json.loads(paths["generation"].read_text())["runs"]}
    checked = {(r["scene_id"], r["lambda"]): r["candidates"] for r in json.loads(paths["candidate_checks"].read_text())}
    original_stats = json.loads(paths["metrics"].read_text())["runs"]
    if set(generated) != set(checked) or len(checked) != 8:
        raise ValueError("M2 scene and strength groups differ")
    source_hashes = {}
    for key, path in paths.items():
        with path.open("rb") as f:
            source_hashes[key] = file_digest(f, "sha256").hexdigest()
    groups = []
    for (scene, strength), source in generated.items():
        rows = sorted(checked[scene, strength], key=lambda r: r["rank"])
        if len(rows) != 128 or [r["rank"] for r in rows] != list(range(1, 129)):
            raise ValueError("missing or duplicate candidate ranks")
        if len({(r["sampler_pass"], r["sample_index"]) for r in rows}) != 128:
            raise ValueError("duplicate sample identities")
        if any(any(r.get(key) != value for key, value in g.items())
               for r, g in zip(rows, source["candidates"], strict=True)):
            raise ValueError("candidate source identity, pose, or score mismatch")
        if any(a["score"] < b["score"] for a, b in zip(rows, rows[1:])):
            raise ValueError("input rank is not descending by GenX score")
        if any(r["ik"]["status"] not in {"pass", "not_reproduced"} for r in rows):
            raise ValueError("unrecognized IK status")
        if any(r["table_contact"] and r["table_pass"] for r in rows):
            raise ValueError("contact and table labels conflict")
        kept = [r for r in rows if r["retained_by_topk"]]
        if len(kept) != 40:
            raise ValueError("unexpected original retained pool size")
        stats, = (r for r in original_stats if r["scene"] == source["object_class"] and r["lambda"] == strength)
        full = diagnose(rows)
        contacts = sum(r["table_contact"] for r in rows)
        if (contacts, full["table_reject"], full["confirmed_proxy_pass"]) != (
            stats["table_contacts"], stats["table_rejected"], stats["table_and_endpoint_ik_pass"]
        ):
            raise ValueError("M2 candidate labels and summary disagree")
        groups.append({"scene": source["object_class"], "scene_id": scene, "lambda": strength,
                       "table_contacts": contacts, "table_rejected": full["table_reject"],
                       "full": full, "retained": diagnose(kept)})

    aggregate = []
    for strength in sorted({g["lambda"] for g in groups}):
        subset = [g for g in groups if g["lambda"] == strength]
        total = {"lambda": strength, "scenes": len(subset),
                 "table_contacts": sum(r["table_contacts"] for r in subset),
                 "table_rejected": sum(r["table_rejected"] for r in subset)}
        for pool in ("full", "retained"):
            runs = [g[pool] for g in subset]
            total[pool] = {
                "n": sum(r["n"] for r in runs),
                "confirmed_proxy_pass": sum(r["confirmed_proxy_pass"] for r in runs),
                "scene_hits_at": {str(k): sum(r["feasible_at"][str(k)] for r in runs) for k in KS},
                "candidate_counts_at": {str(k): sum(r["feasible_count_at"][str(k)] for r in runs) for k in KS},
                "oracle_scene_hits": {str(k): sum(r["oracle_hits"][str(k)] for r in runs) for k in (1, 5)},
                "macro_auroc": {
                    key: mean([r[key] for r in runs if r[key] is not None])
                    if any(r[key] is not None for r in runs) else None
                    for key in ("auroc_proxy_observed_pass", "auroc_excluding_unresolved")
                },
            }
        aggregate.append(total)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "ranking.json").write_text(json.dumps({
        "source_sha256": source_hashes, "label": "table_pass and bounded SciPy endpoint IK pass",
        "groups": groups, "by_lambda": aggregate,
    }, indent=2, allow_nan=False) + "\n")
    flat = []
    for g in groups:
        for pool in ("full", "retained"):
            r = g[pool]
            flat.append({
                "scene": g["scene"], "lambda": g["lambda"], "pool": pool, "n": r["n"],
                "proxy_pass": r["confirmed_proxy_pass"],
                "best_rank": r["best_feasible_rank"], "best_full_rank": r["best_feasible_full_rank"],
                "top1_score": r["top1_score"], "best_feasible_score": r["best_feasible_score"],
                **{f"feasible_count_at_{k}": r["feasible_count_at"][str(k)] for k in KS},
                **{f"oracle_count_at_{k}": r["oracle_counts"][str(k)] for k in (1, 5)},
                "auroc": r["auroc_proxy_observed_pass"],
                "auroc_without_unresolved": r["auroc_excluding_unresolved"],
            })
    with (args.output / "ranking.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)


if __name__ == "__main__":
    main()
