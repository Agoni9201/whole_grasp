"""Compare archived log signatures with offline replay point by point."""
import csv
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from render import project
from replay import OUT, PRIMARY, ROOT, read_json


def compare(rows):
    signatures = re.compile(r"(\S+) gets within (-?[0-9.]+)mm of environment at sample (\d+)")
    for row in rows:
        history = signatures.findall(row["failure"])
        if not history:
            continue
        stage = "approach" if "stage 2/3" in row["failure"] else "pregrasp"
        checks = []
        for branch in row[stage]:
            m = branch.get("metrics", {})
            if m.get("source") != "environment" or m["margin"] >= 0:
                continue
            rounding = f'{1000 * m["nearest_clearance"]:.1f}'
            signature = (m["primitive"], rounding, str(m["sample_index"]))
            distance_to_map = 1000 * m["distance_to_environment_m"]
            same_sample = signature in history
            same_geometry = signature[:2] in [item[:2] for item in history]
            checks.append((same_sample, same_geometry, -m["margin"], branch, distance_to_map))
        if checks:
            sample, geometry, _, branch, distance_to_map = max(checks, key=lambda x: x[:3])
            yield row["variant"], stage, sample, geometry, branch, distance_to_map
        else:
            yield row["variant"], stage, False, False, None, None


def main():
    rows = read_json(OUT / "replay_all.json")
    matches = list(compare(rows))
    with (OUT / "contact_samples.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["variant", "stage", "signature_match", "primitive_and_clearance_match", "primitive",
                         "clearance_mm", "sample_index_zero_based", "samples", "obstacle_x_mm", "obstacle_y_mm",
                         "obstacle_z_mm", "distance_to_obstacle_map_mm", "distance_to_target_mm",
                         "tcp_x_mm", "tcp_y_mm", "tcp_z_mm"])
        for variant, stage, exact, close, branch, map_distance in matches:
            if branch is None:
                writer.writerow([variant, stage, exact, close])
                continue
            m = branch["metrics"]
            xyz = np.array(m["nearest_point_base"]) * 1000
            tcp = np.array(branch["T_base_tcp_sample"])[:3, 3] * 1000
            writer.writerow([variant, stage, exact, close, m["primitive"], round(m["nearest_clearance"] * 1000, 3),
                             m["sample_index"], m["samples"], *np.round(xyz, 2), round(map_distance, 3),
                             round(m["distance_to_target_m"] * 1000, 2), *np.round(tcp, 2)])
    print(Counter((stage, exact, close, branch is not None, distance == 0.)
                  for _, stage, exact, close, branch, distance in matches))

    report = read_json(PRIMARY / "table_reference/table_reference_report.json")
    view = report["views"][2]
    source = ROOT / view["source"]
    metadata = read_json(source / "metadata.json")
    pose_inv = np.linalg.inv(np.array(view["T_registration"]) @ np.array(metadata["T_base_camera"]))
    rgb = Image.open(source / "color.png").convert("RGB")
    mask = np.asarray(Image.open(source / "selected_target_mask.png").convert("L")) > 0
    fig, ax = plt.subplots(figsize=(8, 6.2), layout="constrained")
    ax.imshow(rgb)
    ax.contour(mask, levels=[.5], colors=["#55efb2"], linewidths=1.4)
    plotted = []
    for stage, color, label in (("pregrasp", "#ff334e", "Transit to pregrasp"),
                                ("approach", "#ffac28", "Final approach")):
        points = np.array([b["metrics"]["nearest_point_base"] for _, s, exact, _, b, _ in matches
                           if s == stage and exact])
        uv, _ = project(points, pose_inv, metadata["intrinsics"])
        ax.scatter(*uv.T, edgecolors="white", c=color, linewidths=1, s=62,
                   label=f"{label} ({len(points)} trials)")
        plotted.append(uv)
    ys, xs = np.nonzero(mask)
    framing = np.vstack([*plotted, [xs.min(), ys.min()], [xs.max(), ys.max()]])
    low = framing.min(axis=0) - 50
    high = framing.max(axis=0) + 50
    ax.set(xlim=(low[0], high[0]), ylim=(high[1], low[1]))
    ax.axis("off")
    ax.set_title("Limiting points that reproduced the original collision log", fontsize=15, weight="bold")
    fig.legend(loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(OUT / "matched_limiting_points.png", dpi=160)


if __name__ == "__main__":
    main()
