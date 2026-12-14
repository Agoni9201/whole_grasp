"""Render the replay's contacts on registered RGB frames and around the TCP."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from replay import OUT, PRIMARY, ROOT, SCENE, read_json, transform

COLORS = ("#ff334e", "#ffac28", "#c48cff")
LABELS = ("A  Transit / finger", "B  Approach / finger", "C  Approach / camera")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})


def project(points, world_to_camera, intrinsics):
    camera = transform(points, world_to_camera)
    x, y, z = camera.T
    return np.column_stack((intrinsics["fx"] * x / z + intrinsics["cx"],
                            intrinsics["fy"] * y / z + intrinsics["cy"])), z


def draw_rgb(table, contacts):
    fig = plt.figure(figsize=(15, 5.8), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1, .095])
    axes = [fig.add_subplot(grid[0, column]) for column in range(3)]
    footer = fig.add_subplot(grid[1, :])
    footer.axis("off")
    fig.suptitle("Replay contacts projected into the three saved RGB views", weight="bold", fontsize=18)
    source_data = []
    view_names = ("Initial", "Side / NBV 35", "Side / NBV 45")
    for ax, view, title in zip(axes, table["views"], view_names):
        directory = ROOT / view["source"]
        meta = read_json(directory / "metadata.json")
        registration = np.array(view["T_registration"])
        camera = registration @ np.array(meta["T_base_camera"])
        rgb = np.asarray(Image.open(directory / "color.png").convert("RGB"))
        mask = np.asarray(Image.open(directory / "selected_target_mask.png").convert("L")) > 0
        depth = np.load(directory / "depth_m.npy")
        with np.load(directory / "clouds.npz") as clouds:
            obstacle_tree = cKDTree(transform(clouds["obstacle_base_points"], registration))
        ax.imshow(rgb)
        ax.contour(mask, levels=[.5], colors=["#55efb2"], linewidths=1.2)
        projected = []
        for record, color, label in zip(contacts, COLORS, LABELS):
            metrics = record["metrics"]
            points = np.array(metrics["collision_points_base"])
            nearest = np.array(metrics["nearest_point_base"])
            uv, z = project(np.vstack([points, nearest]), np.linalg.inv(camera), meta["intrinsics"])
            dist, _ = obstacle_tree.query(np.vstack([points, nearest]))
            supported = (dist <= .0075) & (z > 0)
            visible = ((uv[:, 0] >= 3) & (uv[:, 0] < depth.shape[1] - 3) &
                       (uv[:, 1] >= 3) & (uv[:, 1] < depth.shape[0] - 3))
            residual = np.full(len(uv), np.nan)
            for i in np.flatnonzero(visible):
                u, v = np.rint(uv[i]).astype(int)
                patch = depth[v-2:v+3, u-2:u+3]
                measured = patch[np.isfinite(patch) & (patch > 0)]
                if measured.size:
                    errors = measured - z[i]
                    residual[i] = errors[np.argmin(np.abs(errors))]
            confirmed = visible & supported & (np.abs(residual) <= .010)
            projected.append(uv[visible])
            hits = uv[:-1][confirmed[:-1]]
            ax.scatter(*hits.T, c=color, s=14, linewidths=0, alpha=.85, zorder=4)
            if visible[-1]:
                u, v = uv[-1]
                ax.scatter(u, v, s=112, marker="o", edgecolors="white", facecolors="none",
                           linewidths=2, zorder=5)
                ax.scatter(u, v, s=100, marker="o", edgecolors=color, facecolors="none",
                           linewidths=1.4, zorder=6)
            source_data.append(dict(view=title, contact=label,
                                    nearest_uv=uv[-1].tolist(),
                                    nearest_obstacle_distance_mm=float(dist[-1] * 1000),
                                    nearest_depth_residual_mm=float(residual[-1] * 1000)
                                    if np.isfinite(residual[-1]) else None,
                                    matched=int(confirmed[:-1].sum()), total=len(points)))
        ys, xs = np.nonzero(mask)
        framing = np.vstack([*projected, [xs.min(), ys.min()], [xs.max(), ys.max()]])
        lo = framing.min(axis=0) - 50
        hi = framing.max(axis=0) + 50
        ax.set(xlim=(max(0, lo[0]), min(rgb.shape[1], hi[0])),
               ylim=(min(rgb.shape[0], hi[1]), max(0, lo[1])), title=title)
        ax.axis("off")
    handles = [plt.Line2D([], [], marker="o", color=color, linestyle="", label=label)
               for color, label in zip(COLORS, LABELS)]
    handles.append(plt.Line2D([], [], color="#36af80", label="Banana mask"))
    footer.legend(handles=handles, loc="lower center", ncol=4, frameon=False, borderaxespad=0)
    footer.text(.5, .92, "Dots have a matching raw obstacle return. Rings mark the projected limiting point.",
                ha="center", color="#374151")
    fig.savefig(OUT / "obstacle_rgb.png", dpi=160)
    plt.close(fig)
    return source_data


def draw_geometry(replay, contacts):
    target = np.load(SCENE / "object_points.npy") * 1000
    environment = np.load(SCENE / "environment_points.npy") * 1000
    center = np.median(target, axis=0)
    local = environment[(np.abs(environment[:, 0] - center[0]) < 130) &
                        (np.abs(environment[:, 1] - center[1]) < 105) &
                        (environment[:, 2] > -12) & (environment[:, 2] < 145)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), layout="constrained")
    fig.suptitle("Collision points and pregrasp pose in robot base coordinates", weight="bold", fontsize=18)
    panels = [(0, 1, "Top view"), (1, 2, "End view"), (0, 2, "Side view")]
    pose_colors = ("#69849c", "#1b75bb")
    for ax, (i, j, title) in zip(axes, panels):
        ax.set_facecolor("#f8fafc")
        ax.scatter(local[:, i], local[:, j], s=3, color="#8493a5", alpha=.20, linewidths=0)
        ax.scatter(target[:, i], target[:, j], s=4, color="#2c9472", alpha=.33, linewidths=0)
        for record, color, name in zip(contacts, COLORS, "ABC"):
            metrics = record["metrics"]
            pts = np.array(metrics["collision_points_base"]) * 1000
            nearest = np.array(metrics["nearest_point_base"]) * 1000
            ax.scatter(pts[:, i], pts[:, j], s=11, color=color, alpha=.68, linewidths=0, zorder=3)
            ax.scatter(nearest[i], nearest[j], s=90, color=color, edgecolor="#1f2937", linewidth=.9, zorder=8)
            label_offset = (5, 7) if (i, j) != (1, 2) else {"A": (10, 7), "B": (-15, -16), "C": (-15, 9)}[name]
            ax.annotate(name, (nearest[i], nearest[j]), xytext=label_offset,
                        textcoords="offset points", fontweight="bold", zorder=9)
            sample_tcp = np.array(record["T_base_tcp_sample"])[:3, 3] * 1000
            ax.plot([nearest[i], sample_tcp[i]], [nearest[j], sample_tcp[j]], color=color,
                    alpha=.60, linestyle=":", linewidth=1.15, zorder=4)
            ax.scatter(sample_tcp[i], sample_tcp[j], marker="x", s=45, color=color, zorder=8)
        for row, color, line in zip((replay[0], replay[2]), pose_colors, ("--", "-")):
            start = np.asarray(row["tcp_pre"])[:3, 3] * 1000
            end = np.asarray(row["tcp_grasp"])[:3, 3] * 1000
            flange = np.asarray(row["flange_pre"])[:3, 3] * 1000
            ax.scatter(start[i], start[j], marker="D", s=47, color=color, edgecolor="white", zorder=7)
            ax.plot([flange[i], start[i]], [flange[j], start[j]], linestyle=line,
                    color=color, alpha=.48, linewidth=1.3, zorder=5)
            ax.annotate("", (end[i], end[j]), (start[i], start[j]), zorder=6,
                        arrowprops={"arrowstyle": "-|>", "color": color, "linestyle": line, "lw": 2.1})
        ax.set(title=title, xlabel=f"{'XYZ'[i]} (mm)", ylabel=f"{'XYZ'[j]} (mm)", aspect="equal")
        ax.grid(alpha=.17, zorder=0)
    handles = [plt.Line2D([], [], marker="o", color=color, linestyle="", label=label)
               for color, label in zip(COLORS, LABELS)]
    handles.extend([plt.Line2D([], [], marker="D", color=pose_colors[0], linestyle="--", label="50 mm / IK failed"),
                    plt.Line2D([], [], marker="D", color=pose_colors[1], label="90 mm / solved pregrasp"),
                    plt.Line2D([], [], marker=".", color="#2c9472", linestyle="", label="Banana cloud")])
    handles.append(plt.Line2D([], [], marker="x", color="#475569", linestyle=":", label="TCP at limiting sample"))
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(OUT / "obstacle_and_pregrasp.png", dpi=160)
    plt.close(fig)


def main():
    import json
    replay = read_json(OUT / "replay.json")
    by_variant = {row["variant"]: row for row in replay}
    replay = [by_variant[key] for key in ("g34:v1", "g34:v1273", "g34:v1276", "g22:v1323")]
    contacts = [replay[1]["pregrasp"][0], replay[2]["approach"][0], replay[3]["approach"][0]]
    table = read_json(PRIMARY / "table_reference/table_reference_report.json")
    source_data = draw_rgb(table, contacts)
    draw_geometry(replay, contacts)
    (OUT / "projection.json").write_text(json.dumps(source_data, indent=2, allow_nan=False) + "\n")
    for row in source_data:
        print(row)
    for row in replay:
        print(row["variant"], "Pregrasp pose RPY deg",
              np.round(Rotation.from_matrix(np.array(row["tcp_pre"])[:3, :3]).as_euler("xyz", degrees=True), 2))


if __name__ == "__main__":
    main()
