"""Isolated non-blocking Open3D live viewer for virtual grasp pre-offset tuning."""
import json
import os
from pathlib import Path
import select
import sys
import time

import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from real_nero_grasp.preoffset_feedback import HIGHLIGHT_COLOR, highlight_colors


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: live_preoffset_viewer.py <config.json>")
    cfg = json.loads(open(sys.argv[1], "r", encoding="utf-8").read())

    geometries = []
    observed_clouds = []
    scene_ply = cfg.get("scene_ply")
    if scene_ply:
        scene_pcd = o3d.io.read_point_cloud(scene_ply)
        if not scene_pcd.has_colors():
            scene_pcd.paint_uniform_color([.6, .6, .6])
        geometries.append(scene_pcd)
        observed_clouds.append((scene_pcd, np.asarray(scene_pcd.colors).copy()))
    target_ply = cfg.get("target_ply")
    if target_ply:
        target_pcd = o3d.io.read_point_cloud(target_ply)
        if not target_pcd.has_colors():
            target_pcd.paint_uniform_color([0.95, 0.2, 0.2])
        geometries.append(target_pcd)
        observed_clouds.append((target_pcd, np.asarray(target_pcd.colors).copy()))

    # Subtle tabletop reference grid around target XY
    table_z = cfg.get("table_z")
    center_xy = cfg.get("center_xy")
    if table_z is not None and center_xy is not None:
        cx, cy = float(center_xy[0]), float(center_xy[1])
        half = 0.22
        pts = np.array([
            [cx - half, cy - half, float(table_z)],
            [cx + half, cy - half, float(table_z)],
            [cx + half, cy + half, float(table_z)],
            [cx - half, cy + half, float(table_z)],
        ], dtype=float)
        lines = np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=np.int32)
        grid = o3d.geometry.LineSet(
            points=o3d.utility.Vector3dVector(pts),
            lines=o3d.utility.Vector2iVector(lines),
        )
        grid.paint_uniform_color([0.45, 0.45, 0.45])
        geometries.append(grid)

    gripper_obj = cfg["gripper_obj"]
    base_mesh = o3d.io.read_triangle_mesh(gripper_obj)
    base_mesh.compute_vertex_normals()
    base_vertices = np.asarray(base_mesh.vertices, dtype=float).copy()

    live_mesh = o3d.geometry.TriangleMesh(base_mesh)
    live_mesh.paint_uniform_color([0.9, 0.2, 0.2])
    geometries.append(live_mesh)

    frame_base = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.06)
    frame_base_vertices = np.asarray(frame_base.vertices, dtype=float).copy()
    live_frame = o3d.geometry.TriangleMesh(frame_base)
    geometries.append(live_frame)

    approach_line = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(np.zeros((2, 3), dtype=float)),
        lines=o3d.utility.Vector2iVector(np.array([[0, 1]], dtype=np.int32)),
    )
    approach_line.paint_uniform_color([0.8, 0.1, 1.0])
    geometries.append(approach_line)

    vis = o3d.visualization.Visualizer()
    vis.create_window(
        window_name="GraspGenX 虚拟预偏移（紫色点云=路径受阻 / 红色夹爪=未通过 / 绿色=可安全进入）",
        width=1024,
        height=768,
    )
    for g in geometries:
        vis.add_geometry(g)
    collision_cloud = o3d.geometry.PointCloud()
    collision_cloud_added = False

    def apply_update(payload):
        nonlocal collision_cloud_added
        T_asset = np.asarray(payload["T_base_asset"], dtype=float).reshape(4, 4)
        T_tcp = np.asarray(payload["T_base_tcp"], dtype=float).reshape(4, 4)
        p_pre = np.asarray(payload["pre_xyz"], dtype=float).reshape(3)
        color = payload.get("color", [0.9, 0.2, 0.2])

        v_asset = base_vertices @ T_asset[:3, :3].T + T_asset[:3, 3]
        live_mesh.vertices = o3d.utility.Vector3dVector(v_asset)
        live_mesh.compute_vertex_normals()
        live_mesh.paint_uniform_color(color)
        vis.update_geometry(live_mesh)

        v_frame = frame_base_vertices @ T_tcp[:3, :3].T + T_tcp[:3, 3]
        live_frame.vertices = o3d.utility.Vector3dVector(v_frame)
        vis.update_geometry(live_frame)

        approach_line.points = o3d.utility.Vector3dVector(
            np.vstack([p_pre, T_tcp[:3, 3]])
        )
        vis.update_geometry(approach_line)

        highlights = np.asarray(payload.get("collision_points_base", []), dtype=float).reshape(-1, 3)
        highlights = highlights[np.isfinite(highlights).all(axis=1)]
        for cloud, original_colors in observed_clouds:
            cloud.colors = o3d.utility.Vector3dVector(
                highlight_colors(np.asarray(cloud.points), original_colors, highlights))
            vis.update_geometry(cloud)
        if len(highlights):
            collision_cloud.points = o3d.utility.Vector3dVector(highlights)
            collision_cloud.paint_uniform_color(HIGHLIGHT_COLOR)
            if collision_cloud_added:
                vis.update_geometry(collision_cloud)
            else:
                vis.add_geometry(collision_cloud, reset_bounding_box=False)
                collision_cloud_added = True
        elif collision_cloud_added:
            vis.remove_geometry(collision_cloud, reset_bounding_box=False)
            collision_cloud_added = False

    if "initial" in cfg:
        apply_update(cfg["initial"])
        vis.reset_view_point(True)

    try:
        stdin_fd = sys.stdin.fileno()
        pending = b""
        while vis.poll_events():
            # Read the pipe directly: TextIOWrapper.readline can buffer a later
            # highlight-clear update while select reports no remaining fd data.
            while select.select([stdin_fd], [], [], 0.0)[0]:
                data = os.read(stdin_fd, 65536)
                if not data:
                    return
                pending += data
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    line = line.strip()
                    if not line:
                        continue
                    if line == b"QUIT":
                        return
                    try:
                        apply_update(json.loads(line))
                    except Exception:
                        pass
            vis.update_renderer()
            time.sleep(0.02)
    finally:
        vis.destroy_window()


if __name__ == "__main__":
    main()
