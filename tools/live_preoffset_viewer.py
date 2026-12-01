"""Isolated non-blocking Open3D live viewer for virtual grasp pre-offset tuning."""
import json
import select
import sys
import time

import numpy as np
import open3d as o3d


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: live_preoffset_viewer.py <config.json>")
    cfg = json.loads(open(sys.argv[1], "r", encoding="utf-8").read())

    geometries = []
    scene_ply = cfg.get("scene_ply")
    if scene_ply:
        scene_pcd = o3d.io.read_point_cloud(scene_ply)
        geometries.append(scene_pcd)
    target_ply = cfg.get("target_ply")
    if target_ply:
        target_pcd = o3d.io.read_point_cloud(target_ply)
        if not target_pcd.has_colors():
            target_pcd.paint_uniform_color([0.95, 0.2, 0.2])
        geometries.append(target_pcd)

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
        window_name="GraspGenX 实时虚拟预偏移 3D 预览（红=未通过 / 绿=可安全进入）",
        width=1024,
        height=768,
    )
    for g in geometries:
        vis.add_geometry(g)

    def apply_update(payload):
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

    if "initial" in cfg:
        apply_update(cfg["initial"])
        vis.reset_view_point(True)

    try:
        while vis.poll_events():
            while select.select([sys.stdin], [], [], 0.0)[0]:
                line = sys.stdin.readline()
                if not line:
                    return
                line = line.strip()
                if not line:
                    continue
                if line == "QUIT":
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
