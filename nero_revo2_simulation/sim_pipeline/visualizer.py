"""Save calibrated exposures and replayable base-frame geometry at the time each becomes available."""
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from .common import HARDWARE, ROOT, dump
from .genx_bridge import model_root
from real_nero_grasp.pointcloud_fusion import _make_cloud_from_points_colors
from real_nero_grasp.preview_process import _pack_geometries
from real_nero_grasp.visualization import get_o3d


def lines(points, edges, color):
    o3d = get_o3d()
    obj = o3d.geometry.LineSet()
    obj.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    obj.lines = o3d.utility.Vector2iVector(np.asarray(edges, dtype=np.int32))
    return obj.paint_uniform_color(color)


def jaws(pose, color):
    # Nero TCP +X approaches the object, +Z spans the 100 mm jaw opening.
    local = np.array([[.008,0,-.05],[-.052,0,-.05],[-.052,0,.05],[.008,0,.05],
                      [-.052,0,0],[-.094,0,0]])
    T = np.asarray(pose)
    return lines(local @ T[:3,:3].T + T[:3,3], [[0,1],[1,2],[2,3],[4,5]], color)


def title_image(rgb, mask, title):
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    image[mask] = (.68*image[mask]+.32*np.array([20,220,255])).astype(np.uint8)
    contours = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(image, contours, -1, (18,235,255), 2, cv2.LINE_AA)
    cv2.rectangle(image,(0,0),(image.shape[1],42),(30,32,32),-1)
    cv2.putText(image,title,(16,29),cv2.FONT_HERSHEY_SIMPLEX,.75,(255,255,255),1,cv2.LINE_AA)
    return image


class TrialVisualizer:
    def __init__(self, directory, *, interactive=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.interactive = interactive
        self.exposures = []
        self.scene = []
        self.center_image = None
        self.focus = None

    def worker(self, action, path):
        # Each child owns its graphics context. Waiting here freezes simulation time.
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT), str(HARDWARE))),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", EGL_PLATFORM="surfaceless")
        subprocess.run([sys.executable, "-m", "sim_pipeline.visualizer", action, str(path),
                        "interactive" if self.interactive else "save"], env=env, check=True, close_fds=True)

    def save_image(self, name, image):
        path = self.directory / (name+".png")
        if not cv2.imwrite(str(path), image):
            raise OSError(f"Cannot write {path}")
        return path

    def wrist(self, label, rgb, mask):
        stem = {"initial":"01_initial","center":"02_center","side":"03_side"}[label]
        photo = title_image(rgb,mask,f"{stem} wrist | Gemini 330")
        path = self.save_image(stem,photo)
        if label=="center":
            self.center_image = photo
        elif label=="side":
            path = self.save_image("03_comparison",np.hstack((self.center_image,photo)))
        if self.interactive:
            self.worker("photo",path)

    def gate(self, report):
        dump(self.directory/"02_gate.json",report)

    def exposure(self, xyz, rgb):
        # Retain the entire observed tabletop for previews, including points outside the planning crop.
        cloud = _make_cloud_from_points_colors(xyz, rgb/255.)
        self.exposures.append(cloud.voxel_down_sample(.004))

    def geometry(self, stem, title, additions, annotations):
        arrays, specs = _pack_geometries(self.scene + additions)
        np.savez_compressed(self.directory/(stem+".npz"), **arrays)
        request = self.directory/(stem+".json")
        dump(request,dict(geometries=specs, array_file=stem+".npz", frame="base_link",
                          focus=self.focus, title=title, **annotations))
        self.worker("geometry", request)

    def fused(self, fusion, plane):
        target = _make_cloud_from_points_colors(fusion.target_points_base).paint_uniform_color([1.,.67,.08])
        background = self.exposures[0]
        for cloud in self.exposures[1:]:
            background = background + cloud
        background = background.voxel_down_sample(.004)
        xyz = np.asarray(background.points)
        self.focus = np.mean(target.points, axis=0)
        points, edges = [], []
        for axis in (0,1):
            for offset in np.arange(-.4,.41,.1):
                for extent in (-.4,.4):
                    xy = self.focus[:2] + ([extent,offset] if axis==0 else [offset,extent])
                    points.append([*xy,-(xy@plane[:2]+plane[3])/plane[2]+.0005])
                edges.append([len(points)-2,len(points)-1])
        axes = get_o3d().geometry.TriangleMesh.create_coordinate_frame(size=.075)
        self.scene = [background,target,lines(points,edges,[.38,.47,.50]),axes]
        self.geometry("04_fusion","Fused wrist cloud | base_link",[],
                      dict(plane_base=plane,environment_points=len(xyz),target_points=len(target.points)))

    def candidates(self, rows):
        chosen = sorted((r for r in rows if r["retained_by_sampler_topk"]),key=lambda r:-r["genx_score"])
        shapes = [jaws(r["pose_base_tcp"],[.1,.90,.24] if r["full_path"]=="pass" else [1.,.74,.05]) for r in chosen]
        self.geometry("05_candidates","Candidates | green: full path passed | yellow: rejected",shapes,
                      dict(candidates=[{k:r[k] for k in ("candidate_id","genx_score","full_path","failure_stage")} for r in chosen]))

    def grasp_overlay(self, stem, title, observation, groups, *, plane):
        """Render measured points, candidate jaw outlines and selected solid grippers."""
        obj, env = observation.target_points_base, observation.environment_points_base
        self.focus = np.mean(obj, axis=0) if len(obj) else np.mean(env, axis=0) if len(env) else np.zeros(3)
        shapes = []
        above = env @ plane[:3] + plane[3] > .009
        for xyz, color, voxel in ((env[~above], [.31, .36, .39], .006),
                                  (env[above], [.59, .68, .72], .004),
                                  (obj, [1., .84, .52], .0025)):
            xyz = xyz[np.linalg.norm(xyz - self.focus, axis=1) < .34]
            if len(xyz):
                cloud = _make_cloud_from_points_colors(xyz).voxel_down_sample(voxel)
                shapes.append(cloud.paint_uniform_color(color))
        legend = []
        for label, color, candidates, selected in groups:
            legend.append(dict(label=label, color=color, displayed_candidates=len(candidates),
                               selected_id=selected.candidate_id if selected else None))
            dim = (.60 * np.asarray(color) + .10).tolist()
            shapes.extend(jaws(c.pose_base_tcp, dim) for c in candidates if c is not selected)
            if selected is not None:
                cad = _selected_cad(selected.pose_base_asset, color)
                shapes.append(cad)
            elif candidates:
                # Even when no candidate passed full preflight, show top-1 Revo 2 CAD so the pose is visible.
                shapes.append(_selected_cad(candidates[0].pose_base_asset, dim))
        self.geometry(stem, title, shapes, dict(legend=legend))

    def selected(self, row):
        shapes = []
        if row is not None:
            cad = _selected_cad(row["pose_base_asset"], [.15, 1., .22])
            tcp, pre = (np.array(row[k]) for k in ("pose_base_tcp","pregrasp_pose_base_tcp"))
            tip = tcp[:3,3]
            neck = tip-.014*tcp[:3,0]
            arrow = lines([pre[:3,3],tip,neck+.007*tcp[:3,1],neck-.007*tcp[:3,1]],
                          [[0,1],[1,2],[1,3]],[.02,.56,1.])
            shapes = [cad,jaws(pre,[.1,.75,1.]),arrow]
        self.geometry("06_selected","Selected grasp | cyan: pregrasp and approach" if row else "No executable grasp",
                      shapes,dict(variant_id=row["variant_id"] if row else None))


def _selected_cad(pose, color):
    from .common import REVO2_ASSETS_DIR, REVO2_COLL_MESH
    vis = REVO2_ASSETS_DIR / "x_grippers/revo2_right/vis_mesh.obj"
    path = vis if vis.is_file() else REVO2_COLL_MESH
    cad = get_o3d().io.read_triangle_mesh(str(path))
    if cad.is_empty():
        raise ValueError(f"Empty Revo2 CAD {path}")
    cad.compute_vertex_normals()
    cad.paint_uniform_color(color)
    return cad.transform(np.asarray(pose))


def main():
    action, filename, mode = sys.argv[1:]
    path = Path(filename)
    if action == "photo":
        import tkinter as tk
        from PIL import Image, ImageTk
        window = tk.Tk()
        window.title(path.stem+" | Nero wrist")
        photo = Image.open(path)
        photo.thumbnail((min(1600,window.winfo_screenwidth()-60),min(900,window.winfo_screenheight()-80)))
        display = ImageTk.PhotoImage(photo)
        tk.Label(window,image=display).pack()
        window.bind("<Escape>",lambda _:window.destroy())
        window.mainloop()
        return

    from real_nero_grasp.preview_process import _load_geometries, _draw
    request = json.loads(path.read_text())
    geometries = _load_geometries(request["geometries"], path.parent/request["array_file"])
    o3d = get_o3d()
    rendering = o3d.visualization.rendering
    renderer = rendering.OffscreenRenderer(1280,800)
    renderer.scene.set_background([.10,.13,.15,1.])
    renderer.scene.view.set_post_processing(False)
    for index,geometry in enumerate(geometries):
        material = rendering.MaterialRecord()
        if isinstance(geometry,o3d.geometry.LineSet):
            material.shader = "unlitLine"
            material.line_width = 2.4
        else:
            material.shader = "defaultUnlit"
            material.point_size = 3.
        renderer.scene.add_geometry(str(index),geometry,material)
    focus = np.asarray(request["focus"])
    legend = request.get("legend", [])
    if legend:
        focus = focus + [0., 0., .045]
        offset = [.24, -.39, .29]
    else:
        offset = [.32,-.52,.46] if path.stem=="04_fusion" else [.17,-.26,.22]
    renderer.setup_camera(48.,focus,focus+offset,[0.,0.,1.])
    _ = renderer.render_to_image()  # Warm up Filament pipeline before capture.
    image = renderer.render_to_image()
    rgb = np.array(image,copy=True)
    out = title_image(rgb,np.zeros(rgb.shape[:2],bool),request["title"])
    if legend:
        cv2.rectangle(out, (0, 42), (out.shape[1], 75), (30, 32, 32), -1)
        for index, entry in enumerate(legend):
            x = 16 + 260 * index
            bgr = tuple(round(255 * channel) for channel in reversed(entry["color"]))
            cv2.putText(out, entry["label"], (x, 65), cv2.FONT_HERSHEY_SIMPLEX, .60, bgr, 2, cv2.LINE_AA)
        cv2.putText(out, "Outlines: candidates   Solid: selected", (800, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (235, 235, 235), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path.with_suffix(".png")),out):
        raise OSError(path)
    del renderer
    if mode=="interactive":
        _draw(geometries,dict(window_name=request["title"],width=1280,height=800,point_size=3.))


if __name__=="__main__":
    main()
