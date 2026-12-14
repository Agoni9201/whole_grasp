#!/usr/bin/env python3
"""Build an offline browser comparison from --record-pointcloud-stages data."""
import argparse
import base64
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import open3d as o3d
from plotly.offline import get_plotlyjs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cameras.depth_fusion import median_valid_depth_frames
from real_nero_grasp.depth_processing import depth_to_xyz_image


def cloud_payload(label, xyz, rgb, limit, stride=1):
    points = xyz.reshape(-1, 3)
    colors = rgb.reshape(-1, 3)
    valid = np.isfinite(points).all(axis=1)
    measured = points[valid]
    if stride > 1:
        grid = np.zeros(xyz.shape[:2], dtype=bool)
        grid[::stride, ::stride] = True
        valid &= grid.ravel()
    selected = np.flatnonzero(valid)
    if len(selected) > limit:
        selected = selected[np.linspace(0, len(selected) - 1, limit, dtype=int)]
    records = np.empty(len(selected), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    records["xyz"] = points[selected]
    records["rgb"] = colors[selected]
    extent = np.stack((measured.min(0), measured.max(0)), axis=1).tolist() if len(measured) else None
    return dict(label=label, count=len(measured), shown=len(records), bounds=extent,
                data=base64.b64encode(records.tobytes()).decode("ascii"))


def view_payload(path, limit):
    meta = json.loads((path / "view.json").read_text())
    rgb_path = path / "color.png"
    rgb_image = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
    intrinsics = SimpleNamespace(**meta["intrinsics"])
    depth = np.load(path / "depth_m.npy", allow_pickle=False)
    depths = {"深度支持检查后 · 夹爪过滤前": depth}
    support_image = None
    raw_frames = path / "depth_raw_frames.npz"
    if raw_frames.is_file():
        with np.load(raw_frames, allow_pickle=False) as raw:
            window = raw["depth_m"]
        union_depth, counts = median_valid_depth_frames(window)
        depths = {"全部相机实测 · 原始帧并集": union_depth, **depths}
        overlay = rgb_image.copy()
        missing = counts == 0
        overlay[missing] = (.42 * overlay[missing] + .58 * np.array([255, 93, 35])).astype(np.uint8)
        ok, data = cv2.imencode(".jpg", overlay)
        if ok:
            support_image = "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
    after = path / "after_gripper.npz"
    if after.is_file():
        with np.load(after, allow_pickle=False) as data:
            valid = np.unpackbits(data["valid"], count=depth.size).astype(bool).reshape(depth.shape)
            filtered = np.full(depth.shape, np.nan, dtype=np.float32)
            filtered[valid] = data["depth_m"]
        depths["夹爪遮罩及边缘处理后"] = filtered
    stages = []
    stride = max(1, int(np.ceil(np.sqrt(depth.size / limit))))
    for label, values in depths.items():
        xyz = depth_to_xyz_image(values, intrinsics)
        z = xyz[..., 2]
        xyz[(z <= meta["min_depth"]) | (z >= meta["max_depth"])] = np.nan
        stages.append(cloud_payload(label, xyz, rgb, limit, stride))
    return dict(label=f"{meta['label']} · {path.name}", stages=stages,
                rgb="data:image/png;base64," + base64.b64encode(rgb_path.read_bytes()).decode("ascii"),
                support=support_image,
                note=("夹爪遮罩阶段未通过，保留原始 RGB-D。" if not meta["camera_mask_completed"] else
                      "相机坐标。点数与范围按全量计算，图中抽样显示。"))


def fusion_payload(path, limit):
    metadata = json.loads((path / "fusion.json").read_text())
    labels = {
        "before_fusion_filters": "融合后 · 末级过滤前",
        "after_environment_denoise": "融合场景 · 去噪后",
        "final_scene": "融合场景 · 最终裁剪后",
        "planning_environment": "供后续规划的环境输入 · 目标另列",
    }
    stages = []
    for key, info in metadata["clouds"].items():
        cloud = o3d.io.read_point_cloud(str(path / info["file"]))
        xyz = np.asarray(cloud.points)
        if len(xyz) != info["points"]:
            raise ValueError(f"点数与归档不符：{path / info['file']}")
        rgb = (np.rint(np.asarray(cloud.colors) * 255).astype(np.uint8)
               if cloud.has_colors() else np.full(xyz.shape, (87, 159, 170), dtype=np.uint8))
        stages.append(cloud_payload(labels[key], xyz, rgb, limit))
    names = "、".join(metadata["used_views"])
    return dict(label=f"融合对照 · {path.name}", stages=stages, default=2,
                note=f"视角：{names}。同一 camera0 坐标。末级过滤前的融合点云已通过逐视角过滤和适用的桌面裁剪。")


def registered_payload(path, limit):
    """Show post-registration inputs and removed source returns in one frame."""
    stages = []
    with np.load(path / "registered_scene.npz", allow_pickle=False) as data:
        transform = data["T_base_camera"].copy()
        for key, label in (("scene", "配准后 · 净化场景"),
                           ("environment", "配准后 · 净化环境输入（目标另列）")):
            points, colors = data[key + "_points"], data[key + "_colors"]
            rgb = (np.clip(np.rint(colors * 255), 0, 255).astype(np.uint8)
                   if len(colors) else np.full(points.shape, (87, 159, 170), dtype=np.uint8))
            stages.append(cloud_payload(label, points, rgb, limit))
    removed_file = path / "gripper_fringe_removed.npz"
    if removed_file.is_file():
        with np.load(removed_file, allow_pickle=False) as data:
            points = np.vstack([data[key] for key in data.files]) if data.files else np.empty((0, 3))
        camera = (points - transform[:3, 3]) @ transform[:3, :3]
        stages.append(cloud_payload("夹爪邻域 · 已剔除的各视角观测点", camera,
                                    np.full(camera.shape, (235, 65, 40), dtype=np.uint8), limit))
    return dict(label=f"夹爪邻域净化 · {path.name}", stages=stages, default=1,
                note="各面板使用同一配准后虚拟 camera0 坐标。剔除点按原视角分别计数，可能重复；环境输入后续仍会经过规划器过滤。")


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>RGB 与点云过滤对照</title>
<style>
  :root{color-scheme:light dark}body{font:15px/1.5 system-ui,sans-serif;margin:20px auto;max-width:1400px;padding:0 14px}
  h1{margin:0 0 12px;font-size:25px}p{margin:8px 0}select{font:inherit;max-width:100%;padding:4px}
  .pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-top:12px}
  .cloud{height:clamp(320px,50vh,550px)}img{display:block;width:100%}figure{margin:0}figcaption{font-weight:500}
  [hidden]{display:none!important}@media(max-width:720px){.pair{grid-template-columns:1fr}}
</style>
<h1>RGB 与点云过滤对照</h1>
<label>记录 <select id="group"></select></label><p id="note"></p>
<div class="pair" id="images" hidden>
  <figure><figcaption>原始 RGB</figcaption><img id="rgb" alt="原始 RGB 图"></figure>
  <figure id="support-panel"><figcaption>蓝色区域在原始窗口内始终无有效回波</figcaption><img id="support" alt="RGB 与未测到深度的区域"></figure>
</div>
<div class="pair">
  <section><label>左图 <select id="left-stage"></select></label><p id="left-count"></p><div class="cloud" id="left"></div></section>
  <section><label>右图 <select id="right-stage"></select></label><p id="right-count"></p><div class="cloud" id="right"></div></section>
</div>
<script>__PLOTLY__</script>
<script type="application/json" id="data">__DATA__</script>
<script>
const groups = JSON.parse(document.getElementById('data').textContent);
const byId = id => document.getElementById(id);
const groupSelect = byId('group');
const sides = ['left', 'right'];
const initialCamera = {eye:{x:0,y:0,z:-2.2},up:{x:0,y:-1,z:0}};
let camera = initialCamera, synchronizing = false, rendering = false;
groups.forEach((group,i) => groupSelect.add(new Option(group.label,i)));

function unpack(stage) {
  if (stage.trace) return stage.trace;
  const bytes = Uint8Array.from(atob(stage.data), c => c.charCodeAt(0));
  const data = new DataView(bytes.buffer);
  const axes = [[],[],[]], colors = [];
  for (let start=0; start<data.byteLength; start+=15) {
    axes.forEach((axis,i) => axis.push(data.getFloat32(start+4*i,true)));
    colors.push('rgb('+bytes.slice(start+12,start+15).join(',')+')');
  }
  stage.trace = {type:'scatter3d',mode:'markers',x:axes[0],y:axes[1],z:axes[2],
                 marker:{size:2.25,color:colors},hoverinfo:'skip'};
  return stage.trace;
}

async function redraw() {
  const group = groups[Number(groupSelect.value)];
  const limits = group.stages.filter(stage => stage.bounds).map(stage => stage.bounds);
  const axis = (name,i) => {
    if (!limits.length) return {title:name+' (m)'};
    const low = Math.min(...limits.map(r => r[i][0]));
    const high = Math.max(...limits.map(r => r[i][1]));
    const pad = Math.max(.002,(high-low)*.02);
    return {title:name+' (m)',range:[low-pad,high+pad]};
  };
  rendering = true;
  try {
    await Promise.all(sides.map(async side => {
      const stage = group.stages[Number(byId(side+'-stage').value)];
      byId(side+'-count').textContent = stage.count.toLocaleString()+' 点 · 显示 '+stage.shown.toLocaleString()+' 点';
      await Plotly.react(byId(side),[unpack(stage)],{margin:{l:0,r:0,t:0,b:0},
        scene:{xaxis:axis('X',0),yaxis:axis('Y',1),zaxis:axis('Z',2),aspectmode:'data',camera}},
        {responsive:true,displaylogo:false});
    }));
  } finally { rendering = false; }
}

async function showGroup() {
  const group = groups[Number(groupSelect.value)];
  camera = initialCamera;
  byId('note').textContent = group.note;
  byId('images').hidden = !group.rgb;
  if (group.rgb) byId('rgb').src = group.rgb;
  byId('support-panel').hidden = !group.support;
  if (group.support) byId('support').src = group.support;
  sides.forEach((side,index) => {
    const select = byId(side+'-stage');
    select.replaceChildren(...group.stages.map((stage,i)=>new Option(stage.label,i)));
    select.value = index===0 ? 0 : (group.default ?? group.stages.length-1);
  });
  await redraw();
}

groupSelect.addEventListener('change',showGroup);
sides.forEach(side => byId(side+'-stage').addEventListener('change',redraw));
showGroup().then(() => {
  sides.forEach((side,index) => byId(side).on('plotly_relayout', event => {
    if (rendering || synchronizing || !event['scene.camera']) return;
    camera = event['scene.camera'];
    synchronizing = true;
    Plotly.relayout(byId(sides[1-index]),{'scene.camera':camera}).finally(() => {synchronizing=false;});
  }));
});
</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Experiment run directory or pointcloud_diagnostics directory")
    parser.add_argument("--max-display-points", type=int, default=20000)
    args = parser.parse_args()
    if args.max_display_points < 1:
        parser.error("--max-display-points must be positive")
    root = args.run_dir
    if root.name != "pointcloud_diagnostics":
        root /= "pointcloud_diagnostics"
    groups = [view_payload(p.parent, args.max_display_points) for p in sorted(root.glob("views/*/view.json"))
              if (p.parent / "depth_m.npy").is_file() and (p.parent / "color.png").is_file()]
    groups += [fusion_payload(p.parent, args.max_display_points) for p in sorted(root.glob("fusion/*/fusion.json"))]
    groups += [registered_payload(p.parent, args.max_display_points)
               for p in sorted(root.glob("fusion_registered/*/registered_scene.npz"))]
    if not groups:
        parser.error(f"no recorded RGB-D or fusion stages in {root}")
    output = root / "pointcloud-comparison.html"
    data = json.dumps(groups, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    output.write_text(PAGE.replace("__PLOTLY__", get_plotlyjs()).replace("__DATA__", data), encoding="utf-8")
    print(output.resolve())


if __name__ == "__main__":
    main()
