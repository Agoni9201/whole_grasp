"""Inspect archived per-view target clouds and actual downstream inputs; no hardware."""
import base64
import cv2
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/whole-grasp-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plotly.offline import get_plotlyjs
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from real_nero_grasp.visualization import get_o3d
o3d = get_o3d()

def load(path):
    cloud = o3d.io.read_point_cloud(str(path))
    return np.asarray(cloud.points).copy(), np.asarray(cloud.colors).copy()

labels = {"center": "中心视角", "side1": "侧视 1", "side2": "侧视 2"}
clouds = {label: load(ROOT / label / "target_base_registered.ply") for label in labels}
clouds["fused"] = load(ROOT / "active_fused_target_base.ply")
clouds["focused"] = load(ROOT / "genx_input_base_focused.ply")
top = clouds["center"][0]
top = top[top[:, 2] > .065]
origin = np.r_[np.median(top[:, :2], axis=0), 0.]
_, axes = np.linalg.eigh(np.cov(top[:, :2], rowvar=False))
long_axis = axes[:, -1]
if long_axis[0] < 0: long_axis *= -1
frame = np.array([[long_axis[0], -long_axis[1], 0.],
                  [long_axis[1], long_axis[0], 0.], [0., 0., 1.]])
def local(points): return (points - origin) @ frame * 1000.
all_points = np.vstack([local(points) for points, _ in clouds.values()])
limits = np.stack((all_points.min(0)-5, all_points.max(0)+5))
summary = dict(run_id="2026-12-06_11-05-25_487699_p54460", exact_archived_clouds=True,
               side_view_registration_keep=[True, True], views={},
               lower_surface_proxy="base Z < 65 mm is a height-band diagnostic, not a surface classification")
for label, (points, _) in clouds.items():
    summary["views"][label] = dict(points=len(points), below_65mm=int((points[:, 2] < .065).sum()),
                                  below_40mm=int((points[:, 2] < .04).sum()),
                                  bounds_base_m=np.stack((points.min(0), points.max(0))).tolist())

# Exact point retention between the full and focused inputs.
full = clouds["fused"][0]
distance = cKDTree(clouds["focused"][0]).query(full)[0]
dropped = distance > 1e-6
summary["focus"] = dict(input_points=len(full), retained_points=len(clouds["focused"][0]),
    removed_points=int(dropped.sum()), removed_below_65mm=int((dropped & (full[:,2] < .065)).sum()),
    mode="elongated longitudinal 15%..85%; trims both ends, not a lower-height crop")
summary["logged_invalid_depth_inside_mask"] = dict(center=7402, side1=480, side2=6287)
summary["manual_side_patch_screening"] = {}
for label, polygon in {
    "side1": [[513,151],[540,115],[622,486],[604,475]],
    "side2": [[538,205],[553,245],[615,529],[598,506]],
}.items():
    mask = cv2.imread(str(ROOT/label/'selected_target_mask.png'), 0) > 0
    selected = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(selected, [np.asarray(polygon, np.int32)], 1)
    patch = selected > 0
    depth = np.load(ROOT/label/'depth_m.npy')
    summary["manual_side_patch_screening"][label] = dict(
        caveat="manually selected visible side-face patch, not a complete surface mask",
        polygon_pixels=polygon, pixels=int(patch.sum()),
        target_mask_fraction=float(mask[patch].mean()),
        valid_depth_fraction=float((np.isfinite(depth[patch]) & (depth[patch] > .05)).mean()))

records = []
for label in labels:
    for filename, kind in (("target_base.ply", "配准前"), ("target_base_registered.ply", "配准后")):
        points, colors = load(ROOT / label / filename)
        records.append(dict(label=labels[label]+" · "+kind, xyz=local(points).round(3).tolist(),
                            rgb=np.rint(colors*255).astype(int).tolist(), source=label))
for label, title in (("fused", "三视角最终融合 · 4757 点"), ("focused", "实际 GenX 聚焦输入 · 3329 点")):
    points, colors = clouds[label]
    records.append(dict(label=title, xyz=local(points).round(3).tolist(),
                        rgb=np.rint(colors*255).astype(int).tolist(), source=label))

def data_image(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()

images = "".join('<figure><figcaption>'+labels[label]+
    '</figcaption><img alt="原始目标掩码" src="'+data_image(ROOT/label/"selected_target_overlay.png")+'"></figure>'
    for label in labels)
page = '''<!doctype html><html lang="zh-CN"><meta charset="UTF-8">
<title>box 各视角目标点云对照</title>
<style>body{font:15px/1.6 system-ui,sans-serif;margin:20px;background:#f4f6fa;color:#1d2735}
h1{font-size:23px}select,button{font:inherit;padding:6px}figure{margin:0}img{width:100%}
.images{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.panels{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.cloud{height:600px;background:#111827}figcaption{font-weight:600}#stats{white-space:pre-wrap}
@media(max-width:800px){.images,.panels{grid-template-columns:1fr}}</style>
<h1>box · 11:05:25 · 各侧视目标点云与最终输入</h1>
<p>全部来自本轮归档，无重新识别、补点或重建。三个视角均通过融合。下方点云使用统一物体局部坐标（毫米），Z 为基座高度。拖动旋转，滚轮缩放，两侧视角同步。</p>
<div class="images">__IMAGES__</div>
<p><label>颜色 <select id="color"><option value="rgb">相机原始 RGB</option><option value="height">高度</option></select></label>
<button id="sides">对比两侧视角</button> <button id="pipeline">对比融合和 GenX 输入</button></p>
<div class="panels"><section><select id="left"></select><div id="plot-left" class="cloud"></div></section>
<section><select id="right"></select><div id="plot-right" class="cloud"></div></section></div>
<p id="stats"></p><p>侧视 1 的绿色掩码漏掉了大片可见白色侧面；侧视 2 日志记录目标掩码内 6287 个无效深度像素。完整融合仍含侧面点；之后 elongated 聚焦裁剪保留纵向 15%–85%，从 4757 点减至 3329 点，其中 Z&lt;65 mm 的点从 1219 减至 718。高度分段仅用于查看，不能直接等同于侧面分类。</p>
<script>__PLOTLY__</script><script>
const records=__DATA__, limits=__LIMITS__;
let camera={eye:{x:1.4,y:-2.0,z:1.2}}, syncing=false;
function trace(r){let p=r.xyz;return {type:'scatter3d',mode:'markers',x:p.map(a=>a[0]),y:p.map(a=>a[1]),z:p.map(a=>a[2]),
 marker:{size:2,opacity:.9,color:document.getElementById('color').value==='rgb'?r.rgb.map(c=>'rgb('+c.join(',')+')'):p.map(a=>a[2]),colorscale:'Turbo',cmin:limits[0][2],cmax:limits[1][2]},name:r.label,hovertemplate:'长轴 %{x:.1f} mm<br>短轴 %{y:.1f} mm<br>Z %{z:.1f} mm<extra></extra>'}}
function layout(){return {margin:{l:0,r:0,t:0,b:0},paper_bgcolor:'#111827',font:{color:'#e5e7eb'},scene:{camera,
 aspectmode:'data',xaxis:{title:'长轴 (mm)',range:[limits[0][0],limits[1][0]],gridcolor:'#334155'},
 yaxis:{title:'短轴 (mm)',range:[limits[0][1],limits[1][1]],gridcolor:'#334155'},
 zaxis:{title:'基座 Z (mm)',range:[limits[0][2],limits[1][2]],gridcolor:'#334155'}}}}
function update(){for(let key of ['left','right']){let r=records[Number(document.getElementById(key).value)];Plotly.react('plot-'+key,[trace(r)],layout(),{responsive:true,displaylogo:false});}
document.getElementById('stats').textContent=['left','right'].map(key=>{let r=records[Number(document.getElementById(key).value)];return r.label+'：'+r.xyz.length+' 点'}).join('；');}
for(let key of ['left','right']){let s=document.getElementById(key);records.forEach((r,i)=>s.add(new Option(r.label,i)));s.onchange=update;}
document.getElementById('left').value=3;document.getElementById('right').value=5;
document.getElementById('color').onchange=update;
document.getElementById('sides').onclick=()=>{document.getElementById('left').value=3;document.getElementById('right').value=5;update()};
document.getElementById('pipeline').onclick=()=>{document.getElementById('left').value=6;document.getElementById('right').value=7;update()};
update();for(let key of ['left','right']){document.getElementById('plot-'+key).on('plotly_relayout',ev=>{if(syncing||!ev['scene.camera'])return;camera=ev['scene.camera'];syncing=true;Promise.all(['left','right'].map(k=>Plotly.relayout('plot-'+k,{'scene.camera':camera}))).finally(()=>syncing=false);});}
</script></html>'''
page = page.replace('__IMAGES__', images).replace('__PLOTLY__',get_plotlyjs())
page = page.replace('__DATA__',json.dumps(records,separators=(',',':')).replace('<','\\u003c')).replace('__LIMITS__',json.dumps(limits.tolist()))
(ROOT/'comparison.html').write_text(page)

fig=plt.figure(figsize=(15,11))
for col,label in enumerate(labels):
    ax=fig.add_subplot(3,3,col+1)
    ax.imshow(plt.imread(ROOT/label/'selected_target_overlay.png'))
    meta=json.loads((ROOT/label/'metadata.json').read_text())
    x1,y1,x2,y2=meta['instance']['xyxy'];pad=70
    ax.set_xlim(x1-pad,x2+pad);ax.set_ylim(y2+pad,y1-pad);ax.axis('off')
    ax.set_title(label+' | selected mask',fontsize=12)
    p,c=clouds[label];q=local(p)
    ax=fig.add_subplot(3,3,col+4,projection='3d')
    ax.scatter(q[:,0],q[:,1],q[:,2],c=c,s=1)
    ax.set_xlim(*limits[:,0]);ax.set_ylim(*limits[:,1]);ax.set_zlim(*limits[:,2]);ax.view_init(15,-65)
    ax.set_box_aspect(np.ptp(all_points,axis=0));ax.set_xlabel('Long axis (mm)');ax.set_ylabel('Width (mm)');ax.set_zlabel('Base Z (mm)')
    ax.set_title(f'{label} | {len(p)} target points')
    ax=fig.add_subplot(3,3,col+7)
    ax.scatter(q[:,1],q[:,2],c=q[:,2],cmap='turbo',s=1,vmin=limits[0,2],vmax=limits[1,2])
    ax.set_xlim(*limits[:,1]);ax.set_ylim(*limits[:,2]);ax.set_xlabel('Width (mm)');ax.set_ylabel('Base Z (mm)')
    ax.grid(alpha=.2);ax.set_title(f'Height profile | Z<65mm: {(p[:,2]<.065).sum()} points')
fig.suptitle('Exact archived target masks / registered clouds / height profiles | box 11:05:25',fontsize=15)
fig.tight_layout();fig.savefig(ROOT/'views_overview.png',dpi=150);plt.close(fig)

fig=plt.figure(figsize=(14,5))
for i,(label,title) in enumerate((('fused','Final fusion'),('focused','Actual GenX input'))):
    p,c=clouds[label];q=local(p)
    ax=fig.add_subplot(1,2,i+1,projection='3d')
    ax.scatter(q[:,0],q[:,1],q[:,2],c=q[:,2],cmap='turbo',s=2,vmin=limits[0,2],vmax=limits[1,2])
    ax.set_xlim(*limits[:,0]);ax.set_ylim(*limits[:,1]);ax.set_zlim(*limits[:,2]);ax.view_init(15,-65)
    ax.set_box_aspect(np.ptp(all_points,axis=0));ax.set_xlabel('Long axis (mm)');ax.set_ylabel('Width (mm)');ax.set_zlabel('Base Z (mm)')
    ax.set_title(f'{title} | {len(p)} points | Z<65mm: {(p[:,2]<.065).sum()}')
fig.tight_layout();fig.savefig(ROOT/'fusion_vs_genx.png',dpi=160);plt.close(fig)
(ROOT/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(summary,ensure_ascii=False))
print(ROOT/'comparison.html')
