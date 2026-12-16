"""Plot the selected proxy-feasible approach for each recorded scene and method."""
from pathlib import Path
import csv
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

here=Path(__file__).resolve().parent
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
cols=['B0','B2_05','B2_1','B1','full_05','Ours_05','full_1','Ours_1']
headers=['B0','B2\n0.5','B2\n1.0','B1','旧版\n0.5','新版\n0.5','旧版\n1.0','新版\n1.0']
with (here/'per_scene.csv').open() as f:
    values={(row['capture'],row['arm']):row for row in csv.DictReader(f)}
scenes=sorted(set(s for s,_ in values))
names={'banana':'香蕉','bell pepper':'甜椒','bottle':'瓶子','box':'盒子','carrot':'胡萝卜','cucumber':'黄瓜',
       'eggplant':'茄子','potato':'土豆','radish':'萝卜','red cube':'红方块','stick':'细棒','tissue':'纸巾','tomato':'番茄'}
nums=Counter()
fig, axes = plt.subplots(1,2,figsize=(14.8,9.0),dpi=150)
fig.subplots_adjust(top=.81,bottom=.11,left=.087,right=.98,wspace=.175)
navy='#142d43'
fig.text(.035,.953,'同一批实拍点云下，哪些抓姿需要大幅转动关节？',fontproperties=font,fontsize=20,color=navy)
fig.text(.035,.91,'19 个场景  /  每组 40 个入选候选  /  按模型分数选择首个通过桌面和两次逆解的抓姿  /  数值为角度（°）',fontproperties=font,fontsize=11,color='#475d6e')
for ax,key,title in zip(axes,['j7','max_joint'],['J7 累计转角','七轴中累计转角最大的关节']):
    ax.set_xlim(0,8)
    ax.set_ylim(20,0)
    ax.axis('off')
    ax.text(0,-1.31,title,fontproperties=font,fontsize=14,color=navy)
    for x,h in enumerate(headers):
        ax.text(x+.5,-.64,h,ha='center',va='center',fontproperties=font,fontsize=10,color=navy)
    for y,scene in enumerate(scenes):
        obj=scene.split('_')[0]
        nums[key,obj]+=1
        label=names[obj]+(' '+str(nums[key,obj]) if sum(s.split('_')[0]==obj for s in scenes)>1 else '')
        ax.text(-.11,y+.5,label,ha='right',va='center',fontproperties=font,fontsize=10,color=navy)
        for x,a in enumerate(cols):
            s=values[scene,a][key]
            v=float(s) if s else None
            bg=('#ebedf0' if v is None else '#c24e39' if v>90 else '#efc590' if v>60 else '#d8efe9')
            ax.add_patch(Rectangle((x+.012,y+.015),.976,.97,facecolor=bg,edgecolor='none'))
            ax.text(x+.5,y+.5,'—' if v is None else f'{v:.1f}',ha='center',va='center',fontsize=9,
                    color='white' if v is not None and v>90 else navy)
    for x in (1,3,4,6):
        ax.axvline(x,linewidth=2.4,color='white')
    ax.text(-.1,19.55,'>90°',ha='right',va='center',fontsize=10,color=navy)
    for x,a in enumerate(cols):
        v=[float(values[s,a][key]) for s in scenes if values[s,a][key]]
        ax.text(x+.5,19.55,f'{sum(t>90 for t in v)}/{len(v)}',ha='center',va='center',fontsize=10,fontweight='bold',color=navy)
fig.text(.035,.063,'绿色 ≤60°，橙色 60° 至 90°，红色 >90°，横线表示未找到通过候选。色带仅用于描述。旧版与新版均指 Ours，数字为残差强度。',fontproperties=font,fontsize=10,color='#475d6e')
fig.text(.035,.029,'累计转角按起点到预抓、预抓到抓取两段绝对差求和。固定扩散种子 42，采用离线 URDF 逆解，未检查完整路径，不能作为实机执行结果。',fontproperties=font,fontsize=10,color='#475d6e')
fig.savefig(here/'joint_motion.png',dpi=150)
