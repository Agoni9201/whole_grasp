# Nero 7-DOF + Revo 2 右手

本工程只操作 MuJoCo。日常仿真、规划、渲染、pytest 使用本地资产和后端。推理通过独立 Python 子进程只读加载 GraspGen-X 发布模型。没有真机接口。

[2026-12-21 灵巧手专用 Adapter 训练、运行命令和验证范围](outputs/revo_review_20261221/README.md)

![场景、腕部 RGB 和物理抓持](outputs/revo_review_20261221/physical_overview.png)

## 运行

在项目根目录执行。指定环境已安装依赖，无需安装包或修改虚拟环境。

```bash
cd /home/yxdw/project/nero_revo2_simulation
mkdir -p .cache outputs
export MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD/.cache" CUDA_CACHE_PATH="$PWD/.cache/cuda"
P=/home/yxdw/project/grasp_simulation/.venv/bin/python
MUJOCO_GL=egl /home/yxdw/project/grasp_simulation/.venv/bin/python -m pytest -v -s tests/
"$P" scripts/render_revo2_scene.py
for family in single_clear single_side_occluded corridor_occluded clutter_multi; do
    "$P" scripts/run_revo2_grasp.py --family "$family" --scene-seed 0 --mode heuristic --preset power --output "outputs/$family.json"
done
"$P" scripts/run_revo2_grasp.py --preset pinch --output outputs/pinch.json
"$P" scripts/run_revo2_grasp.py --mode genx --family single_clear --scene-seed 0 --preset power --output outputs/genx.json
```

`heuristic` 不加载 Torch 或 CUDA 推理模型。腕部渲染需要可用的 EGL 驱动。CLI 默认生成 `outputs/trial.json`，每次调用执行一次抓取。GenX 同时写出同名 NPZ，含基座系目标点云、光学外参、候选、分数、种子和法兰变换。JSON 的 rank 从 0 开始。status 可为 completed、insufficient_visibility、no_feasible_path，物理结果单独读取 success。进程正常退出也可能抓取失败。

## 文件与复现

- `assets/agilex_nero/` 保存本地七轴网格与组合 MJCF，`assets/scenes/scene_nero_revo2_base.xml` 为可直接编译的入口。桌板半尺寸为 (0.8, 0.6, 0.025) m。world 下基座为 (0.94, 0.6, 0.745) m，偏航 π，倾斜桌面原点高度为 0.7378896396795011 m。
- `assets/fruit/`、`sim_backend/scenes.py` 沿用参考物体、质量、布局 RNG、自由关节与桌面参数。默认目标为 38 × 38 × 48 mm、24 g 的 box。默认 table 为 tilted，可显式选 horizontal。
- `sim_backend/` 包含环境、同步关节控制、连续样条、DLS IK、RGB-D 与 body ID、表面采样。相机为原始 orbbec_wrist_cam，1280 × 720，默认 clean，可选 noisy_orbbec。相机光学系通过 MuJoCo 相机右乘 Rx(π) 得到。
- `scripts/build_assets.py` 读取本地官方右手 URDF 与相邻 grasp_simulation 的原始 MJCF，重新生成组合 XML、`assets/x_grippers/revo2_right/` 包及确定性采样点云。已有本地机械臂和物体网格可直接使用。执行 `"$P" -B scripts/build_assets.py` 可重建。
- `tests/reference.json` 由 `"$P" -B scripts/reference_snapshot.py` 单独读取原工程生成。常规测试不导入原工程，按 seed 0 和 37 比较四种布局、物体自由位姿、质量、尺寸、摩擦与接触维度。更新参考快照前应确认基准确实改变。
- `sim_pipeline/physical_check.py` 仅用分割掩膜内缩一像素后的腕相机点云生成候选。几何模式由点云边界和支撑平面估计中心，按右手拇指长度从 50° 倾斜起尝试多组角度和横向偏移，采用垂直接近。GenX 模式按原生评分降序尝试，使用配置中的张开手型，不回退到几何模式。两种模式都在独立 MjData 中进行 IK 和离散碰撞检查，使用仿真场景几何与真值分割。离散检查不能保证连续运动及闭合阶段完全无碰撞。

## 坐标与控制

使用米、弧度和列向量。T_A_B 将 B 系坐标转换到 A 系。H 表示 right_hand_base_link，G 表示 GenX canonical。安装座是仿真假设，沿用原工具安装位置，未做实物标定。H 的 +Z 指向四指伸展方向，+X 为四指向拇指屈曲方向。G 与 H 同向，原点移至抓握区中心线。以下变换由资产生成脚本和 MJCF site 共同定义。

```text
R_link7_H = [[0,0,1],[1,0,0],[0,1,0]]
p_link7_H = [0.038, 0, -0.0235]
T_H_G = Trans(0.058, 0.004, 0)
T_link7_genx = T_link7_H @ T_H_G
              = [[0,0,1, 0.038 ], [1,0,0, 0.058 ],
                 [0,1,0,-0.0195], [0,0,0, 1     ]]
T_G_tcp = [[0,0,-1,0],[0,1,0,0],[1,0,0,0.090],[0,0,0,1]]
T_link7_tcp = T_link7_genx @ T_G_tcp
T_base_link7 = T_base_genx @ inv(T_link7_genx)
T_base_tcp = T_base_link7 @ T_link7_tcp
```

默认 revo2_tcp 沿 GenX 的 +Z 轴偏移 90 mm，TCP 的 +X 为接近方向。set_tcp_offset 更新法兰到 TCP 的位姿，保留固定的 GenX 变换。IK 支持 link7、tcp、genx。指尖 site 为 right_{thumb,index,middle,ring,pinky}_tip。测试独立展开导出的 URDF，在开闭两端逐连杆核对 MJCF 位姿。

六维控制顺序为拇指掌骨、拇指近节、食指、中指、无名指、小指近节。拇指远节联动系数 1，其他四指为 1.155。MJCF 使用原始惯量、关节范围和 STL 凸包，关闭手内部碰撞，保留手对环境接触。重力补偿、关节阻尼、执行器增益、摩擦和安装座是仿真参数。power 和 pinch 采用受限闭合角，分别用于包握与以拇指、食指和中指为主的捏握。

## GraspGen-X E0

`sim_pipeline/genx_bridge.py` 将基座点云转换为以点云均值为原点、轴向同光学系的输入。当前入口使用 `sim_pipeline/gpu_worker.py`，核验上游发布权重并加载 Revo 2 开手和中间手型扫掠体。仿真 E0 无 Adapter。默认配置为 `graspgenx`，训练与实验选项见上方专用说明。

## 验收与实验边界

P0 通过位置执行器完成预抓、接近、闭合、沿基座 +Z 指令抬升 80 mm、保持 1 s、松开。目标全程是自由刚体，无焊接或物体位姿重置。拇指与另一指或手掌各自对同一目标的法向力须超过 0.01 N。保持期每 2 ms 检查实际抬升至少 75 mm、持续多指接触、无外部支撑及臂误差不超过 0.5°。测试另要求终点抬升为 80 ± 3 mm，释放后重新接触桌板且回落高度误差小于 2 mm。

以下为旧版历史记录，当前复核见上方专用说明。旧版 seed 0 的几何 power 在四类布局均通过，single_clear 的 pinch 也通过。详见 `outputs/pytest.log` 和各场景 JSON。CUDA E0 在 single_clear 上返回 128 个候选，所选 rank 1 未形成拇指接触，抓取失败。见 `outputs/genx.json`、`outputs/genx.npz`、`outputs/genx_run.log`。较早的 `outputs/e0_seed0.npz` 和 `outputs/genx.log` 为掩膜内缩前的推理冒烟记录。单种子验收用于验证接口和物理流程，无法据此估计零样本成功率。
