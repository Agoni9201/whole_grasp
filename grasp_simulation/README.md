# Nero 7-DOF 腕部 RGB-D 仿真

桌面全阶段交互演示、截图导出和实测布局覆盖见 [COMMANDS.md](COMMANDS.md#全阶段交互演示)。

基础场景入口为 `manipulator_grasp/assets/scenes/scene_nero_base.xml`。算法与标定来源为同级的 `../whole_grasp_latest`，对齐提交为 `de0a511`。从本目录运行完整验收可复现相机、运动学、遮挡与真实物理抬升指标。

```bash
.venv/bin/python -m pytest -q -s
```

## 坐标与投影

- 记 `T_A_B` 为把 B 系坐标映到 A 系的齐次变换。SDK 反馈法兰对应 URDF 的 `link7` 和 MJCF 的 `nero_link7`，局部变换为单位阵。`nero_gripper_flange` 是其固定子件，安装偏移为 `xyz=(0.032, 0, -0.0235) m`、`rpy=(-1.5708, 0, -1.5708) rad`。
- `T_base_optical = T_base_link7(q) @ T_flange_camera`。外参取自 `../whole_grasp_latest/config/2026-11-26_11-11-14_calibration.json` 顶层 PARK 解。MJCF 的 `orbbec_wrist_cam` 在光学位姿右侧复合绕 X 轴的 180° 旋转，保留同一光心。
- 相机使用 `pipeline_orbbec.yaml` 指定的序列号 CP0F4630000K 的彩色内参。1280×720 下，`fx=691.7088623`、`fy=691.9697266`、`cx=642.1622314`、`cy=366.2967224` 像素。有效垂直视场为 54.97177°。场景输出与彩色光心对齐的理想针孔 RGB 和米制轴向深度。硬件配置的原生深度流为 1280×800。
- `nero_base` 在世界系的位置为 `(0.94, 0.6, 0.745) m`，偏航为 π。桌面上表面遵循 `pipeline_orbbec.yaml` 的基座系接触标定平面。基座系 `x=y=0` 处的桌面高度为 `−0.00711036 m`，对应世界高度 `0.73788964 m`。仿真桌板尺寸取 1.6 × 1.2 × 0.05 m。

## 仿真硬件代理

```python
from sim_backend import NeroIK, SimNeroGraspArm, SimSceneManager, SimWristCamera

env = SimSceneManager().build("single_clear", scene_seed=0, table="tilted")
env.advance(1.0)
arm, ik = SimNeroGraspArm(env), NeroIK(env)
with SimWristCamera(env, mode="clean") as camera:
    frame = camera.read()
    mask = frame.seg_body_ids == env.model.body("target").id
    target_points = camera.deproject_points_base(frame.depth_m, mask)
```

- `NeroSimEnv()` 加载空桌基础场景。`T_world_base`、`T_base_world` 和 `table_plane_base` 为数组；`T_base_link7(q)`、`T_base_tcp(q)` 和 `T_base_camera_optical(q)` 省略关节角时读取当前反馈，传入关节角时使用独立的运动学状态。
- `NeroIK(env).solve(target, q_current=None, frame="tcp")` 接收基座系 4×4 矩阵或 SDK 米制 xyz、弧度 xyz 欧拉角。支持 `link7` 和 `tcp`，返回七轴弧度或抛出 `UnreachablePose`。默认使用 MuJoCo 体雅可比 DLS，从当前、零位、插值、外推以及八个可复现的全局种子求解，并按加权关节位移选解。环境已有兼容的 `trac_ik.TracIK` 时可显式选用 `backend="trac_ik"`。
- `SimNeroGraspArm` 提供 SDK 的 `move_j` 与六维 flange/TCP 读数。`move_joints`、`move_joint_waypoints` 通过连续限速限加速度曲线和位置执行器推进仿真。`set_tcp_offset` 同步更新 FK、IK 和 MJCF 的 TCP site。`open_gripper(width, force)`、`close_gripper(width, force)` 按总开口米数和执行器限力 N 工作。`get_gripper_feedback()` 返回实测总开口、执行器力和双指接触同一自由物体的状态。代理默认夹持限力为 0.50 N，闭环使用真机启动脚本的 0.75 N。宽度等于主动滑块位移的两倍，夹持力按总开口的共轭力换算。
- `SimWristCamera.read()` 在同一仿真时刻采样 RGB、轴向深度、相机矩阵、光学位姿和 body ID 图。无几何体的像素 ID 为 −1，无效深度为 0。真机调用侧可读取 `bgr`、`intr`、`K`、`D`、`raw_depth_m`、序号与时间戳。反投影默认使用最近一次曝光的位姿，处理旧帧时传入 `T_base_camera=frame.T_base_camera`。
- `noisy_orbbec` 是用于鲁棒性实验的合成噪声模型。以米为单位，标准差为 `0.0005 + 0.0015 z²`。3×3 邻域的深度跨度超过 15 mm 时，以 0.60 概率丢弃该像素。固定 `noise_seed` 可重放噪声序列；可选 `extrinsic_perturbation` 在光心局部坐标系右乘到报告位姿，渲染视点与真值分割保持物理位姿。
- `get_body_surface_points_base(name, n_points=2048)` 按表面积从已编译的网格三角形或解析几何体采样，返回完整物体表面含背面。`check_two_finger_contact` 读取已求解的正法向接触力。`check_lift_hold_success` 在整个保持时间内逐步检查目标自由刚体的基座系高度、两指接触及其他支撑；失去条件即返回 False。

## 场景与物理协议

`SimSceneManager.build(family, scene_seed, table=..., q_init=...)` 返回独立的模型和物理状态。目标名为 `target`，全部可动物体名见 `env.object_names`。`tilted` 使用接触标定平面，`horizontal` 使用基座系 z = −5 mm。布局以桌面为参考，随机平移各轴 ±12 mm、偏航 ±0.06 rad；更换初始关节角不改变布局随机序列。所有物体具有自由关节，由形状和质量计算惯量。场景质量与摩擦为仿真协议参数。

| 场景 | 布局与质量 |
|---|---|
| single_clear | 单个 38 × 38 × 48 mm、24 g 的目标盒。 |
| single_side_occluded | 220 g 瓶子，直径 42 mm、高 218–226 mm。目标侧向间隔 17.5–20.5 mm，面对长物体时靠近其一端。 |
| corridor_occluded | 两个 104 × 36 × 115 mm 的直立纸盒，各 85 g，距目标两侧各 19–24 mm。 |
| clutter_multi | 3–5 个自由物体。35 g 的苹果 STL 按 0.00065 m/网格单位缩放，叠在 80 g 底块上。按种子增加 60 g 圆柱和 40 g 方块。苹果表面真值使用原网格，接触使用 MuJoCo 凸包。 |

求解步长为 2 ms，使用 Newton、elliptic、20 次 noslip 迭代、256 MiB 内存与多点凸体碰撞。自由物体使用六维接触，滑动、扭转、滚动摩擦系数依次为 1.0、0.005 m、0.001 m。P0 验收以已知目标位置规划 10 cm 预抓、闭爪、8 cm 抬升和 1 s 保持，并在松爪后验证目标落回桌面。


## 主动抓取闭环与 Compact v3 采数（Round 3）

所有闭环模块位于 `sim_pipeline/`，直接复用 `/home/yxdw/project/whole_grasp_latest`（commit `de0a511`）的 NBV/证据/日志验证逻辑，并通过独立 CUDA 子进程调用 `/home/yxdw/project/genx_adapter/.venv-m0/bin/python` 运行真实 GraspGen-X (`E0`)、残差扩散 Adapter (`E2`/`E3`) 与局部 clean-estimate Gradient Guidance。

### 1. 运行单次闭环或论文配对矩阵（B1 / B2 / B3）

```bash
cd /home/yxdw/project/grasp_simulation

# 单次运行：单侧遮挡场景 + evidence_nbv + E0
.venv/bin/python scripts/run_sim_closed_loop.py \
  --family single_side_occluded --scene-seed 0 \
  --strategy evidence_nbv --generator E0 \
  --output /tmp/sim_single_run.json

# 配对运行：固定 scene_seed，自动对比 3 种视角策略 × (E0, E2) × Guidance(0, 0.15)
.venv/bin/python scripts/run_sim_closed_loop.py \
  --family single_side_occluded --scene-seed 0 --paired \
  --output /tmp/sim_paired_runs
```

### 2. 无头批量采集 Compact v3 数据（直接兼容 `genx_adapter`）

```bash
cd /home/yxdw/project/grasp_simulation

.venv/bin/python scripts/collect_compact_v3.py \
  --families single_clear single_side_occluded corridor_occluded clutter_multi \
  --seeds 0 1 2 \
  --strategy evidence_nbv --generator E0 \
  --output /tmp/sim_compact_v3_dataset
```

导出的每个场景自动通过 `whole_grasp_latest/tools/verify_genx_training_data.py` 校验，带有 `data_domain="mujoco_sim"` 与 `parent_scene_id` 标记，可直接被 `genx_adapter.data.scene_inputs` 加载。

### 3. 全量回归测试

```bash
cd /home/yxdw/project/grasp_simulation
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -v -s tests/
```
