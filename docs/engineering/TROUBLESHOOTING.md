# 历史问题、故障诊断与配置说明

整理日期：2026-11-21。[文档导航](../README.md)。

合并原issue、OPEN_ISSUES、10月22日抓取诊断和easychange快记。条目中的“当前”“待处理”均对应其原记录日期，不自动代表2026年11月的现状。最新状态查[研究进度](../../RESEARCH_STATUS.md)，MIT专项查[控制与振荡](../../research/MOTION_CONTROL.md)。原easychange中的shell命令统一迁入[HRI历史快记命令](../../HRI_TEST_COMMANDS.md#legacy-easychange-commands)，这里保留说明和跳转。

## 阅读顺序与原记录

| 内容 | 原文件 |
| --- | --- |
| [抓取接管排查：2026-10-22](#src-grasp-diagnosis-20261022) | `GRASP_DIAGNOSIS_20261022.md` |
| [Whole-Grasp 当前问题与解决方案](#src-issue) | `issue.md` |
| [待解决问题记录(OPEN ISSUES)](#src-open-issues) | `OPEN_ISSUES.md` |
| [常用修改与运行命令](#src-easychange) | `easychange.md` |

## 主要记录

<a id="src-grasp-diagnosis-20261022"></a>

### 抓取接管排查：2026-10-22

原文件：`GRASP_DIAGNOSIS_20261022.md`。记录日期、结论和证据范围按原文保留。

<a id="src-grasp-diagnosis-20261022--抓取接管排查2026-10-22"></a>


**23:17 测试补充：**新遮罩正常生效。本次瓶子在纸盒上，目标中心 Z≈16.1 cm，正上方 35 cm 观察位姿未找到 IK；用户在固定位置光轴放松阶段中断，尚未进入球面回退。保留 35 cm 半径、倾斜 15° 的已有回退经离线完整路径检查通过，见[23:17 诊断与测试参数](../../logs/grasp_takeover_2317/DIAGNOSIS.md)。

**夹爪假点链路已修复并离线复查：**当前 pipeline 启用专用轮廓标定，safe 脚本不再关闭遮罩；候选 6 接近段从 −30.97 mm 变为 +6.81 mm，目标区域与遮罩外像素未改。完整抓取仍待验证，部分其他候选继续被碰撞保护拦截。见[修复报告](../../logs/grasp_takeover_2219/self_mask_fix/FIX_REPORT.md)。

**22:19 新运行补充：**35 cm 已完成双视角采集，ICP 接受、16/16 开口通过，但路线预检 0/12。离线回投已定位候选 6、9 的环境碰撞点落在自身黑色夹爪上，最后一帧原始深度为 0、处理后为 277/295 mm。详见[22:19 诊断与标注图](../../logs/grasp_takeover_2219/DIAGNOSIS.md)。新结论优先于下文对旧运行的初步推断。

结论：现有失败同时涉及**中心视角深度严重缺失、额外深入 30 mm、目标配准与运动地图使用不同几何、实际关节运动偏离规划路径**。证据不支持“GraspNet 方向反了，或都是手眼 Z 误差导致虚胖”。没有连接相机或 CAN，没有执行机械臂动作。

<a id="src-grasp-diagnosis-20261022--证据范围与复现"></a>

#### 证据范围与复现

- 已读取 Claude 最新会话 `~/.claude/projects/-home-yx-yx-panda-ws-src-whole-grasp/f1f8ce0a-cc1b-4c88-bcfe-9f9538e2d6a4.jsonl` 中相关对话和用户粘贴的运行日志。
- 主要离线数据：[19:29 两视角失败运行](../../logs/2026-10-22_19-29-49_846997_p145226/experiment_result.json)。其中 `2026-10-22_19-30-07_736352/multiview_raw/` 保存 initial、center、side1 的图片、掩膜、深度、点云、变换和关节值。
- 结果：[audit.json](../../logs/grasp_takeover_20261022/audit.json)、[深度质量图](../../logs/grasp_takeover_20261022/depth_quality.png)、[额外深入与 ICP 对照图](../../logs/grasp_takeover_20261022/ablation.png)。

```bash
conda activate grasp_yolo26
python tools/audit_saved_multiview_grasps.py \
  logs/2026-10-22_19-29-49_846997_p145226 \
  --output-json /tmp/grasp_takeover_audit.json
```

脚本只读取历史数据并写诊断 JSON，不创建机械臂或相机连接。使用当前代码、当前 YAML 默认值和历史命令；历史命令未明确记录的设置不能全部恢复。缺少候选 JSON 的失败运行，从保存的每个 6 点夹爪 LineSet 还原候选位置、方向和宽度；网络分数、depth 无法还原，本次命令没有启用 depth advance。

<a id="src-grasp-diagnosis-20261022--1-先区分停止发生在哪个阶段"></a>

#### 1. 先区分停止发生在哪个阶段

| 10 月 22 日运行开始时间 | 记录结果 | 实际含义 |
| --- | --- | --- |
| 14:42 | success，3 个视角 | 不能断言多视角一定失败 |
| 14:57 | 无 GraspNet 候选 | 与后续运动胶囊体筛选不是同一阶段 |
| 15:11 | 侧向观察途中 body 对 environment 3.9 mm < 5 mm | 没有完成多视角采集 |
| 15:33 | 侧向观察时关节路径偏差 8.07° > 8° | 运动轨迹保护停止 |
| 19:29 | 两视角融合完成，抓取规划失败 | 可用于本次融合/候选排查 |
| 19:41 | 单视角选中候选 11，预抓取途中 KeyboardInterrupt | 只证明选出可规划候选，不能说实际抓取成功 |
| 20:03 | 侧向观察时关节路径偏差 8.11° > 8° | 最新一次还没进入最终融合和抓取 |

20:03 的 `runtime_collision_diagnostics.jsonl` 记录各关节进度约为 `[0.482, 1.000, 1.000, 1.001, 0.654, 0.824, 0.925]`。一些关节已经到终点，另一些还只走了一半，说明实际 `move_j` 没有按规划假设的共同进度走直线路径。这不是 GraspNet 输出的碰撞，也不能通过调整 ICP 解决。

<a id="src-grasp-diagnosis-20261022--2-中心视角的深度输入质量很差"></a>

#### 2. 中心视角的深度输入质量很差

<a id="src-grasp-diagnosis-20261022--2205-重测后的补充核查"></a>

##### 22:05 重测后的补充核查

这次使用建议的 `--active-center-height 0.45`，程序在中心位姿搜索阶段就未找到 IK：72 个绕光轴旋转的候选全部失败，随后继续尝试同位置的小角度光轴倾斜；用户按 Ctrl+C 退出。该次只保存 initial，没有采集到 center 或 side1，也没有运行最终融合/ICP/GraspNet。45 cm 建议给出前未验证可达性，是本次建议的不足。

用这次保存的初始关节、相机标定、目标位置和 URDF 做纯离线终点 IK：30、33、35、37、40 cm 均找到解，45 cm 的 72 个 roll（每个 2 个 seed）均未找到解。35 cm 找到的解离最近关节限位约 14.6°，40 cm 仅约 2.1°。这只是终点检查，不包含路径与碰撞验证，见 [高度扫描记录](../../logs/grasp_takeover_20261022/center_height_endpoint_probe.json)。下一次高度对照优先 35 cm，保留现有完整运动验证。

对旧 center 深度进一步统计：93,862 个掩膜像素中有 83,365 个为 **0**，不是把有效点在软件坐标变换中弄丢；剩余有效深度最小值为 **280 mm**，中位数 **294 mm**。initial 的有效深度中位数约 503 mm，side1 约 306 mm。

官方 D400 数据手册表 4-11 明确列出 D435/D435i/D435f/**D435if** 在原生 1280×720 下的 Min-Z 为 **280 mm**：[官方数据手册，第 89 页](https://realsenseai.com/wp-content/uploads/2024/10/Intel-RealSense-D400-Series-Datasheet-October-2024.pdf#page=89)。中心相机到“目标中心”设置 300 mm，并不保证凸起的瓶子外表面仍在 280 mm 以外。有效深度恰好从 280 mm 起，支持“触及高分辨率模式的近距边界”这一解释；现有记录没有保留旧中心的逐帧原生深度，仍不能把所有零值唯一归因于近距，时间融合、透明表面和其他传感因素尚未独立排除。

“位于画面中心”和“中心观察位姿”也不同：前者是二维像素位置，后者是机器人移到目标上方拍摄。居中能改善取景，但不能绕过近距测量限制。

本次新 initial 的处理后有效深度为 99.4%，保存的最后一帧未滤波对齐深度为 91.2%。两者还包含单帧与多帧融合口径差异，不能将处理后非零率直接视作真实表面测量成功率。后续中心对照需要同时看 `depth_raw_m.npy` 和处理后深度。

对保存的 `depth_m.npy`，在对应 YOLO 瓶子掩膜内统计有限且位于 0.05–1.5 m 的深度：

| 视角 | 有效像素 / 掩膜像素 | 有效比例 | 单视角目标点云点数 |
| --- | --- | --- | --- |
| initial | 29,025 / 31,346 | 92.6% | 6,711 |
| center | 10,497 / 93,862 | **11.2%** | 2,029 |
| side1 | 69,195 / 86,618 | 79.9% | 6,546 |

这里统计的是保存的对齐、时间中值深度，不是原生深度传感器每帧的完整测量记录。数字有效也不保证它测到瓶子外表面。

中心视角缺失约 89% 的掩膜内深度，却被当作配准参考；initial 仅用于最初目标定位，按当前流程不参与最终目标融合。照片中的瓶子透明，中心观测距离约 0.3 m。透明材质、距离、观察角度和深度过滤都可能影响结果；现有数据没有把这些因素独立分离，不能指定其中一个为唯一原因。

中心目标点中约 14.1% 位于其拟合桌面上方不足 5 mm 的区域，side1 约 5.9%。这可能包含真实接触区域或透过透明区域得到的背景深度，不能全部算成瓶子表面。几何缺失和观测污染先进入了配准与网络，ICP 无法把缺失数据变成真实观测。

<a id="src-grasp-diagnosis-20261022--3-配准确实有残差但虚胖-78-mm的论证不成立"></a>

#### 3. 配准确实有残差，但“虚胖 7.8 mm”的论证不成立

19:29 的原始配准报告记录：

- 两视角拟合桌面法向相差 **3.85°**，桌面校正的 normal shift 为 **23.36 mm**，不是只差 5–6 mm。
- 桌面校正后仍执行了一次目标平移：XY 约 1.45 mm、Z 约 1.60 mm。因此“只有 table，没有 XY 修正”不准确；没有启用的是目标刚性 ICP。
- 原报告全体 side→center 最近邻距离：中位数约 8.19 mm、p95 约 24.11 mm；互为最近邻的重叠子集为 164 对，中位数 1.44 mm、p95 12.00 mm。这两个统计口径不同。
- center 的目标 Z 第 5 分位为 23.55 mm，注册后的 side1 为 31.31 mm。两者相差 7.77 mm，只能描述各自点集的分布；它们不是同一物理点的两次测量，不能据此证明整瓶膨胀了 7.8 mm。
- 当前 2.5 mm 体素融合只能合并落入相同体素的点，不会自动消除相隔数毫米的重复表面。本次 3,134 个融合体素中只有 126 个有多视角支持；其余包含互补表面、残差和噪声，不能一概判作重影。

同批采集关节下 SDK 法兰和 URDF FK 的差异约 0.02–1.05 mm、0.002–0.125°。这排除了这些样本中显著的 SDK/URDF 参考系错配证据，但不能验证机器人绝对精度。此前“FK 累积误差把 5–6 mm 放大成 8–12 mm”没有得到本次数据支持。

<a id="src-grasp-diagnosis-20261022--4-icp-关闭的真实原因以及启用能改善多少"></a>

#### 4. ICP 关闭的真实原因，以及启用能改善多少

开关是 `--active-fusion-rigid-icp`，默认 false。`--active-reg-icp-voxel 0` 表示**启用 ICP 时不再内部降采样**，并不关闭 ICP。19:29 命令没有前一个开关。

把已经保存的 table+translation 注册结果送进当前 ICP，保留 3° / 10 mm 的限制：

| 离线设置 | 全点 NN 中位数 | 全点 NN p95 | 互为 NN 重叠 p95 |
| --- | --- | --- | --- |
| ICP 关闭，原始报告 | 约 8.19 mm | 24.11 mm | 12.00 mm |
| ICP 开启，内部 voxel=0 | 6.07 mm | 21.43 mm | 7.24 mm |
| ICP 开启，内部 voxel=2.5 mm | 6.12 mm | 21.74 mm | 4.71 mm |

保存为 PLY 后重新降采样的基线中位数约 8.12 mm，与原始报告 8.19 mm 有很小差异。两个 ICP 解均被当前接受规则接受，并到达 10 mm / 3° 边界，说明限制确实在起作用；这不证明继续扩大限制就会得到正确配准。NN 统计还受可见表面差异影响，不是相对真值误差。

所以缺少 ICP 是一个可改善因素；“开关无所谓”和“只要打开 ICP 就好了”都不符合当前证据。

<a id="src-grasp-diagnosis-20261022--5-大量-gripper_body-拒绝与额外深入-30-mm-直接相关"></a>

#### 5. 大量 gripper_body 拒绝与额外深入 30 mm 直接相关

当前 `grasp_to_tcp_poses()` 在网络给出的抓取位置上，默认额外沿 approach 推进 **30 mm**。`--use-graspnet-depth-advance` 默认关闭，所以本次不是再加网络的 40 mm depth。

同一批保存候选、同一融合目标点云、同一 body 半径和 2 mm 本体对目标阈值，仅改变额外深入量，并按现有逻辑重新检查开口及 recenter：

| 额外深入 | 开口检查通过 | 其中终点 body 对目标间隙 ≥ 2 mm |
| --- | --- | --- |
| 30 mm | 14 | **4** |
| 15 mm | 16 | **15** |
| 0 mm | 14 | **14** |

候选 3 的本体对目标间隙从 30 mm 深入时的 **−3.16 mm**，变为 15 mm 时的 **+6.76 mm**、0 mm 时的 **+18.36 mm**。30 mm 时的数值与原终端日志约 −3.2 mm 相符。部分候选即使只对 center 的点计算也发生本体碰撞，所以不能全部归咎于融合新增的表面。

这证明额外深入显著影响本体碰撞。它没有证明 0 或 15 mm 可以稳定夹住瓶子，也没有检查整个接近路径、手指、相机、关节限位、闭合后物体、抬升或实际执行。减少深入量是优先进行受保护对照的方向，不能用该表宣称抓取已修复。本次**没有修改默认深入量或碰撞阈值**。

运行规划只在有限候选和 IK 分支内搜索。19:29 记录 eligible=14、budget=12；因此不能说已经穷尽所有抓取和所有 IK 路径。

<a id="src-grasp-diagnosis-20261022--6-gripper_body-是保守近似不能凭半径宣称尺寸准确"></a>

#### 6. gripper_body 是保守近似，不能凭半径宣称尺寸准确

实际运动检测位于 `real_nero_grasp/collision.py`：本体是半径 35 mm 的胶囊体，手指分别为半径 7 mm 的胶囊体；本体中心线沿 flange→TCP，末端为球帽预留了回退距离。不是读取仿真夹爪 mesh 来执行这些距离判定。

`gripper_geometry.py` 的 URDF mesh 碰撞没有实现加载，本工程使用胶囊体。因此用户对“碰撞外形可能比实物保守”的怀疑合理，不能用“直径 70 mm”就断言准确。该近似可能填实实物的凹槽，也可能遗漏某些方向的外形；需要与实际安装和测量核对。本次没有缩小模型绕过拒绝。

<a id="src-grasp-diagnosis-20261022--7-目标配准改善不等于运动地图改善"></a>

#### 7. 目标配准改善不等于运动地图改善

`active_view.py` 明确保留所有捕获视角的**未配准障碍点云**构建运动占据图，即使某视角被目标融合拒绝。已配准的目标和背景用于重建/网络，但 target ICP 不应用于最终运动地图。

这使网络、selected_target 检查和 environment 检查可能面对不同位置的几何。目标边缘残留点、深度噪声和视角间背景错位都可能在 environment 中继续存在；不能把每一个 environment 拒绝都解释成目标虚胖，也不能把拒绝视角的障碍数据直接删掉。

当前规则区分：target_approach 的 body 对 selected_target 约要求 2 mm；对 environment 默认仍要求 5 mm。原日志也同时出现两种来源的拒绝。

此外，safe 脚本把 `"$@"` 放在固定参数前面。用户传入的 `--motion-path-min-clearance 0.002` 被后续 `0.005` 覆盖；`--motion-target-non-tool-clearance -0.005` 被后续 `0.005` 覆盖。离线重放解析也确认有效值都是 5 mm。不能按照命令中第一次出现的值分析。

<a id="src-grasp-diagnosis-20261022--8-黄色预览与姿态没有先输出向上再偷偷改成向下的证据"></a>

#### 8. 黄色预览与姿态：没有“先输出向上，再偷偷改成向下”的证据

19:41 保存的候选 11：

```text
approach_camera0 = [ +0.0569, -0.4390, +0.8967 ]
approach_base    = [ -0.6752, -0.1413, -0.7240 ]
TCP approach    = [ -0.6752, -0.1413, -0.7240 ]
```

两者在 base 下夹角约 0°。camera0 的 Z 正方向是相机视线方向，不是世界上方。这次实际 approach 与竖直向下约夹 44°，不是严格竖直。`topdown_grasp=False`；网络 approach X 映射到 TCP X，网络开口 Y 映射到 TCP Z，RPY 本来就不应直接相等。

10 cm 是 pregrasp 到最终 TCP 的**接近路径长度**。最终抓取时物体位于两指之间；pregrasp 在接近方向的反方向后退 10 cm。它不是额外深入 10 cm，也不是黄色预览在桌面背面的解释。

当前执行前黄色窗口来自 `runtime.preview_final_grasp_candidate()`，原本就把最终经过规划的 base TCP 变回 camera0，与点云同系。Claude 最后修改的是网络候选预览，并且把 base 夹爪与 camera0 点云混合；实机调用又没有传 env，不会走其声称的转换分支。

本次可视化修改：

- 移除错误的混系候选预览；明确该阶段显示网络候选。
- 黄色手指中心线直接复用碰撞模型，按真实“净开口 + 两侧半径”放置；示意横梁移至手指后端，避免在 TCP 接触区画出贯穿物体的横杆。
- 最终预览打印 base TCP 位置、RPY、approach，以及网络/TCP approach 夹角；新增 `final_grasp_preview.json` 保存坐标变换，便于离线核对。
- 全部候选失败时也写入 `grasp_candidates.json`，保留姿态和逐候选拒绝原因。
- 修正 ICP voxel 和 grasp advance 的参数帮助文字；未更改运动几何、阈值或默认深入量。

新增预览测试验证坐标转换、手指与碰撞模型一致、横梁位于后端、10 cm 接近长度和 approach 保持。两轮检查覆盖 85 项不同的相关测试，全部通过（另有 2 项子测试）。使用 19:41 的实际保存位姿完成了无 GUI、无硬件的最终预览回放，结果为 [final_grasp_preview.json](../../logs/grasp_takeover_20261022/final_grasp_preview.json) 和 [夹爪 LineSet](../../logs/grasp_takeover_20261022/final_selected_execution_gripper.ply)。

<a id="src-grasp-diagnosis-20261022--9-标定数字的正确含义"></a>

#### 9. 标定数字的正确含义

当前标定文件 `config/2026-10-22_charuco_handeye.json` 的 residual_summary 是：平移均值 **7.67 mm**、中位数 **7.95 mm**、最大 **15.61 mm**；旋转均值 1.19°、中位数 1.23°、最大 2.11°。

这些是标定样本残差，不是机器人抓取绝对定位误差保证。不同求解方法的外参 Z 相差 5–6 mm，也不是 ChArUco 固有精度下限，更不能直接推出每次抓取会额外误差多少。重新标定可能有帮助，但现有证据不支持把缺深度、额外深入和运动地图差异都归于标定。

优先顺序：先让中心观测获得足够且可信的瓶子深度，再做 ICP 与额外深入量的离线/受保护对照；随后核对碰撞模型和运动地图中的具体最近障碍点。侧向采集的关节路径偏差需要单独处理实际关节同步/执行分段，不能通过放宽点云碰撞规则修复。


<details>
<summary>Whole-Grasp 当前问题与解决方案（原记录）</summary>

<a id="src-issue"></a>

### Whole-Grasp 当前问题与解决方案

原文件：`issue.md`。记录日期、结论和证据范围按原文保留。

<a id="src-issue--whole-grasp-当前问题与解决方案"></a>


更新时间：2026-10-12

本文针对当前 `whole-grasp` 工程给出五个问题的定位、修改方案和验证步骤。涉及机械臂运动的项目必须先做离线/无负载验证，再做低速实机验证。

<a id="src-issue--1-桌面高度比以前低桌面保护在哪里设置"></a>

#### 1. 桌面高度比以前低：桌面保护在哪里设置

<a id="src-issue--当前实现"></a>

##### 当前实现

桌面保护的核心参数定义在：

- `real_nero_grasp/cli.py:901-905`
- `real_nero_grasp/collision.py:108-129`
- 实际安全启动脚本：`scripts/run_grasp_safe.sh:139-142`

最低允许 TCP 高度的计算公式是：

```text
min_tcp_z = table_z + table_tcp_clearance + table_tool_bottom_offset
```

三个参数的含义：

- `table_z`：桌面在机器人 `base` 坐标系中的真实 Z，高度单位为米。
- `table_tcp_clearance`：希望在真实桌面上方额外保留的安全距离。
- `table_tool_bottom_offset`：TCP 到夹爪/工具最低点的几何余量，不是桌面高度补偿。

当前实际使用的安全启动脚本默认值为：

```bash
TABLE_Z=0.0
TABLE_TCP_CLEARANCE=0.00
TABLE_TOOL_BOTTOM_OFFSET=0.005
```

注意：`new/run_real_nero_safe.sh` 是旧快照，里面的默认工具余量还是 `0.02`，并且引用了当前不存在的 `new/run_real_nero_clean.sh`。当前应使用 `scripts/run_grasp_safe.sh`，不要再以 `new/` 下的脚本作为运行入口。

<a id="src-issue--解决方案"></a>

##### 解决方案

1. 重新测量桌面相对于机器人基坐标系原点的 Z。
2. 如果桌面比基坐标系原点低，`TABLE_Z` 应为负数；例如桌面低 35 mm，则使用 `-0.035`。
3. 只修改 `TABLE_Z` 来表达桌面真实高度，不要通过减小 `TABLE_TOOL_BOTTOM_OFFSET` 或盲目增加 `--grasp-advance` 来补偿桌高错误。
4. 保留工具余量，除非重新测量并确认 TCP 到夹爪最低点的几何关系发生了变化。

安全启动脚本把 `"$@"` 放在固定安全参数之前，因此命令行中直接传入另一个 `--table-z` 可能会被脚本末尾的值覆盖。应通过环境变量设置：

```bash
cd /home/yx/yx/panda_ws/src/whole-grasp
conda activate grasp_yolo26

TABLE_Z=-0.035 \
TABLE_TCP_CLEARANCE=0.000 \
TABLE_TOOL_BOTTOM_OFFSET=0.005 \
bash scripts/run_grasp_safe.sh <其余原有参数>
```

上面的 `-0.035` 只是示例，必须换成实测值。

如果直接运行 `main.py`，则可以使用：

```bash
python main.py \
  --table-guard-enable \
  --table-z -0.035 \
  --table-tcp-clearance 0.000 \
  --table-tool-bottom-offset 0.005 \
  <其余参数>
```

<a id="src-issue--为什么必须改真实-table_z"></a>

##### 为什么必须改真实 `table_z`

`table_z` 不只用于最终 TCP 高度检查，还用于：

- 抓取候选的桌面过滤；
- 夹爪手指最低点检查；
- 抓取物体底面与支撑面的检查；
- lift/support-release 的接触基线；
- 动态环境地图的 Z 范围；
- 规划路径和运行时路径保护。

因此只修改抓取深度会造成各模块使用不同的“桌面”，存在安全风险。

<a id="src-issue--验证标准"></a>

##### 验证标准

- 启动时打印最终的 `table_z`、`min_tcp_z`，确认不是旧值。
- 空载、低速检查 pregrasp、grasp、lift 路径，不能先拿真实物体试。
- 日志中的 `table_z`、payload support plane 和实际桌面一致。
- 桌面保护仍然启用，不能用 `--no-table-guard` 绕过。

---

<a id="src-issue--2-重新标定腕部相机"></a>

#### 2. 重新标定腕部相机

<a id="src-issue--当前生效版本2026-10-12"></a>

##### 当前生效版本（2026-10-12）

当前 ChArUco 检测、五算法求解和独立验证已经切换到 `/home/yx/下载/charuco_handeye` 的新标定方法。执行本节的 `solve` 命令时，会自动运行 TSAI、PARK、HORAUD、ANDREFF、DANIILIDIS 五种算法并按原项目规则推荐最优结果，不再使用早期适配版的单一 PARK 求解。

重要：原项目的正式采集不是每张图都在示教模式下手动拖动机械臂，而是自动回放预先记录的关节姿态，检查关节和法兰到位稳定后再采图。当前 SDK 版 `capture` 仍是临时手动采集入口，尚未接入这段自动姿态回放，因此目前不能称为完整复现原项目的采集流程。

原项目随附的姿态文件为：

```text
/home/yx/下载/charuco_handeye/poses/nero_handeye_poses_2026-09-01_11-13-44.json  # 35 个训练姿态
/home/yx/下载/charuco_handeye/poses/nero_handeye_poses_2026-09-01_15-23-38.json  # 9 个验证姿态
```

完整 SDK-only 适配应由 `pyAgxArm` 安全分段回放这些关节姿态，默认每个姿态都等待人工确认，满足关节、法兰位置和法兰姿态稳定阈值后才允许保存 ChArUco 样本。该自动回放采集入口完成前，不再使用下面的临时手动采集数据作为最终标定结果。

文件使用规则：

- `config/2026-10-12_wrist_charuco.json` 是切换到完整五算法之前生成的结果，不使用；
- 新五算法结果统一保存为 `config/2026-10-12_wrist_charuco_5method.json`；
- 默认 `validate` 与原项目的独立验证定义一致；
- `--same-board-pose` 只是附加的严格检查，不是原方法的必需参数；
- 在训练残差和独立验证都通过之前，不修改 `config/pipeline.yaml`。

<a id="src-issue--当前推荐工具与标定关系"></a>

##### 当前推荐工具与标定关系

新的推荐工具是：

```text
tools/calibrate_d435i_charuco.py
```

它完成 D435i 腕部相机的 SDK-only eye-in-hand 标定：

```text
固定 ChArUco 板
      ↑ 相机观测 T_camera_target
腕部 D435i
      ↑ 待求 T_flange_camera
Nero 法兰
      ↑ SDK 反馈 T_base_flange
机器人 base
```

工具直接使用 RealSense SDK 和 `pyAgxArm`，不依赖 ROS/ROS2。连接 Nero 后只读取 `get_flange_pose()`；不会调用 `arm.enable()`，不会发送关节、直线或笛卡尔运动命令。机械臂应处于正常示教模式，由人手动改变姿态。

本工具适配自 `/home/yx/下载/charuco_handeye`，保持原方法的核心步骤不变：

- 相同的 8×6 ChArUco 板定义和 `solvePnP` 位姿估计；
- 同时运行 TSAI、PARK、HORAUD、ANDREFF、DANIILIDIS 五种 OpenCV 手眼算法；
- 使用 `translation_std_mm + rotation_std_deg` 的固定板一致性评分推荐方法；
- 输出逐样本误差，允许在人工确认异常原因后重新求解；
- 使用没有参与求解的独立姿态验证。

当前已完成的接口替换是：原程序的 ROS2/Orbbec 图像改为 RealSense SDK，ROS2 机械臂反馈改为 `pyAgxArm` SDK 实际法兰反馈。标定数学、坐标方向、五算法评分和独立验证方法不变。ROS2 自动姿态回放不能简单等价成手动示教采集，仍需单独完成 SDK 自动回放适配。

旧的 `tools/calibrate_d435i_aruco.py` 和已有标定文件保留作为历史工具和对照，不要删除或覆盖。

<a id="src-issue--第-0-步确认标定板与设备参数"></a>

##### 第 0 步：确认标定板与设备参数

当前配置文件是 `config/charuco_board.yaml`：

```yaml
board:
  squares_x: 8
  squares_y: 6
  square_length_m: 0.028729
  marker_length_m: 0.020950
  dictionary: DICT_5X5_100
  legacy_pattern: false
```

这里的 OpenCV 顺序是“横向列数、纵向行数”。因此通常所说的 6 行 × 8 列标定板，在程序里就是 `squares_x: 8`、`squares_y: 6`。标定板在相机中横放、竖放或旋转，不需要交换这两个值。

尺寸说明：

- `square_length_m` 是一个完整棋盘格的边长；
- `marker_length_m` 是黑色 ArUco marker 的边长，不包括周围白边；
- 当前数值来自之前实测的同一块实体板；
- 如果重新打印、缩放打印或更换了标定板，必须重新测量并修改配置后再采集；
- 字典和 `legacy_pattern` 必须与打印这块板时的定义一致。

标定前还要满足：

1. 腕部相机和支架已经锁紧，采集后不得再拆装或碰动。
2. ChArUco 板固定在刚性平面上，单次采集过程中不能移动。
3. 为了进行最强的训练板位姿一致性验证，建议训练和验证完成前都不要移动标定板。
4. 训练集与验证集必须分别重新采集，不能复制图片或复用训练数据。
5. 相机序列号使用 `243622072771`，图像使用 640×480@30 Hz。
6. Nero 当前已经实机确认使用 `V111` 反馈协议。

准备运行环境和 CAN：

```bash
cd /home/yx/yx/panda_ws/src/whole-grasp
conda activate grasp_yolo26

sudo ip link set can0 up type can bitrate 1000000
ip -details link show can0

python -c "import cv2; print(cv2.__version__, hasattr(cv2, 'calibrateHandEye'))"
```

当前 `grasp_yolo26` 已将 `opencv-python` 和 `opencv-contrib-python` 同步固定到 `4.13.0.92`。上面最后一条命令应输出 `4.13.0 True`。OpenCV 5.0 当前 wheel 缺少 `calibrateHandEye`，不能执行原项目的五算法求解。

<a id="src-issue--第-1-步只测试-charuco-识别"></a>

##### 第 1 步：只测试 ChArUco 识别

这一步只打开 D435i，不连接机械臂：

```bash
python tools/calibrate_d435i_charuco.py test \
  --board config/charuco_board.yaml \
  --serial 243622072771 \
  --width 640 \
  --height 480 \
  --fps 30
```

ChArUco 位姿估计只使用彩色图和彩色相机内参，因此该工具以 color-only 模式启动 D435i，不打开深度流。这可以避免深度 UVC 故障阻断标定，但不代表深度相机已经恢复；抓取点云、重建和真人手三维定位仍必须单独确认深度流正常。

窗口操作：

- 小写 `s`：把当前带检测结果的调试图保存到 `calibration/charuco_debug/`；
- 小写 `q` 或 `Esc`：退出。

完整可见的 8 列 × 6 行标定板最多有 24 个 marker 和 35 个 ChArUco 内角点。开始正式采集前应确认：

- marker ID 和角点能持续显示；
- 坐标轴稳定地贴在板面上，没有明显翻转或跳动；
- 完整板正对相机时应接近 `markers=24`、`corners=35`；
- 窗口顶部显示 `quality=OK`。

如果完整、清晰的标定板仍不能稳定识别，不要进入后续步骤，应先检查板型、字典、尺寸配置、打印质量和曝光。

<a id="src-issue--第-2-步临时手动采集入口不是原方法的正式自动回放"></a>

##### 第 2 步：临时手动采集入口（不是原方法的正式自动回放）

下面命令只用于检测、调试或在自动回放入口完成前检查数据格式。若目标是严格执行 `/home/yx/下载/charuco_handeye` 的完整新方法，不应把这一步采集的数据直接作为最终标定训练集。

输出目录必须是一个尚不存在的新目录；如果重试，应更换末尾编号，不要覆盖旧数据：

```bash
python tools/calibrate_d435i_charuco.py capture \
  --output calibration/charuco_train_20261012_yyxx \
  --board config/charuco_board.yaml \
  --serial 243622072771 \
  --width 640 \
  --height 480 \
  --fps 30 \
  --channel can0 \
  --firmware V111
```

程序不会控制机械臂。正确操作顺序是：

1. 在示教模式下手动把腕部相机移动到一个新视角。
2. 停止触碰机械臂，等待机械臂和相机画面稳定约 1 秒。
3. 确认窗口显示 `quality=OK`。
4. 按小写 `s` 保存当前样本。
5. 看到终端打印 `Saved sample ...` 后，再移动到下一个视角。

窗口操作：

- 小写 `s`：保存；
- 小写 `d`：删除最后一个已保存样本；
- 小写 `q` 或 `Esc`：结束采集。

按下 `s` 后，程序会读取采样前后的法兰反馈，并从 5 张候选图中选择重投影误差最小的有效图。如果这段时间腕部移动超过 1 mm 或 0.3°，样本会显示 `Rejected: Wrist moved during capture`，不会写入数据集。

训练集最低需要 12 个有效样本，建议采集 25～35 个。视角必须包含：

- 左右、上下平移；
- 近、中、远距离；
- 绕至少两个独立旋转轴的明显旋转；
- 标定板分别出现在画面中心、左侧、右侧、上侧和下侧；
- 每张图中仍有足够角点且无明显运动模糊和强反光。

不要只平移而不旋转，也不要连续采集大量几乎相同的姿态。旋转激励不足时，求解会拒绝并报告：

```text
Insufficient flange rotation about independent axes
```

本步骤生成的主要内容是：

```text
calibration/charuco_train_20261012_01/
├── board.yaml
├── samples.json
├── images/
└── debug/
```

<a id="src-issue--第-3-步求解手眼矩阵"></a>

##### 第 3 步：求解手眼矩阵

注意输入参数是整个数据集目录，不是旧流程中的 `samples.jsonl`：

```bash
python tools/calibrate_d435i_charuco.py solve \
  --dataset calibration/charuco_train_20261012_yx \
  --output config/2026-10-12_wrist_charuco_5method.json
```

`--output` 必须指向一个尚不存在的新文件。脚本使用只新建、不覆盖模式保护已有结果；如果出现 `FileExistsError`，先检查已有 JSON，不要直接删除。确认需要重新求解时应改用新文件名，例如在末尾增加 `_02`。

求解阶段与 `/home/yx/下载/charuco_handeye/scripts/03_solve_handeye.py` 一致，同时运行：

```text
TSAI
PARK
HORAUD
ANDREFF
DANIILIDIS
```

每种方法都计算固定板跨姿态一致性，并使用下面的分数从小到大排序：

```text
score = translation_mm.std + rotation_deg.std
```

终端会打印五算法表格、`Recommended method`、按平移误差从大到小排列的逐样本报告，以及推荐方法的完整残差统计。输出 JSON 的 `all_methods` 保留五种结果，顶层矩阵是推荐方法的结果。

输出矩阵的明确方向是：

```text
T_flange_camera
P_flange = T_flange_camera @ P_camera
convention = flange_camera_xyzw
parent_frame = SDK_feedback_flange
child_frame = d435_color_optical_frame
```

新结果初始状态为 `unvalidated`，生成后不要立刻修改 `config/pipeline.yaml`。先检查训练统计；如果训练误差本身已经超限，就不要继续用该结果验证或接入工程。

如果逐样本报告指出异常，必须先检查对应的 `images/`、`debug/`、机械臂稳定性和标定板状态。只有确认样本确实存在采集问题，才能在相同 `solve` 命令后添加 `--exclude` 以及对应的整数样本编号，并输出到一个新的 JSON。不能仅因为某个样本使统计变差就随意排除，也不能照抄文档中的示例编号。

<a id="src-issue--第-4-步采集独立验证集"></a>

##### 第 4 步：采集独立验证集

训练集不能用于验证。保持标定板固定，重新运行采集并使用全新的输出目录：

```bash
python tools/calibrate_d435i_charuco.py capture \
  --output calibration/charuco_valid_20261012_06 \
  --board config/charuco_board.yaml \
  --serial 243622072771 \
  --width 640 \
  --height 480 \
  --fps 30 \
  --channel can0 \
  --firmware V111
```

验证集最少需要 5 个有效样本，建议采集 8～12 个与训练集不同的新姿态。程序会记录图片 SHA-256；如果复制或复用了训练图片，验证会直接拒绝。

先运行与原项目 `scripts/04_validate_handeye.py` 一致的独立验证：

```bash
python tools/calibrate_d435i_charuco.py validate \
  --dataset calibration/charuco_valid_20261012_06 \
  --calibration config/2026-10-12_wrist_charuco_5method.json
```

重点查看输出中的 `internal_consistency`。它先求验证集中固定板位姿的鲁棒中心，再报告每个新姿态相对于该中心的平移和旋转偏差；这与原项目的验证定义相同。

如果从训练开始到验证结束，标定板完全没有移动，还可以额外运行更严格的跨数据集检查：

```bash
python tools/calibrate_d435i_charuco.py validate \
  --dataset calibration/charuco_valid_20261012_06 \
  --calibration config/2026-10-12_wrist_charuco_5method.json \
  --same-board-pose
```

此时输出中同时包含：

- `internal_consistency`：验证集各视角变换到 base 后是否聚合稳定；
- `relative_to_training_board`：验证结果是否回到训练时同一个固定板位姿。

如果训练和验证之间移动过标定板，不能添加 `--same-board-pose`，但仍可使用默认的 `internal_consistency` 完成原方法验证。验证程序只打印报告，不会自动修改标定 JSON 的 `status`。

原项目历史独立验证基线是：平移 mean/median/std/max 为 `5.639/5.665/2.052/9.572 mm`，旋转为 `0.884/0.775/0.229/1.290 deg`。当前没有自动通过门槛，可先使用接近该历史基线的工程目标判断：

```text
translation_mm median <= 6 mm
translation_mm std    <= 3 mm
translation_mm max    <= 10 mm
rotation_deg median   <= 1 deg
rotation_deg std      <= 0.5 deg
rotation_deg max      <= 2 deg
```

如果误差超限，不要接入真实机械臂任务。按顺序检查：

1. 标定板方格和 marker 实际尺寸是否正确；
2. 标定板类型、字典和 `legacy_pattern` 是否与打印文件一致；
3. 腕部相机或支架是否松动；
4. 保存样本时机械臂是否完全静止；
5. 是否缺少两个独立旋转轴的姿态变化；
6. 图像是否模糊、反光、曝光异常或角点太少；
7. 训练或验证过程中标定板是否移动。

<a id="src-issue--可选尺寸配置写错后的重新处理"></a>

##### 可选：尺寸配置写错后的重新处理

如果图像和法兰反馈已经正确采集，只是之后发现 ChArUco 尺寸配置写错，可以使用新配置重新处理原图，不必重新采集机器人位姿：

```bash
python tools/calibrate_d435i_charuco.py reprocess \
  --dataset calibration/charuco_train_20261012_01 \
  --board config/charuco_board.yaml \
  --output calibration/charuco_train_20261012_01_reprocessed
```

输出仍然必须使用一个不存在的新目录。重新处理后，应使用新目录重新求解，并重新采集独立验证集。若相机安装、机械臂反馈或原始图像本身有问题，`reprocess` 不能修复，必须重新采集。

<a id="src-issue--第-5-步验证通过后接入-whole-grasp"></a>

##### 第 5 步：验证通过后接入 Whole-Grasp

保留旧标定 JSON，不要覆盖，以便回退。确认独立验证满足要求后，再修改 `config/pipeline.yaml`：

```yaml
wrist_camera:
  grasp_calib_json: /home/yx/yx/panda_ws/src/whole-grasp/config/2026-10-12_wrist_charuco_5method.json
  grasp_convention: flange_camera_xyzw
  servo_calib_json: /home/yx/yx/panda_ws/src/whole-grasp/config/2026-10-12_wrist_charuco_5method.json
  servo_convention: link7_cam
  servo_mount_frame: feedback_link7
```

同一个 `T_flange_camera` 在抓取模块中使用 `flange_camera_xyzw` 命名；当前伺服坐标链把同方向矩阵称为 `link7_cam`，并挂载到 `feedback_link7`。接入后必须先进行无物体、低速、可随时急停的坐标方向检查，确认相机坐标中的前后、左右、上下变换到机器人 base 后方向正确，再运行抓取或真人手跟踪。

`tools/verify_handeye_aruco_consistency.py` 仍可作为额外的单 ArUco 交叉检查工具，但它不是新 ChArUco 训练/验证流程的一部分，也不能替代上述独立验证集。

---

<a id="src-issue--3-重新训练-yolo-模型"></a>

#### 3. 重新训练 YOLO 模型

<a id="src-issue--必须训练分割模型"></a>

##### 必须训练分割模型

当前抓取代码在 `real_nero_grasp/perception.py:106-180` 中读取 `result.masks`，目标点云由实例 mask 截取。因此应训练 YOLO instance segmentation，而不只是目标检测框模型。

当前环境已经安装：

```text
ultralytics 8.4.150
```

当前基础权重是：

```text
models/yolo26m-seg.pt
```

<a id="src-issue--数据目录"></a>

##### 数据目录

建议建立独立数据集目录：

```text
datasets/whole_grasp_v1/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── data.yaml
```

`data.yaml` 示例：

```yaml
path: /home/yx/yx/panda_ws/src/whole-grasp/datasets/whole_grasp_v1
train: images/train
val: images/val

names:
  0: cup
  1: bottle
  2: can
```

每张图对应一个同名 `.txt` 标签。分割标签格式是：

```text
class_id x1 y1 x2 y2 x3 y3 ...
```

坐标必须归一化到 `[0, 1]`，轮廓点应沿物体可见边缘排列。不能只提供 `xywh` 检测框标签。

<a id="src-issue--数据采集与划分建议"></a>

##### 数据采集与划分建议

- 使用最终要部署的腕部 D435 拍摄。
- 包含不同距离、角度、光照、桌面、遮挡和背景。
- 包含空桌面和容易误检的负样本。
- 同一段视频的相邻帧不要同时分到 train 和 val，否则验证结果会虚高。
- 验证集应包含真正没见过的场景和摆放方式。
- 如果训练 visible mask，只标可见轮廓。
- 如果训练 amodal 模型，必须单独建立数据集并标注被遮挡部分的完整轮廓，通过 `--amodal-weights` 接入，不能与 visible 标签混用。

<a id="src-issue--微调训练"></a>

##### 微调训练

```bash
cd /home/yx/yx/panda_ws/src/whole-grasp
conda activate grasp_yolo26

yolo segment train \
  model=models/yolo26m-seg.pt \
  data=datasets/whole_grasp_v1/data.yaml \
  epochs=150 \
  imgsz=640 \
  batch=8 \
  device=0 \
  workers=4 \
  project=runs/segment \
  name=whole_grasp_v1
```

如果显存不足，先把 `batch=8` 改为 `4` 或 `2`，不要先降低图像尺寸，因为小物体的 mask 边缘会明显受影响。

<a id="src-issue--验证"></a>

##### 验证

```bash
yolo segment val \
  model=runs/segment/whole_grasp_v1/weights/best.pt \
  data=datasets/whole_grasp_v1/data.yaml \
  imgsz=640 \
  device=0
```

除了 box/mask mAP，还应人工检查：

- mask 是否覆盖完整物体；
- 是否把桌面包含进 mask；
- 遮挡情况下 mask 是否跳到邻近物体；
- 相邻物体是否错误合并；
- 连续视频中的 mask 是否稳定。

<a id="src-issue--不连接机械臂的-d435-测试"></a>

##### 不连接机械臂的 D435 测试

```bash
python scripts/test_D435i.py \
  --weights runs/segment/whole_grasp_v1/weights/best.pt \
  --target-class cup
```

也可以测试保存过的 RGB-D：

```bash
python tools/test_d435i_grasp_pointcloud.py \
  --capture-dir <某次包含color.png/depth_m.npy/capture_meta.json的目录> \
  --output /tmp/whole_grasp_yolo_probe \
  --yolo-weights runs/segment/whole_grasp_v1/weights/best.pt \
  --target-class cup \
  --view
```

<a id="src-issue--接入抓取"></a>

##### 接入抓取

先不要覆盖原来的权重，显式传入新权重：

```bash
bash scripts/run_grasp_safe.sh \
  --yolo-weights /home/yx/yx/panda_ws/src/whole-grasp/runs/segment/whole_grasp_v1/weights/best.pt \
  --target-class cup \
  <其余原有参数>
```

确认实机数据稳定后，再将最终权重复制到 `models/` 并修改默认路径。

---

<a id="src-issue--4-ctrlc-后抓取保持使能但伺服掉使能"></a>

#### 4. Ctrl+C 后抓取保持使能，但伺服掉使能

<a id="src-issue--根因"></a>

##### 根因

抓取部分和伺服部分使用了两套退出机制。

抓取部分：

- `real_nero_grasp/arm.py:290-359` 会先确认轨迹停止；
- 必要时发送普通轨迹终止和当前关节保持；
- 最终 SDK `disconnect()` 不主动调用电机 `disable()`；
- 因此 Ctrl+C 后通常仍保持使能。

伺服部分：

- `servo_delivery.py:648-662` 捕获 Ctrl+C 后进入 `finally`；
- `finally` 无条件调用 `backend.disconnect()`；
- `control_backends/sdk_force_ctrl_backend.py:291-304` 的 `disconnect()` 调用 `NeroForceController.stop()`；
- `control_backends/force_ctrl/controller.py:274-349` 的 `stop()` 明确执行：停止 MIT 线程、`robot.disable()`、断开连接。

所以伺服 Ctrl+C 掉使能是当前代码的确定行为，不是偶发现象。

<a id="src-issue--不能采用的最小改法"></a>

##### 不能采用的最小改法

不能简单删除 `backend.disconnect()`。伺服阻抗依赖 200 Hz MIT 线程持续发送指令；Python 进程退出后线程消失，如果没有先把控制权交回固件位置模式，机械臂可能失去稳定保持。

也不能在 Ctrl+C 时仅调用 `disable_cartesian_impedance()`，因为当前该函数会退回 `kp=0` 的零重力/阻尼命令，负载下可能下沉。

<a id="src-issue--正确方案增加保持使能退出通道"></a>

##### 正确方案：增加“保持使能退出”通道

建议新增两个明确区分的方法：

```text
disconnect_disable()       # 现有行为：停止、掉使能、断开
hold_enabled_disconnect()  # Ctrl+C：交回固件位置保持、保持使能、断开
```

`hold_enabled_disconnect()` 应在 `NeroForceController` 内完成以下原子化流程：

1. 停止接受新的视觉目标。
2. 读取新鲜、有限的 7 轴关节角 `q_hold`。
3. 在 MIT 线程仍工作时，将目标切成当前关节位置保持，速度和目标 twist 清零，并确认连续若干周期稳定。
4. 停止 MIT 线程并确认线程已经退出；如果线程无法退出，沿用当前电子急停逻辑。
5. 使用底层 `pyAgxArm` 驱动切回 normal/joint position 模式。
6. 向固件发送 `move_j(q_hold)`，即“在当前位置保持”，不能发送旧目标。
7. 读取关节使能状态并确认仍使能；读取数个关节反馈确认没有继续运动。
8. 只断开 CAN/SDK 通信，不调用 `robot.disable()`。
9. 任一步骤无法确认时，回退到现有 `stop()`：宁可掉使能/急停，也不能假装保持成功。

建议修改位置：

- `control_backends/force_ctrl/controller.py`
  - 新增 `stop_keep_enabled()`。
- `control_backends/sdk_force_ctrl_backend.py`
  - 新增 `hold_enabled_disconnect()`，调用 controller 的新方法。
- `servo_delivery.py`
  - `KeyboardInterrupt` 路径调用 `hold_enabled_disconnect()`；
  - `finally` 需要知道清理已经完成，不能再次调用普通 `disconnect()`；
  - 正常结束、Ctrl+C、普通异常、fatal safety 分成明确策略。

推荐策略表：

| 退出原因 | 处理方式 |
|---|---|
| Ctrl+C，反馈正常 | 固件当前位置保持，保持使能，然后断开 |
| 正常完成递送 | 根据实验需求选择保持使能或正常 disable，必须显式配置 |
| 相机丢失/普通可恢复异常 | 停止目标更新并保持最后安全目标；退出时尝试当前位置保持 |
| 关节反馈失效、MIT 线程故障、越限、控制不稳定 | 保留现有 fail-closed：电子急停/disable |

同时应处理 `ServoDeliveryNode._shutdown()` 中直接调用 `backend.disconnect()` 的路径，避免它绕过新的退出策略。

<a id="src-issue--必须增加的测试"></a>

##### 必须增加的测试

单元测试：

- Ctrl+C 只调用 `hold_enabled_disconnect()`，不调用普通 `disconnect()`。
- 当前位置保持交接成功后，`disable()` 调用次数为 0。
- MIT 线程退出失败时必须调用电子急停。
- fatal safety 仍然调用电子急停/disable，不能被“保持使能”选项覆盖。
- 清理函数幂等，重复调用不会再次切控制模式。

实机测试顺序：

1. 无夹持物、低速、有人扶持/具备机械限位保护时测试。
2. 启动纯位置保持，不运行视觉跟踪，按 Ctrl+C。
3. 检查七轴使能状态、关节是否静止、是否存在旧目标恢复。
4. 再测试笛卡尔阻抗静止状态。
5. 最后才测试带负载和完整递送流程。

---

<a id="src-issue--5-重建效果不如原始版本是否因为相机去噪没有开启"></a>

#### 5. 重建效果不如原始版本：是否因为相机去噪没有开启

<a id="src-issue--当前事实"></a>

##### 当前事实

目前不能直接得出“相机去噪没开”的结论，因为当前代码已经有三层处理：

1. `cameras/realsense.py:59-68` 已将 D435 深度预设设置为 `high_density`。
2. `real_nero_grasp/cli.py:30-32` 默认在每个静止视角采集 7 帧深度，要求至少 5 帧有效，并用 4 mm temporal MAD 去除不稳定像素。
3. `real_nero_grasp/perception.py` 和 `depth_processing.py` 还包含目标点云统计离群点过滤、体素降采样以及小孔洞修复。

当前确实没有启用 librealsense 的：

- spatial filter；
- temporal filter；
- hole filling filter；
- disparity-domain filter chain。

同时也没有显式设置并记录：

- `emitter_enabled`；
- `laser_power`；
- 彩色自动曝光状态；
- 实际生效的全部深度传感器选项。

原始 `real-nero-grasp-main/graspnet_All/grasp.py` 只显式开启了彩色自动曝光，并没有发现 SDK 空间/时间深度去噪。因此“原始效果好”不一定来自 RealSense 深度滤波。

还有一个重要差异：

- 旧 `new/run_real_nero_safe.sh` 启用了 `--camera-self-mask`；
- 当前 `scripts/run_grasp_safe.sh:35` 明确使用 `--no-camera-self-mask`。

如果你所说的“重建差”包含夹爪/相机自身点云、近场鬼影或环境地图污染，这个差异可能比 SDK 去噪更直接。但固定 self-mask 必须与当前相机安装和分辨率吻合，不能未经预览直接打开。

<a id="src-issue--推荐诊断顺序"></a>

##### 推荐诊断顺序

<a id="src-issue--a-先固定其他变量做同姿态对照"></a>

###### A. 先固定其他变量做同姿态对照

在完全相同的机器人姿态、物体位置、光照和分辨率下保存：

- 原始单帧深度；
- 当前 7 帧 median/MAD 深度；
- `high_density`；
- `high_accuracy`；
- emitter/laser 显式开启后的结果；
- 可选 spatial filter 结果。

每组至少记录：

- 有效深度像素数量；
- 桌面平面 Z 标准差/MAD；
- 目标 mask 内深度 MAD；
- 目标边缘向背景泄漏的像素数量；
- 单视角点数和融合后点数；
- 多视角配准前后的 median/P95 残差。

<a id="src-issue--b-先显式控制并记录硬件选项"></a>

###### B. 先显式控制并记录硬件选项

在 `RealSenseCamera` 中增加可配置参数：

```text
camera_visual_preset = high_density | high_accuracy | default
camera_emitter_enabled = 0 | 1
camera_laser_power = 数值或 max
camera_enable_auto_exposure = 0 | 1
```

启动后读取实际值并写入每次 `capture_meta.json`。不能只调用 `set_option()` 而不记录最终值。

建议先比较 `high_density` 与 `high_accuracy`：

- `high_density` 通常保留更多点，但可能增加边缘飞点；
- `high_accuracy` 点更少，但物体表面和边界可能更干净。

抓取重建并不一定是点越多越好。

<a id="src-issue--c-再试-sdk-后处理不要一次全开"></a>

###### C. 再试 SDK 后处理，不要一次全开

推荐逐项 A/B：

1. raw；
2. raw + spatial；
3. raw + spatial + temporal；
4. raw + spatial + temporal + hole filling。

注意：

- temporal filter 在相机或物体运动时可能产生残影。当前腕部相机会移动，因此只能在机器人完全静止后的帧序列中使用并重置滤波历史。
- spatial filter 会平滑物体边缘，可能把桌面深度带进目标 mask。
- librealsense hole filling 可能跨越目标边界，不能替代当前只在目标 mask 内填小孔的保守逻辑。
- 不建议一开始使用 decimation filter，因为会降低小物体和边缘的空间分辨率。

<a id="src-issue--d-检查不是相机去噪的其他原因"></a>

###### D. 检查不是“相机去噪”的其他原因

优先排查：

1. 新旧手眼标定误差，尤其是旋转误差；
2. 当前 640×480 是否低于原实验使用的分辨率；
3. 多视角运动结束后是否真正静止再采集；
4. YOLO mask 是否比原模型更松或包含桌面；
5. `--camera-self-mask` 的差异；
6. target outlier filter、voxel size 是否与原版相同；
7. 多视角配准/ICP 是否拒绝了本应接受的视角，或错误接受了差视角；
8. D435 发射器是否被其他相机红外干扰。

<a id="src-issue--建议实现"></a>

##### 建议实现

1. 给 `cameras/realsense.py` 增加相机控制参数和 raw/filtered 双路保存。
2. 给 `cameras/options.py` 和 `config/pipeline.yaml` 增加对应配置。
3. 在 `capture_meta.json` 保存全部实际相机设置和滤波链。
4. 新增相机-only A/B 工具，不连接机械臂，只比较固定场景的深度质量。
5. 验证指标通过后再把滤波接入正式抓取；不要直接修改正式流且只凭肉眼判断。

<a id="src-issue--临时检查命令"></a>

##### 临时检查命令

可先使用现有相机-only 工具查看当前点云，不连接机械臂：

```bash
python tools/test_d435i_grasp_pointcloud.py \
  --output /tmp/d435_current_probe \
  --width 640 \
  --height 480 \
  --fps 30 \
  --warmup 30 \
  --yolo-weights models/yolo26m-seg.pt \
  --target-class cup \
  --view
```

如果目标类别不是 `cup`，替换为实际类别。每次 `--output` 必须使用新的不存在目录。

---

<a id="src-issue--推荐处理顺序"></a>

#### 推荐处理顺序

1. 先实测并修正 `TABLE_Z`，因为它影响所有抓取安全检查。
2. 重新标定腕部相机，并用独立验证集验收。
3. 用相同标定与固定场景做深度/重建 A/B，对比后再决定是否增加 SDK 滤波。
4. 训练并离线验证新的 YOLO-seg 模型，再接入点云测试。
5. 最后实现伺服 Ctrl+C 的保持使能交接，并严格按无负载到有负载的顺序测试。



</details>

<details>
<summary>待解决问题记录(OPEN ISSUES)（原记录）</summary>

<a id="src-open-issues"></a>

### 待解决问题记录(OPEN ISSUES)

原文件：`OPEN_ISSUES.md`。记录日期、结论和证据范围按原文保留。

<a id="src-open-issues--待解决问题记录open-issues"></a>


> 建档:2026-09-21 / 最近校对:2026-09-22 晚
> 场景:真机单次抓取,目标 = 薯片筒(Pringles 罐),命令带 `--target-class bottle`
> **处理约定(用户 2026-09-22):先把最基本流程跑通,再按编号逐个处理。本文件只记账,不在本轮改代码。**
> 解决一个,把对应状态改成 ✅ 并补一行结论。

<a id="src-open-issues--0-实机-run-观察"></a>

#### 0. 实机 run 观察

| run | 首帧识别 | 目标选择 | 运动结果 |
| --- | --- | --- | --- |
| `2026-09-20_20-09-14_855909` | overlay `scissors 0.52`(罩住筒+茄子),无 bottle | 过滤后 `instances=0` → 点像素 → `manual` | 未进入抓取 |
| `2026-09-20_20-16-47_941799` | overlay `bottle 0.48` + `dining table 0.26` + `donut 0.44` | 按 bottle 自动选中 | 成功进入抓取 |
| `2026-09-21_22-43-50_647134` | overlay `bottle 0.49`(筒)+ `spoon 0.40`(茄子) | 按 bottle 自动选中 | 中心位停滞 5.12° → 普通停未确认 → 电子急停 |
| 2026-09-21 晚(侧视去程) | 同上场景 | bottle 自动选中 | 侧视去程停滞 8.77° → 普通停确认成功、无急停 |
| `2026-09-22_14-14-15_001581` | `instances=0` → 点选 `manual` | 中心观察到位;侧视 45° 去程到位(0.6mm/1.44°) | 侧视 `keep=False`;回程 28.7mm < 30mm → `active_view_unsafe`,臂停侧视 |
| `2026-09-22_14-28-43_462470` | `manual` | 已进入抓取 candidate6 | 预抓取到位;接近段运行时 `finger+1` 0.8mm < 5mm → 普通停,未闭爪 |
| 伺服 `--phase servo`(无 `--execute`) | — | FakeBackend 全零关节 | 检测通了;随后 `Rejecting target jump` 0.14→0.34 m(预期,非崩) |

补充事实:

- `instances=0` 是**过滤后**的计数(conf + 类名两道过滤);`yolo_instances.png` 画的是**过滤前**的全部检出,两者语义不同。
- `manual` 是点像素路径写死的标签,下游一律当作"无类别身份"。
- 侧视 overlay 里出现 `hot dog 0.39` / `spoon 0.40` 是**未过滤显示**,不是被选中的目标;但 `manual` 目标在侧视会**无条件**抛"匹配失败"(逻辑洞,见 P3)。
- 清障重识别(P4)当前**测不到**:命令未开 `--enable-clear-obstacle`。
- **停滞稳定复现,急停不是**:第三次同样停滞但普通停确认成功。

<a id="src-open-issues--1-问题清单总表"></a>

#### 1. 问题清单(总表)

| 编号 | 问题 | 影响 | 状态 |
| --- | --- | --- | --- |
| P1 | `--target-class bottle` 过滤后 `instances=0`;模型对该筒的类名**不稳定** | 偶尔选中、偶尔选不到 | ✅ 现象确认(2026-09-22 校对) |
| P2 | 点选后实例 `label="manual"`,类别身份丢失 | 身份链断点:侧视 `target_class=None`、清障重识别丢 reference mask | ✅ 确认(降级:服务融合,不是当前 abort 原因) |
| P3 | 侧视在 manual 时不按类别过滤,overlay 混入 `hot dog 0.39`/`spoon 0.40` | 观察干扰;**另有逻辑洞:manual + 有检出 → 必抛匹配失败** | ✅ 确认 |
| P4 | `manual` 目标在清障后无法按类别重新检测 | 当前命令**未开** `--enable-clear-obstacle`(默认关)→ 测不到 | ⏸ 暂缓 |
| P5 | 观察位停滞停在目标外几度;**停滞与急停是两件事** | 停滞稳定复现;急停取决于停确认窗口是否撞上暂态 | ✅ 确认(两次停滞:5.12° / 8.77°) |
| P6 | 停滞分支只打范数不打 7 轴分量与 current_joints;停确认只打末值 | 事后无法判断是 J6 贴限位、整臂提前结束还是停机暂态 | ⬜ 待补日志(优先级 1) |
| P7 | NBV 快路径"找到 1 个 ok 就停",`min_valid_candidates=8` 走不到 | 只剩最差候选:单轴 30.2°、J6 限位裕度 1.97° | ✅ 确认(硬门之一) |
| P8 | 侧视去程是单条 30° move_j(返回按 10° 切) | 七轴不同步 + 贴限位 → 收尾差;两层重发都不覆盖 | ✅ 确认 |
| P9 | 观察运动失败被包成 `ControlledMotionStopTriggered`(继承 `SafetyStopTriggered`) | active_view 的"换候选/回中心"分支接不到 → 整场判死 | ✅ 确认(硬门之一) |
| P10 | 返回地图自滤用中心关节,侧视夹爪点变假障碍 | 侧视并图后 `self_filter removed=0`;12.2mm / 28.7mm 撞 30mm 门槛 | ✅ 确认;2026-09-22 再次挡住回中心 |
| P11 | `keep=False` 的侧视仍用新点云否掉已验证回程 | 质量不合格本不融合,却把 129.8mm 旧回程作废,臂停侧视 | ⬜ 待处理 |
| P12 | OpenCV≥4.7 无 `estimatePoseSingleMarkers`,放码后异常急停 | 伺服一见到码就崩;diff 已给用户自改 | ⬜ 用户自改中 |
| P13 | 检测异常冒泡到 `emergency_stop`;丢目标日志刷屏 | 检测失败应保持阻抗,不应急停 | ⬜ 与 P12 一起 |
| P14 | 桌面降到与基座齐平后抓取偏浅 | `min_tcp_z=table_z+0+tool_bottom_offset`;0.02→0.01 仍浅 | ⬜ 待处理(参数) |
| P15 | `run_grasp_safe.sh` 默认 validation-first,实际只抬 ~4.5cm | `--lift-height 0.12` 走不到;抬升用 `GRASP_VALIDATION_LIFT_HEIGHT` | ⬜ 待处理(参数) |
| P16 | 初始张爪卡在 65mm,目标 85mm | 采图前退出;硬件卡滞/指间有物 | ✅ 现象确认(现场处理) |
| P17 | 抓取接近段运行时 0.8mm 停,**因此从未发闭爪** | 闭爪只在接近到位且 `grasp_close_pose_ready` 之后;接近被停则后续全跳过 | ⬜ 待处理;2026-09-22 15:49 再发 |
| P18 | 离线伺服 `Rejecting target jump` | FakeBackend 关节全零 + 手持码晃动;检测链已通 | ✅ 预期行为,不挡真机 |
| P19 | 侧视回中心 TCP z 掉到规划地板以下,运行时停 | 规划按关节直线只许比侧视起点低 2mm;真机 `move_j` 七轴不同步,实际掉 10mm+ | ⬜ 待处理(active-view 回程硬门) |
| P20 | 交接后伺服能动但不灵敏,终端几乎无状态 | `pipeline.yaml`/`servo_cli` 线速度 0.03m/s、关节 0.06rad/s,比 Visual Servo execute 的 0.35/0.15 小一个数量级;无逐帧误差打印 | ⬜ 待处理(参数+日志) |
| P21 | 腕部 D435 `VIDIOC_S_FMT errno=5` 打不开 | 抬升后交接会急停;USB 卡死后**下一轮首帧采集**也会在张爪后同样报错退出 | ⬜ 待处理 |
| P22 | 交接/急停时夹爪松开、末端反复 | 抓取 SDK `disconnect` 未把闭爪保持交给 MIT;相机异常走 `emergency_stop`;接触力仅 0.5N | ⬜ 待处理 |

**当前挡住"基本流程跑通"的:** P19/P10/P11(侧视回中心 TCP 掉高度或间隙) → 若绕过 active-view 则 P17(接近段运行时碰撞)。P14/P15 影响抓稳和抬升高度。P12 挡住放码后的伺服。其余记账,流程跑通后再逐个处理。

---

<a id="src-open-issues--p1首帧-instances0"></a>

#### P1:首帧 `instances=0`

**现象**
日志 `[yolo] instances=0 overlay=<run_dir>/yolo_instances.png`。

**含义(已确认)**
`instances` 是经两道过滤后的列表,不是 YOLO 原始检出数:

- `conf >= --yolo-conf`(默认 0.25)
- `_class_matches(label, --target-class)`:归一化后相等,或互相包含

所以 `instances=0` 只说明"没有任何检测的类别名能匹配 bottle",不代表画面里没有物体。

**结论(2026-09-22 校对):不是"模型永远认不出筒",而是 COCO 类名不稳定**

三次同场景的 overlay 证据(全部来自 `yolo_instances.png`,即过滤前的原始检出):

| run | overlay 上的检出 | 结果 |
| --- | --- | --- |
| `2026-09-20_20-09-14_855909` | `scissors 0.52`(一个大框罩住筒+茄子),无 bottle | → `instances=0` → 点像素 → `manual` |
| `2026-09-20_20-16-47_941799` | `bottle 0.48` + `dining table 0.26` + `donut 0.44` | → 按 bottle 自动选中 |
| `2026-09-21_22-43-50_647134` | `bottle 0.49`(筒)+ `spoon 0.40`(茄子) | → 按 bottle 自动选中 |

所以 P1 的处理方式是"**提高一次命中的概率**",而不是"修一个必然失败的 bug":
不要指望固定一个类名永远稳定,身份判定要走 P2/B 方案的几何弱约束路线。

**代码位置**

- 过滤逻辑:`real_nero_grasp/perception.py:94`(`_class_matches`)、`perception.py:163-166`
- 原始 overlay:`real_nero_grasp/perception.py:142`
- 打印:`real_nero_grasp/perception.py:617`(首帧)、`:1908`(侧视)
- 相关参数:`real_nero_grasp/cli.py:79`(`--target-class`)、`:88`(`--yolo-conf`)

**候选方案(2026-09-22 修订)**

- [ ] 方案 A2:降低 `--yolo-conf`(如 0.15),让低分 `bottle` 存活(成本最低,可先做)
- [x] ~~方案 A1:用 overlay 上的真实类别当 `--target-class`~~ —— 类名本身就不稳定(scissors / bottle / spoon 换来换去),不解决根本问题
- [x] ~~方案 B:用 `--select-target` 点 mask~~ —— **救不了 `instances=0`**:可点的实例列表已经被 `--target-class` 过滤过了,列表空了只能点像素 → 还是 `manual`(见 P2)

**验证标准**

- [ ] 连续 3 次同场景首帧,至少 2 次能自动命中;否则走"未过滤 mask 点选"(见 P2 新方案)

---

<a id="src-open-issues--p2点选后标签变成-manual"></a>

#### P2:点选后标签变成 `manual`

**现象**
点选薯片筒后,实例字典为 `{"label": "manual", "score": 1.0, ...}`。

**含义(已确认)**
`manual` 不是 YOLO 类别,而是"用户点出来的、没有语义标签"的标记。做法是:取点击像素的 3D 点为球心,`--manual-radius`(默认 0.045 m)为半径取局部点云;`score=1.0` 是写死的。

**触发路径**

- 显式:`--manual-click-only`,或 `--target-prompt` 里输入 `POINT`/`manual`
- 隐式(本次):过滤后实例为 0 → 点像素回退

**代码位置**

- 点选生成实例:`real_nero_grasp/perception.py:713-732`(label 写在 `:726`)
- 点击未命中任何 mask 时的回退:`perception.py:679-681`

**下游影响(这是 P3/P4 的根因)**

`{"", "manual", "unknown", "target"}` 被当作"无类别身份":

- `real_nero_grasp/perception.py:1754-1770` `_active_view_second_capture_args` → 侧视 `target_class=None`、`manual_click_only=True`
- `real_nero_grasp/perception.py:260` `label_is_specific` → 重识别不做类别过滤
- `real_nero_grasp/perception.py:1699-1701`、`:1718-1721` `recapture_original_target_after_clear` → 丢掉 reference mask、`target_class=None`

**候选方案(2026-09-22 修订:见第 6 节"身份链方案")**

- [x] ~~方案 1:改用 `--select-target` 点 YOLO mask~~ —— **救不了 `instances=0`**,列表已被过滤空(见 P1)
- [ ] 方案 2:点选时同时保留"请求的类名"(`requested_target_class`)与所选 mask 的真实标签:
      - 点到 YOLO mask → 用该 mask 的真实标签(可能是 scissors/cup),另存请求的 `bottle`
      - 点到空白 → 用局部球点云,但 `class_label` 仍写请求类名
- [ ] 方案 3:侧视继续沿用 3D 中心对齐(`active_strict_target_identity` 的距离判定),类名只做软约束,对不上再投影
- [ ] 方案 4:接受 `manual`,但明确记录"几何匹配"的行为边界与风险,并加强几何校验

**验证标准**

- [ ] 点选后实例带有可用的类别信息(真实标签或请求类名),不再只有 `manual`
- [ ] 侧视不再因 `manual` 无条件抛 `no YOLO instance matched`

---

<a id="src-open-issues--p3侧视不过滤类别出现-hot-dog-039"></a>

#### P3:侧视不过滤类别,出现 `hot dog 0.39`

**现象**
侧视日志/overlay 中出现茄子被检成 `hot dog 0.39`,而不是 bottle。

**含义(已确认)**
因为首帧目标标签是 `manual`,侧视的 `target_class` 被设为 `None`,该分支下不做类别过滤,于是 YOLO 返回全类别列表,茄子被误分类为 `hot dog` / `spoon` 只是"未过滤的候选",不代表它被选中;那次真正的目标是投影球回退的结果。

**逻辑洞(2026-09-22 新增,比 overlay 显示更重要)**
`perception.py:1913-1997`:当 label 是 `manual` 时,"按类名匹配"的整段被跳过,`chosen` 保持 `None`,而下面又无条件 `raise RuntimeError("no YOLO instance matched the first-view target label")`。
所以 **只要侧视 YOLO 检出任意实例,点选目标就必然抛这个"匹配失败"**,然后才回退到投影中心。
→ 也就是说:只要目标是点选来的,侧视"匹配失败"几乎 100% 发生,与 YOLO 检出了什么无关。

**代码位置**

- 侧视 yolo 分支:`real_nero_grasp/perception.py:1902-1913`
- 类别排除集合与无条件 raise:`perception.py:1913-1997`(raise 在 `:1994-1997`)
- 回退顺序:`perception.py:2007-2042`
- 参数:`real_nero_grasp/cli.py:162`(`--active-target-reselect`,默认 `yolo`)、`:163`(`--active-yolo-fallback`,默认 `projected`)

**候选方案(2026-09-22 修订)**

- [ ] 方案 1(必须):修掉逻辑洞 —— 无类别时**不要进"按类名匹配"再无条件 raise**,应直接走"3D 中心对齐 → 失败再投影"
- [ ] 方案 2:日志里的 `instances=` 保持"过滤后数量"语义,overlay 可以继续画全部检出(避免把未过滤候选误读成选中目标)
- [ ] 方案 3:修好 P2 后,侧视恢复按类别过滤,此问题自然消失

**验证标准**

- [ ] 点选目标时侧视日志不再出现 `no YOLO instance matched the first-view target label`
- [ ] 侧视能按 3D 中心对齐到同一目标(或明确走投影回退并打印原因)

---

<a id="src-open-issues--p4manual-目标在清障后无法按类别重新检测"></a>

#### P4:`manual` 目标在清障后无法按类别重新检测

**状态:⏸ 暂缓** —— 当前运行命令**没有 `--enable-clear-obstacle`**(默认关闭,`cli.py:332` 的 `--clear-largest-visible-fallback` 也需显式开启),清障与清障后重识别这条链现在根本走不到,**测不到也就无法验证**。

**现象(代码层面成立)**
清障后重识别会退化为纯几何匹配;`manual` 情况下不会重新检测 bottle,而是再次要求人工点击。

**含义(已确认)**
`recapture_original_target_after_clear` 对 `manual` 标签会丢掉 reference mask 并把 `target_class` 置空;重识别函数也只按 mask IoU + 中心距离匹配,没有类别约束。

**代码位置**

- `real_nero_grasp/perception.py:1699-1701`、`:1718-1721`(`recapture_original_target_after_clear`)
- `real_nero_grasp/perception.py:259-266`(`label_is_specific`,重识别不做类别过滤)

**风险**

- [ ] 场景里有多个大小相近、位置相近的物体时,存在认成另一个物体的风险。
- [ ] 清障结束后需要重新人工点击,流程中断。

**候选方案(2026-09-22 修订)**

- [x] ~~方案 1:优先修 P1/P2~~ —— 身份链修好后 P4 会跟着改善,不需要单独做
- [ ] 方案 2:为重识别加入"几何 + 颜色/点云统计"的一致性约束(**等身份链修好、有现场数据后再评估**)
- [ ] 方案 3:对 `manual` 目标禁用清障后自动重新关联,改为显式要求人工确认(安全优先,可作兜底)

**结论**:先不做;等开启清障功能、并跑通 active-view 之后再回来。

**验证标准**

- [ ] 清障后能自动认出原目标,或明确、可控地要求人工确认。

---

<a id="src-open-issues--p5观察位停滞未到位与电子急停"></a>

#### P5:观察位停滞(未到位)与电子急停

> **重要澄清(2026-09-22)**:停滞和急停是**两段独立的事**。
> - **停滞稳定复现**:两次都在目标外几度停住 —— 第一次中心位 `5.12°`(J6 为主),第三次侧视去程 `8.77°`。
> - **急停只是碰运气**:第三次同样停滞(8.77°),但普通停**确认成功**(`last_delta=0.071°`),没有急停。
> 所以"急停"取决于停确认窗口是否撞上停机暂态;"停滞"才是真正的硬问题。

**现象一:第一次中心位(2026-09-21,未进入抓取)**

| 量 | 值 | 含义 |
| --- | --- | --- |
| 预校验目标 | `[-7.71, 13.524, 0.146, 66.429, 6.0, -30.37, 81.289]` deg | 路径检查已通过 |
| 最大关节步 | 17.35°(几乎全部来自 J6) | 规划认为可执行 |
| 到位判定 | `joint_err=5.12°`,`last_delta=0.005°` | 已经几乎不动,但离目标超过 5° |
| 法兰误差 | 位置 21.6mm,姿态 13.34° | 不是阈值误报,是真的没到 |
| 普通停 | 末值 `last_delta=0.118°`,1.0s 内未凑满连续 3 次 | 普通终止未确认静止 |
| 结果 | `electronic_emergency_stop` | 程序按 fail-closed 退出 |

**现象二:第三次侧视去程(2026-09-21 晚)**

| 量 | 值 | 含义 |
| --- | --- | --- |
| 停滞残差 | 8.77° | 同样是"走到附近停住" |
| 普通停 | `last_delta=0.071°`,确认成功 | **没有急停** |
| 后果 | 臂停在侧视中途 | 后续流程无法继续(见 P9) |

**链路(代码位置)**

1. 中心位由预校验关节目标规划并下发:
   `active_view.py:2453-2488`(逐 roll 规划)→ `active_motion.py:321-329`(`{label}_direct` 阶段)
   → `execution.py:183-204`(`move_flange_pose(..., planned_joint_target=...)`,失败时先请求普通停)
2. 到位/停滞判定 `arm_execution.py:568-597`:
   - 到位:`‖wrap(q−q*)‖₂ ≤ --move-joint-tol`(默认 2.0°,`cli.py:914`)
   - 停滞:距下发 ≥ `--move-stall-grace`(1.0s)+ 连续 `--move-stall-confirm-samples`(5)次 `max|Δq| ≤ --move-stall-delta-deg`(0.02°),且 `‖err‖₂ ≥ --move-stall-far-error-deg`(5.0°)
   - 注意两个阈值都是 **7 关节范数**,所以 5.12° 可能主要来自 J6 一个轴
3. 抛 `MotionNotReached`:`arm_execution.py:733-739`(先判关节,再判法兰位姿)
4. **两层重发都没有触发**:
   - 起始重发 `arm_execution.py:462-499`(要求朝新目标方向走出 ≥0.2°,本次已走 17.35°)
   - 迟发重试 `arm_execution.py:689-721`(要求从下发瞬间起位移 ≤0.5°,本次 17.35°)
5. 普通终止 `stop_policy.py:11-63` → `arm.py:355-422`(3 帧 `track_ctrl=0x06` + 速度设 0 + 以当前实测关节为 hold 目标;1.0s 内要求连续 3 次 Δq≤0.15°)
6. 未确认 → `arm.py:419-422` 抛错 → `stop_policy.py:54-63` 升级 `safe_stop` → 电子急停
7. 急停后 `_safety_stop_latched` 使本进程后续所有 move 被拒(`arm.py:149-161`),退出码 3

**根因(已确认)**

- **不是碰撞**:台面/运行期碰撞/力矩保护在等待循环里每个采样都在跑(`arm_execution.py:570-571`),两次的异常都没有出现。
- **控制器停在目标外几度**:预校验只保证"可达 + 不超限位 + 路径不碰撞",不保证伺服收尾精度;残差集中在单轴(第一次 J6)。
- **阈值错位**:到位公差 2° / 停滞远误差 5° / 实际残差 5.12°~8.77° → 构成"既不算到位、也不算没动"的夹缝。
- **两层重发之间的空档**:重发只覆盖"命令未生效"(位移 ≤0.5°),不覆盖"走了 17°/30° 再停住"。
- **停确认窗口偏紧(但第三次已能通过)**:1.0s 内要求连续 3 次 Δq≤0.15°;第一次撞上停机暂态失败,第三次成功。

**待确认(需要日志/实验,对应 P6)**

- [ ] `terminate_motion` 只打印最后一个 `last_delta` → 需要窗口内每采样 Δq
- [ ] 停滞分支只打印范数 → 需要 7 个关节分量,确认是 J6 贴限位还是整臂提前结束
- [ ] 停滞时刻的控制器状态(`motion_status`、joint limit 错误位)未记录 → 复用 `_arm_motion_status_snapshot`(`arm_execution.py:189`)

**候选方案**:见第 5 节"方案设计"(残差重试 + P7 源头治理)。

**验证标准**

- [ ] 5~9° 残差能自动补一次到位(不再需要人工干预)
- [ ] 仍然不到位的场景,按现有普通停流程处理,不引入新的危险路径
- [ ] 真正停不下来时仍能升级急停(fail-closed 不被破坏)

---

<a id="src-open-issues--p6判定分支的日志不足以定位原因"></a>

#### P6:判定分支的日志不足以定位原因

**现象**:停滞判定与停确认都只输出"最终数值",没有过程数据,事后无法区分故障形态。

**需要补的日志**

- [ ] `wait_until_joints_reached` 停滞分支(`arm_execution.py:581-587`):输出 7 个关节的误差分量 + `_arm_motion_status_snapshot`
- [ ] `terminate_motion`(`arm.py:391-422`):输出 1.0s 窗口内每个采样的 Δq(至少首 5 个与末 5 个)
- [ ] 到位成功时也输出一次各关节分量(便于对比正常收尾形态)

**验证标准**

- [ ] 复现同类故障时,日志能直接区分"控制器提前结束"与"停机暂态未收敛"

---

<a id="src-open-issues--p7nbv-快路径过早收兵硬门"></a>

#### P7:NBV 快路径过早收兵(硬门)

**现象**
`--active-nbv-fast-plan-candidates` 默认 8:快路径只检查信息分最高的前 8 个球面位置,只要其中**任意 1 个**可达就 `break`,跳过完整 IK 扩展;`--active-nbv-min-valid-candidates`(默认 8)因此永远走不到。

**证据(第三次 run)**
最终只剩 `nbv_090_orb30` 一个候选:单轴 **30.2°**、J6 限位裕度仅 **1.97°**(门槛 1.5°)。
→ 这个"最差姿势"就是 P8 那个 30° 大动作的来源。

**代码位置**

- 快路径预算:`real_nero_grasp/active_view.py:1671-1691`(`fast_plan_budget` / `desired_valid_viewpoints`)
- **提前退出**:`active_view.py:1812-1822`(`valid_viewpoints > 0` 就 break)
- "凑够数量才停"的分支:`active_view.py:1823-1828`(要求先处理完 `initial_plan_budget=32` 个,实际到不了)
- 参数:`real_nero_grasp/cli.py:175-180`

**候选方案(2026-09-22)**

- [ ] 方案 1(必须):快路径的退出条件改为"**凑不满 `desired_valid_viewpoints` 就不收兵**"(至少 >1,最好 ≥`min_valid_candidates`)
- [ ] 方案 2:候选准入加质量门槛 —— 优先**丢弃限位裕度 <8°、单轴步长 >25°** 的候选
- [ ] 方案 3:日志里打印"fast pass found N/M"与每个候选的 `jmax` / 限位裕度,便于事后判断

**验证标准**

- [ ] 日志中出现多个 `ok` 候选,且被选中的候选限位裕度明显大于 2°、单轴步长明显小于 30°

---

<a id="src-open-issues--p8侧视去程是一条-30-的-move_j硬门"></a>

#### P8:侧视去程是一条 30° 的 `move_j`(硬门)

**现象**
- **返回**路径会按 `--released-return-execution-waypoint-deg`(默认 10°)切成多个路点;
- **去程**(outbound)故意保持**单条指令**(`active_motion.py:350-356` 的注释:中心/外出观察动作维持"一条命令"语义)。

Nero 七轴不同步,贴限位时收尾差 → 直接落在 P5 的停滞判据里(1s 宽限 + 连续 5 次 Δq≤0.02° + 误差范数 ≥5° → 失败)。而两层重发只覆盖"命令没动"(位移 ≤0.5°),**走了 17°/30° 再停住不会重发**。

**代码位置**

- 去程不细分:`real_nero_grasp/active_motion.py:350-356`
- 停滞判据:`real_nero_grasp/arm_execution.py:568-597`
- 两层重发:`arm_execution.py:462-499`、`:689-721`

**候选方案**

- [ ] **只做对照实验**:给去程加一个可选的切路点参数(类似 `--active-center-subdivide-deg`),**不和残差重试/P7 绑在一起改**,否则分不清是哪条起作用
- [ ] 实验条件:同一摆放、同一目标,分别跑"单指令"和"切路点"各 2~3 次

**验证标准**

- [ ] 能给出对照数据:去程停滞次数、单轴最大步长、到位残差

---

<a id="src-open-issues--p9观察运动失败会把整场判死硬门"></a>

#### P9:观察运动失败会把整场判死(硬门)

**现象**
`execution.py:190-204` 把任何 `MotionNotReached` 包装成 `ControlledMotionStopTriggered`,而它**继承自 `SafetyStopTriggered`**(`types.py:41-46`)。

`active_view` 里"换下一个侧视候选 / 回中心"的分支只接 `MotionNotReached`(`active_view.py:3300`、`:3370`、`:3787`),**接不到这个包装后的异常** → 直接向上冒泡 → 臂停在侧视中途,抓取和伺服都不会开始。

**代码位置**

- 包装点:`real_nero_grasp/execution.py:190-204`
- 异常层级:`real_nero_grasp/types.py:38-46`
- 只接 `MotionNotReached` 的分支:`active_view.py:3300`、`:3370`、`:3787`

**候选方案**

- [ ] 方案 1:区分"可恢复的观察失败"与"终止性安全停止" —— 普通停**确认成功**后,允许 active_view 回中心或试下一个候选
- [ ] 方案 2:电子急停仍然只保留给"普通停确认失败 / 碰撞 / 力矩",语义不变
- [ ] 方案 3:回中心后要给出明确状态(用单视角点云继续,还是本场不抓)—— 见第 6 节待拍板问题 Q2

**验证标准**

- [ ] 侧视停滞 → 普通停确认 → **回中心**(或换候选)→ 流程继续,不再整场判死

---

<a id="src-open-issues--p10返回地图自滤用错关节暂非主因"></a>

#### P10:返回地图自滤用错关节(暂非主因)

**现象**
融合地图按每帧关节调用 `_active_motion_capture_base`;但返回重规划时把侧视点云并进地图后,**用中心位姿的关节滤了一次** → 侧视下的夹爪点被当成假障碍。

**现状**:第三次因为换了摆放 + 30° 视角刚好避开(52.7mm > 30mm 门槛),暂时不是主因,**但代码缺陷仍在**。

**代码位置**:`real_nero_grasp/active_view.py` 中返回路径的地图构建与 `_active_motion_capture_base` 调用点(做运动修复时顺手确认)。

**候选方案**

- [ ] 把返回并图改成使用每帧自己的 `_active_motion_capture_base`(已有函数),单独验证

**验证标准**

- [ ] 返回重规划不再出现由侧视夹爪产生的假障碍点

---

<a id="src-open-issues--p11keepfalse-的侧视否掉已验证回程"></a>

#### P11:`keep=False` 的侧视否掉已验证回程

**现象(`2026-09-22_14-14-15` → 侧视 `2026-09-22_14-16-13_069812`)**

- 去程 45° 到位(法兰 0.6mm / 1.44°)。
- 侧视质量 `med=0.0060m p95=0.0242m in1cm=0.621 keep=False`(投影球 80mm 深度杂)。
- 去之前回程已验证 **129.8mm ≥ 30mm**,切成 4 段。
- 采完仍用新点云重规划: `gripper_finger_+1` **28.7mm < 30.0mm**(差 1.3mm)。
- fail-closed:不准用旧回程,臂停侧视,`active_view_unsafe`,抓取禁止。

**含义**
质量不合格的帧本不进入融合,却改写了返回占用图。28.7 vs 30.0 也和 P10 自滤用错关节叠在一起。

**代码位置**
`real_nero_grasp/active_view.py` 侧视采集后 `keep=False` 仍走 `return_center_updated_scene`;失败则 `side_return_plan is None` 并 raise。

**处理方向(流程跑通后再做)**
`keep=False` 时执行去之前那条已验证回程,不要用新点云否决。不要把 30mm 降到 28mm。

---

<a id="src-open-issues--p12aruco-estimateposesinglemarkers-在新-opencv-上不存在"></a>

#### P12:ArUco `estimatePoseSingleMarkers` 在新 OpenCV 上不存在

**现象**
一放码(id=582)就:
`AttributeError: module 'cv2.aruco' has no attribute 'estimatePoseSingleMarkers'`
→ `run_servo_delivery` 的 `except Exception` → `backend.emergency_stop()`。

没码时只刷 `target lost`(检测返回 None)。有码才走进求位姿 API。

**代码位置**
- `targets/aruco_eye_in_hand_target.py:198-203`
- `servo_delivery.py:513-516`
- 标定脚本已用 `cv2.solvePnP`:`tools/calibrate_d435i_aruco.py:82,118`

**处理方向**
已给用户带行号的 diff(solvePnP 兼容 + 检测异常当丢目标)。用户自改,本仓库未动。

---

<a id="src-open-issues--p13检测异常急停--丢目标刷屏"></a>

#### P13:检测异常急停 + 丢目标刷屏

**现象**
检测路径未捕获的异常会急停整场。丢目标时 30Hz 打 `target lost; holding last impedance target`。

**代码位置**
`servo_delivery.py:414-422`(`_on_timer`);`_fail_closed` 仍留给内环/反馈/qdot。

**处理方向**
与 P12 同一 diff:try/except 当 `target=None`;lost 日志 1s 限频。

---

<a id="src-open-issues--p14桌面与基座齐平后抓取偏浅"></a>

#### P14:桌面与基座齐平后抓取偏浅

**现象**
旧桌高于基座时护栏碰不到。新桌与基座一样高后,闭合深度不够,物体抓不起来。

护栏(安全脚本):
```
min_tcp_z = table_z(0.0) + table_tcp_clearance(0.00) + table_tool_bottom_offset(0.02) = 0.02 m
```
TCP 不能低于桌面上 2cm。`--grasp-advance` 默认 0.015m。`TABLE_TOOL_BOTTOM_OFFSET=0.010` 试过仍浅。

**代码位置**
- `scripts/run_grasp_safe.sh:97` `--table-z`
- `collision.py:111-116` `table_guard_min_tcp_z`
- `cli.py:783` `--grasp-advance`

**处理方向(参数,不改默认语义)**
`TABLE_Z` 保持 0.0。继续降 `TABLE_TOOL_BOTTOM_OFFSET`(如 0.005)并加大 `--grasp-advance 0.030`。俯视时指尖离桌更近,需慢速看。

---

<a id="src-open-issues--p15validation-first-实际只抬-45cm"></a>

#### P15:validation-first 实际只抬 ~4.5cm

**现象**
想多抬一点。`run_grasp_safe.sh` 默认 `GRASP_VALIDATION_MODE=1` 且 `GRASP_VALIDATION_FIRST=1`,规划一做出 4.5cm 验证抬升就返回,`--lift-height 0.12` 走不到。

`2026-09-22_14-28-43`: grasp_tcp z=0.135, lift_tcp z=0.176(**+4.1cm**)。

**代码位置**
- `scripts/run_grasp_safe.sh:6-15,119-124`
- `grasp_planner.py:359-424`

**处理方向**
抬升用环境变量 `GRASP_VALIDATION_LIFT_HEIGHT`(脚本把 `--lift-height` 写在用户参数后面会覆盖命令行)。例如 `0.070`。完整 12cm 需 `GRASP_VALIDATION_FIRST=0`。

---

<a id="src-open-issues--p16初始张爪未到-85mm"></a>

#### P16:初始张爪未到 85mm

**现象**
命令 open 0.085m,反馈卡在 **0.0653m**,力为负,超时 `samples=0/2` → `GraspNotDetected: gripper failed to open before capture`。无急停。

**代码位置**
`session_control.py:194-236,310-312`

**处理方向**
现场:指间异物、手动扳开、再跑。不是规划问题。下一轮已张到 0.0847m 确认。

---

<a id="src-open-issues--p17抓取接近段运行时碰撞停当前抓取硬门"></a>

#### P17:抓取接近段运行时碰撞停(当前抓取硬门)

**现象(`2026-09-22_14-28-43_462470`)**

| 项 | 值 |
| --- | --- |
| 候选 | target_candidate6, `manual`, validation_only |
| pre / grasp / lift TCP z | 0.233 / **0.135** / 0.176 m |
| 预抓取 | 两段到位 |
| 接近段规划 | `target_approach` 最近 7.1mm,门槛 5.0mm |
| 运行时 | `gripper_finger_+1` **0.8mm**,要求 ≥5.0mm |
| 停法 | 普通停确认,无电子急停;未闭爪 |

规划按关节直线检查;Nero `move_j` 七轴不同步,7.1mm 裕度被吃到 0.8mm。闭合 z=0.135 已进入物体高度,这次主要是接近段擦环境,不是桌面 2cm 护栏。

**复现 2(`2026-09-22_15-49-25_396686`)**
candidate6 预抓取到位;接近段规划 **5.5mm**;运行时仍 **0.8mm** 停。用户问「为什么不闭合」:闭爪只在接近到位且 `grasp_close_pose_ready` 之后才 `slow close`。接近被停后日志写 `subsequent grasp/lift/place commands were skipped`,闭爪指令从未发出。

**代码位置**
运行时间隙监视(接近段 `phase=target_approach`);诊断 `runtime_collision_diagnostics.jsonl`。

**处理方向(流程跑通后再做)**
接近段规划裕度太小则换候选或切路点。不要把运行时 5mm 降到 0.8mm。

---

<a id="src-open-issues--p18离线伺服-jump-reject预期"></a>

#### P18:离线伺服 jump reject(预期)

**现象**
`--phase servo` 无 `--execute`:先 `target lost`,放码后 `Rejecting target jump: 0.14→0.34 m`。无 traceback、无急停。

FakeBackend 关节全零,基座系目标不可信;手持码超过 `max_target_jump=0.08m`(`pbvs_pose_servo.py:82,345-354`)就会拒帧。说明 **P12 求位姿已通**(若用户已打上 solvePnP)。真机 `--execute` 时码要停稳。

---

<a id="src-open-issues--p19侧视回中心-tcp-掉到规划地板以下"></a>

#### P19:侧视回中心 TCP 掉到规划地板以下

**现象(多次,最近 `2026-09-22_14-41-11`)**

规划阶段两个候选直接被拒:

- 回程采样 TCP z=0.3102m < 要求 0.3140m
- 回程采样 TCP z=0.3182m < 要求 0.3210m

第三个候选规划擦线通过(`stage_min_tcp_z` 间隙 1.9mm,要求 0)。去程到位后回程第 1/4 路点运行时:

```
strict_floor_violation=10.4mm extra_runtime_slack=8.0mm runtime_envelope_excess=2.4mm
```

普通停确认,无电子急停,整场结束。臂停在回程中途。

**机制**
回程地板 = **侧视起点 TCP z − 2mm**(`--active-direct-return-downward-tolerance`,默认 0.002)。
运行时额外再允许到总共低 10mm(`--active-direct-return-runtime-downward-tolerance` 0.010,其中 8mm 是 runtime slack)。
规划用**关节空间直线**采样 TCP z;Nero `move_j` 七轴不同步,实际 TCP 会在中段掉得更低。侧视法兰约 0.43m、中心约 0.49m,大关节行程(34°~43°)回中心时几乎必然下凹。

**代码位置**
- 地板定义:`active_motion.py:269-302`
- 规划拒绝:`collision.py:2206-2218`
- 运行时 slack:`runtime_safety.py:392-499`
- 参数:`cli.py:147-149`

**处理方向(流程跑通后再做;不改代码时可试参数)**
先抬再横移:`--active-direct-return-retreat-height 0.05`(默认 0)。不要先把 2mm/10mm 地板放宽当长期方案。

---

<a id="src-open-issues--p21抬升-success-后腕部相机打不开异常急停"></a>

#### P21:抬升 SUCCESS 后腕部相机打不开,异常急停

**现象**
接触确认 width≈69mm、力 0.5N;抬升法兰 z +70mm 到位;`grasp validation succeeded`。随后:

```
Emergency stop triggered
RuntimeError: Device disconnected. Failed to reconnect: xioctl(VIDIOC_S_FMT) failed, errno=5
RuntimeError: stop() cannot be called before start()
```

栈:`after_grasp_lifted` → `delivery_after_grasp` 先 `close_all()` 再 `handoff`(MIT 接管、抓取 SDK 断开)→ `run_servo_delivery` 里 `camera_for(args).read()` 重启 D435 失败。`except Exception` 调 `backend.emergency_stop()`。

**后续 run(张爪之后、YOLO 之前)** 同一错误出现在首帧采集:`perception.py` → `cameras/realsense.py:52 pipe.start(config)` → `xioctl(VIDIOC_S_FMT) errno=5`。这次无急停(还没进伺服)。说明上一轮 USB 异常后设备卡在坏状态,新进程 `start()` 也会失败。

**代码位置**
- `handoff/grasp_to_servo_handoff.py:129-139`(`close_all` 在交接前)
- `servo_delivery.py:514`、`:525-528`(任意异常急停)
- `cameras/realsense.py:54-61,91-96`(warmup 失败仍 `stop()`,USB 已掉则二次异常)

**处理方向**
相机启动失败应保持 MIT 位置+夹爪,不要急停。`close()` 在 `pipeline` 未成功 start 时不要 `stop()`。USB 掉线单独记,和视觉控制律无关。

---

<a id="src-open-issues--p22交接时夹爪松开末端反复"></a>

#### P22:交接时夹爪松开、末端反复

**现象(用户现场)**
已经夹住并抬升成功,抬升后/交接时夹爪突然松开,末端开始反复晃。日志里软件仍写 `gripper remains closed`,没有 `slow close` 的反向张爪命令。

**可能叠加的原因**
1. 交接 `arm.arm.disconnect()` 切断抓取驱动,MIT 侧没有立刻下发「保持当前宽度」;夹爪失令会松。
2. P21 相机异常立刻 `emergency_stop()`,MIT 刚接管就被急停,末端会抽动/反复。
3. 闭爪接触阈值 `|force|>=0.400`,命令力 0.500N(也是 `GRIPPER_MAX_FORCE`)。夹持很轻,抬升惯性也可能滑脱。

**代码位置**
`grasp_to_servo_handoff.py:111-126,65-75`;`servo_delivery.py` 异常急停。

**处理方向**
断开抓取 SDK 前,MIT 先对夹爪下发保持当前宽度/力。相机/检测失败保持阻抗,不急停(与 P13 同类)。接触力是否过小等有现场数据再评。

---

<a id="src-open-issues--2-复现步骤复现后补全"></a>

#### 2. 复现步骤(复现后补全)

> 目的:把本次问题稳定复现出来,再逐个解决。每次复现都记录 run 目录。

1. 环境:`conda activate grasp_yolo26`,确认 Orbbec 相机已发布,SDK 别名/标定文件路径正确。
2. 摆放:**孤立摆放优先** —— 薯片筒放桌面中央,减少旁边物体进入返回图(对应 P10 的规避条件):尽量不同时摆茄子。
3. 启动命令(补全与本次一致的其余参数)。**建议先加 `--no-active-multiview-gate`**,降低邻物干扰:

   ```bash
   bash scripts/run_grasp_safe.sh --calib-json <标定.json> --target-class bottle \
     --no-active-multiview-gate <其余参数与本次一致>
   ```

4. 记录首帧日志 `[yolo] instances=0` 或命中的类名、点选后的 `label=manual`、侧视 overlay 上的误检类别。
5. 记录 run 目录(已有三次现场数据):
   - `2026-09-20_20-09-14_855909` —— overlay `scissors 0.52` → instances=0 → manual
   - `2026-09-20_20-16-47_941799` —— overlay `bottle 0.48` → 自动选中(成功)
   - `2026-09-21_22-43-50_647134` —— overlay `bottle 0.49` + `spoon 0.40` → 自动选中
   - 第三次侧视去程停滞 8.77°(2026-09-21 晚,run 目录待补)
6. 若只想快速看模型的分类结果,不动机械臂:

   ```bash
   python3 scripts/test_D435i.py --weights models/yolo26m-seg.pt --target-class bottle \
     --yolo-conf 0.05 --max-depth 3.0 --save-dir captures/d435i_graspnet
   ```

7. 复现 P5(中心观察位 / 停机链)。目标是同一类**单关节大角度**观察动作(本次是 J6≈17.35° 的腕部 roll):

   - [ ] 先用 `--no-execute` 干跑一次,记录中心位预校验关节目标,尤其是 J6 的目标与步长
   - [ ] 再执行一次,记录:`[active_center_plan_direct][ik] joint_delta_deg`、到位判定、停滞判定数值
   - [ ] 记录 7 个关节的分量(不是范数),确认残差是否集中在 J6
   - [ ] 记录普通停窗口内的采样序列(需要先补 P6 的日志)
   - [ ] 记录是否出现 `[motion_stop]` / `electronic_emergency_stop` / 退出码 3

   命令模板:

   ```bash
   bash scripts/run_grasp_safe.sh --calib-json <标定.json> --target-class <实际类别> \
     --select-target <其余参数与本次一致>
   ```

8. 急停后的现场处理顺序(复现前先确认,避免二次风险):

   - [ ] 确认机械臂已静止、无悬空负载
   - [ ] 结束当前进程(已 latch,同进程无法再运动)
   - [ ] 清急停 / 重新 enable(必要时重新上电)
   - [ ] 重新运行前先 `--no-execute` 验证中心位目标仍然可达

<a id="src-open-issues--3-每次-run-的产物与检查点"></a>

#### 3. 每次 run 的产物与检查点

| 文件 | 用途 |
| --- | --- |
| `yolo_instances.png` | **过滤前**的原始检测 overlay,看真实类别与分数 |
| `selected_target_mask.png` / `selected_target_overlay.png` | 最终选中的目标 mask |
| `capture_meta.json` | 内参、序列号、时间戳 |
| `selected_grasp_pose.json` / `whole_workflow_motion_plan.json` | 抓取候选与运动计划 |

检查点清单(每次复现后勾选):

- [ ] 记录首帧 `instances=` 的数值,以及 `yolo_instances.png` 上筒的真实标签
- [ ] 记录最终选中实例的 `label`(是否 `manual`)
- [ ] 记录侧视 `instances=` 数值与其中的误检类别
- [ ] 记录是否走了 projected / click 回退
- [ ] 记录是否有 Same-class identity ambiguous / distance 超限的报错
- [ ] 记录中心位预校验关节目标与最大关节步(尤其 J6)
- [ ] 记录到位/停滞判定的关节分量,不只范数
- [ ] 记录普通停窗口的采样序列与是否升级急停
- [ ] 记录 NBV:fast pass 找到几个可达点、是否跳过 full expansion、候选的 `jmax` 与限位裕度
- [ ] 记录侧视去程单轴最大步长与到位残差(对照 P8)

<a id="src-open-issues--4-落地顺序"></a>

#### 4. 落地顺序

**先跑通基本流程(抓起并短抬升),再按编号改代码。** 跑通期间只用参数/摆放绕过,不在本轮改源码。

现场绕过(不改代码):

- 孤立摆放;必要时暂时去掉 `--active-view` 以绕过 P10/P11,先验证闭爪+抬升。
- `TABLE_Z=0.0`,`TABLE_TOOL_BOTTOM_OFFSET=0.005`,`--grasp-advance 0.030`(P14)。
- `GRASP_VALIDATION_LIFT_HEIGHT=0.070`(P15)。
- 张爪前确认夹爪空且能到 ~85mm(P16)。
- 伺服先 `--phase servo` 无 `--execute` 验检测(P18);真机放码要停稳。P12 需用户已打上 solvePnP。

流程跑通后再逐个改(建议顺序):

| 顺序 | 编号 | 怎样算过 |
| --- | --- | --- |
| 1 | P6 日志 | 停滞能看到 7 轴与停确认序列 |
| 2 | P11 | `keep=False` 走旧回程,臂能回中心 |
| 3 | P10 | 返回并图按侧视关节自滤 |
| 4 | P5/P9 | 残差重试;观察失败回中心,不整场判死 |
| 5 | P7 | NBV 多个 ok,限位裕度明显大于 2° |
| 6 | P17 | 接近段规划裕度不足则换候选/切路点,不再 7mm 擦线执行 |
| 7 | P12/P13 | 放码不急停;lost 限频 |
| 8 | P1–P3 | 身份链;侧视不再因 `manual` 必抛匹配失败 |
| 9 | P8 | 去程切路点对照 |
| 10 | P4 | 仅当开启清障后 |
| 11 | P14/P15 | 若参数已够用则关闭;不够再评默认值 |

**原则上不变的是**:
- 不把停滞远误差 5° 改到 8~10°(那是放宽"没到也算走完",会让 8.77° 这种真没到被当成成功,后面的 NBV/手眼会歪);
- 先不给观察动作单独的 joint tolerance;
- P4 清障重识别先不做(P4 未开启,且身份链修好后会跟着好)。

<a id="src-open-issues--5-方案设计残差重试与停确认窗口2026-09-22-定稿按此实施"></a>

#### 5. 方案设计:残差重试与停确认窗口(2026-09-22 定稿,按此实施)

> 目标:让"已经走到目标附近、只是停在几度外"的情况能自动补救;让"几乎停住"不被误判成"停不下来";同时**不削弱** fail-closed 原则。

<a id="src-open-issues--方案-a核心残差重试residual-retry"></a>

##### 方案 A(核心):残差重试(residual retry)

**问题**:现有两层重发都只覆盖"命令未生效"(位移 ≤0.5°),对"走了 17° 停在 5° 外"没有处理。

**位置**:`arm_execution.py:689-721`(late retry 之后,同一个函数 `move_flange_pose_ik_joint` 内)。

**触发条件(全部满足才重试)**

1. 等待返回的是**停滞**(不是超时)—— 需要让 `wait_until_joints_reached` 记录失败原因;
2. 残差 `‖wrap(q_now − q_target)‖₂ ≤ --move-residual-retry-max-deg`(取 **12°**:5.12° 与 8.77° 都在内;30° 这种半路大偏差不重试);
3. 本次命令**尚未用过**残差重试(每个目标最多 1 次);
4. 机械臂已静止(复用 `_wait_for_joint_settle` 的 pre-command settle 栅栏);
5. 用冻结的运行期碰撞上下文复核"当前 → 目标"路径(照抄 late retry 的 `validate_path` 调用方式,`arm_execution.py:488-496`)。

**安全约束(重要)**

- 重试的是**同一个已预校验目标**,不新增目标、不改目标;
- 熔断:重试后仍不到位 → 直接按原逻辑抛 `MotionNotReached`(不再重试第三次);
- 任何保护异常(台面/碰撞/力矩)照常抛出,不进入重试;
- 超时(还在动)不重试 —— 还在动就继续等,不打断。

**伪代码**

```python
if not joint_reached and current_joints is not None:
    reason = getattr(arm, "_last_wait_failure_reason", None)   # 新增
    residual = float(np.linalg.norm(wrap_angle_error(current_joints, q_target)))
    limit = np.deg2rad(max(float(getattr(args, "move_residual_retry_max_deg", 12.0)), 0.0))
    if (
        reason == "stalled"
        and residual <= limit
        and bool(getattr(args, "move_residual_retry", True))
        and not bool(getattr(arm, "_residual_retry_used", False))
    ):
        print(f"[{label}][residual-retry] stalled at joint_err="
              f"{np.rad2deg(residual):.2f}deg <= {np.rad2deg(limit):.2f}deg; "
              "resend the same prevalidated target once")
        arm._residual_retry_used = True
        send_joint_target(arm, q_target, args, f"{label}_residual_retry")
        joint_reached, current_joints, joint_err = wait_joints(
            arm, q_target, args, f"{label}_joint_after_residual_retry"
        )
```

**新增参数**

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--move-residual-retry` / `--no-move-residual-retry` | 开 | 总开关 |
| `--move-residual-retry-max-deg` | 12.0 | 允许重试的最大残差(7 关节范数) |

**测试**(加入 `tests/test_joint_command_retry.py`)

- [ ] 停滞 + 残差 5° → 重发一次并到位
- [ ] 停滞 + 残差 30° → 不重发
- [ ] 超时(非停滞)→ 不重发
- [ ] 已重试过一次 → 不再重发
- [ ] 重发前调用路径复核(冻结上下文)

<a id="src-open-issues--方案-b停确认窗口--只参数化默认先不动"></a>

##### 方案 B:停确认窗口 —— 只参数化,默认先不动

**背景**:`arm.py:391-422` 硬编码"1.0s 内连续 3 次 Δq ≤ 0.15°"。
第一次(中心位)撞上停机暂态失败并升级急停;**第三次(侧视去程)同样停滞但确认成功**(`last_delta=0.071°`)。

**决定(2026-09-22)**:先**只把三个量提成参数**,默认值保持 1.0s / 0.15° / 3 次不变 —— 避免用"放宽"掩盖真正停不住的情况。等 P6 过程日志到位后再决定是否改默认值。

**改法**

1. 三个量提成参数,由 `workflow.py:87-97` 构造 `RealNeroGraspArm(...)` 时从 args 传入;
2. 默认保持 `1.0s / 0.15° / 3 次`;
3. 预置 `--stop-stationary-grace`(暂态宽限,默认 0 先不生效),以及窗口/阈值参数,便于后续对照实验;
4. 输出窗口内每次采样的 Δq(见方案 D)。

**后续(只有再次出现急停才做)**:把窗口调到 2.0s 或启用 0.3s 暂态宽限,并用参数做对照实验。

**测试**(加入 `tests/test_arm_startup_shutdown.py` 或新建)

- [ ] 采样序列 `[0.6, 0.4, 0.3, 0.12, 0.05, 0.04]` → 在 2.0s 窗口内确认(参数化后)
- [ ] 采样序列全程 ≥0.5° → 仍升级急停
- [ ] grace 内的暂态不打断连续计数(参数化后)

<a id="src-open-issues--方案-c分层阈值--不做"></a>

##### 方案 C:分层阈值 —— 不做

- [x] ~~把 `--move-stall-far-error-deg` 从 5° 提到 8~10°~~ —— **否决**:那等于"没到也算走完",会把 8.77° 这种真没到当成成功,后面的 NBV/手眼都会歪。**残差重试比放宽到位阈值合适**。
- [x] ~~给观察动作单独的 joint tolerance~~ —— **暂缓**:`T_base_camera` 用实测法兰能自洽,但和规划的侧视几何会偏。等运动稳定后再评。

<a id="src-open-issues--方案-d诊断日志对应-p6优先级-1和运动修复一起做"></a>

##### 方案 D:诊断日志(对应 P6,优先级 1,和运动修复一起做)

- [ ] `wait_until_joints_reached`:失败时记录原因(`stalled` / `timeout`)+ 7 个关节误差分量 + `current_joints`
- [ ] 停滞分支打印 `_arm_motion_status_snapshot`(`arm_execution.py:189`),含 `motion_status` 与 joint limit 错误位
- [ ] `terminate_motion`:打印窗口内每次采样 Δq

<a id="src-open-issues--方案-e去程切路点--只做对照实验不和-14-绑在一起"></a>

##### 方案 E:去程切路点 —— 只做对照实验,不和 1~4 绑在一起

中心/外出观察动作目前刻意保持"一条命令"(`active_motion.py:350-356`)。返回已经按 10° 切路点,去程是否也切,**等残差重试 + NBV 多候选之后再看**;一次改太多会分不清是哪条起作用。

**注意**:如果实验做,也必须单独开关、单独验证。

<a id="src-open-issues--其他已讨论的决策"></a>

##### 其他已讨论的决策

- [x] 残差上限取 **12°**(覆盖 5.12° / 8.77°)
- [x] 每个目标严格**只重试 1 次**
- [x] 停确认窗口**先只参数化、默认不动**
- [ ] "重试后仍失败 → 是否允许一次受控回退":现有 `allow_controlled_recovery` 只在普通停确认后可用,留待观察

<a id="src-open-issues--6-身份链方案p1p3与待拍板问题"></a>

#### 6. 身份链方案(P1–P3)与待拍板问题

> 身份链的定位:**服务融合质量,不是当前 abort 的原因**。运动修好之前它不挡流程。

<a id="src-open-issues--关键认识"></a>

##### 关键认识

- `--select-target` **救不了 `instances=0`**:可点的实例列表已经按 `--target-class` 过滤过了,列表空了就只能点像素 → `manual`(P1/P2)。
- 侧视在 `manual` 时"匹配失败"是**无条件**的(P3 逻辑洞),与 YOLO 检出了什么无关。

<a id="src-open-issues--建议的首帧目标选择策略"></a>

##### 建议的首帧目标选择策略

1. **有 bottle 就用 bottle**(第三次 run 已发生过);
2. **没有 bottle 时**,让用户点**未过滤**的 YOLO mask(实例保留模型真实标签,scissors/cup 也可以),并同时记下"我请求的是 bottle";
3. **点到空白才用球**(局部点云),但 `class_label` 仍写请求类名,供侧视做**软约束**;
4. 侧视继续用 **3D 中心对齐**(已存在的 `active_strict_target_identity` 距离判定),对不上再投影;
5. 修掉 `manual` + 有检出就必抛 `no YOLO instance matched` 的洞;
6. 侧视 overlay 可以继续画全部检出,但**日志里的 `instances=` 保持"过滤后数量"语义**。

<a id="src-open-issues--待拍板-q1这个筒的身份以什么为准"></a>

##### 待拍板 Q1:这个筒的"身份"以什么为准?

| 选项 | 含义 | 后果 |
| --- | --- | --- |
| A | YOLO 类名必须是 `bottle` | 模型不稳(scissors / bottle / spoon 反复),会反复 `instances=0` |
| **B(倾向)** | **以点中的那团 3D 中心为准**,类名只做弱约束 | 与现有投影回退一致,最稳;纯几何,靠距离区分 |
| C | 点中哪个 mask 就用那个 mask 的类名往下传 | 保留语义,但会传"错的"类名下去 |

**倾向 B 为主 + C 做提示**:几何对齐当硬约束,类名当软参考。

<a id="src-open-issues--待拍板-q2观察运动停滞普通停已确认之后怎么办"></a>

##### 待拍板 Q2:观察运动停滞、普通停已确认之后怎么办?

| 选项 | 含义 | 代价 |
| --- | --- | --- |
| 1 | 回中心,用**单视角点云**继续抓 | 能跑通全流程;单视角点云差,成功率和安全性下降 |
| **2(倾向)** | **必须拿到融合才允许抓**(回中心后可再试别的侧视;侧视全失败则本场不抓) | 安全、质量高;可能一场跑不完,卡在观察阶段 |

**倾向先选 2**:现在缺的不是"能抓一次",而是"稳定跑通";等 2~3 次融合成功、运动修复验证过之后,再放开选项 1 作为降级路径。

<a id="src-open-issues--7-变更记录"></a>

#### 7. 变更记录

| 日期 | 变更 | 说明 |
| --- | --- | --- |
| 2026-09-21 | 建档 | 记录 P1–P4 现象、代码位置、候选方案与复现步骤 |
| 2026-09-21 | 增补 P5/P6 | 记录中心观察位未到位 → 普通停未确认 → 电子急停的链路、根因与待确认项 |
| 2026-09-21 | 增补第 5 节 | 残差重试 / 停确认窗口 / 分层阈值 / 诊断日志 的方案设计与待讨论点 |
| 2026-09-22 | 校对修订 | 用三次实机日志核对:P1 降级为"类名不稳定"(附三次 overlay 证据)、P3 增补逻辑洞、P4 标注未开清障暂缓、P5 拆分"停滞"与"急停" |
| 2026-09-22 | 新增 P7–P10 | NBV 快路径过早收兵、去程单条 30° move_j、观察失败判死整场、返回地图用错关节 |
| 2026-09-22 | 修订方案 | 残差重试上限定为 12°;停确认窗口"只参数化、默认不动";否决放宽停滞远误差;去程切路点改为对照实验;新增身份链方案与 Q1/Q2 待拍板 |
| 2026-09-22 晚 | 增补 P11–P18 | 侧视 keep=False 否决回程;ArUco API 急停;丢目标刷屏;桌面齐平抓浅;validation 只抬 4.5cm;张爪 65mm;接近段运行时 0.8mm;离线伺服 jump。约定先跑通基本流程再逐个改代码 |
| 2026-09-22 晚 | 增补 P19 | 侧视回中心 TCP z 掉破规划地板(2mm 规划 / 10mm 运行时),move_j 七轴不同步 |
| 2026-09-22 晚 | P17 补「不闭合」;增补 P21/P22 | 接近停则永不闭爪;抬升 SUCCESS 后 D435 重启失败急停;交接失令松爪+末端反复 |


</details>

<details>
<summary>常用修改与运行命令（原记录）</summary>

<a id="src-easychange"></a>

### 常用修改与运行命令

原文件：`easychange.md`。记录日期、结论和证据范围按原文保留。

<a id="src-easychange--常用修改与运行命令"></a>


**T02固定持物同步采集已适配（2026-11-12）：** 已有物体稳定夹持时，运行`bash scripts/collect_handover_shadow.sh Right --held --static --group scene02_grasp01 --split train`。新入口只接收七轴CAN反馈并录制全局Femto，不切普通位置/MIT模式、不启动跟随或发送夹爪指令；已有MIT发送器负责保持时不要退出它。R鼠标框接取区→手离开后B采5秒基线→N/H/P/T/U动作提示，C新数据参照，Q退出。目录`logs/handover_dataset_20261112/`按真实抓取分组。162项相关测试通过，未操作硬件；用户认为MIT现应正常，旧故障仅作历史，新入口记录实际模式/健康质量。见[当前命令](../../HRI_TEST_COMMANDS.md)、[采集说明](../../artifacts/handover_static_capture_20261112/README.md)。

**统一桌面范围裁剪（2026-11-12）：** 按用户授权，融合、显示和碰撞检查统一裁剪到桌面工作区，桌面参考`z=0`，桌外背景/障碍不参与，原去噪保留。新显式开关`--table-workspace-crop`已加入[单/多视角完整命令](../../HRI_TEST_COMMANDS.md)，与`--motion-compact-noise-filter`同时使用。初始可见桌面连通面建立固定XY凸包并外扩20mm，各视图原始归档后裁剪工作副本；目标保留不足98%或桌面不可靠即拒绝。14:00保存数据回放58,987→41,312观察体素，三视图香蕉点全部保留；最终环境原小簇过滤继续删除116体素，12个原始文件哈希不变。未操作硬件，第二侧视和完整路线尚未复测。[修改日志](../../research/ACTIVE_PERCEPTION.md#src-table-workspace-changelog-20261112)、[复核图](../../artifacts/table_workspace_20261112/workspace_audit.png)。

**多视角容量调整（2026-11-12 14:00轮次）：** 用户报告单视角抓取成功。首次中心＋2侧视时，侧视1目标质量通过，但完整观察安全场景58,987体素超过默认50,000，中止融合；返回中心后因要求3视角而跳过抓取。完整多视角命令已写入[HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md)，增加`--active-path-obstacle-cap 100000 --motion-path-obstacle-cap 100000`，保留上午`--motion-compact-noise-filter`。离线精确复现58,987，容量提高后全部代表点保留、5mm体素和碰撞门限保持；未验证第二侧视/完整路线或操作硬件。[证据](../../artifacts/multiview_cap_20261112_1400/README.md)。

**12:57失败轮通信定位（2026-11-12 13:02检测）：** 绕过SDK版本解析，直接对照4条0x4AF固件查询（1/8字节、socket本地回环开/关），每条监听约1.2秒。TX4→8、RX始终306，原始接收/错误帧均0。确认当前SocketCAN无设备回复，尚不能归因为线缆/设备损坏；待取得可控制的上位机软件/网页名称与连接状态，对照通信初始化。未改接口、控制代码或门禁，未使能/移动。[完整证据](../../artifacts/firmware_query_20261112_1257/README.md)。

**上位机与SDK差异待核对（2026-11-12 12:54）：** 用户确认同一Linux/USB-CAN在上位机可控制。新can0编号9、RX累计306；但随后的4.5秒监听和3次SDK固件查询无新帧/无版本，RX复查仍306、TX0→3。尚未持续恢复，不能仅凭累计帧数判定可运行抓取；待核对上位机名称、连接状态和初始化差异。未使能/运动或改接口。[诊断记录](../../artifacts/firmware_query_20261112_1229/README.md)。

**CAN恢复后复查（2026-11-12 12:38）：** 用户已自行down/up，can0为UP/1Mbps，RX仍0。恢复后SDK三次固件查询无回复；0x4AF的1字节及补零8字节查询对照也都零原始接收，尚未建立有效设备通信。继续核查机械臂侧CAN接线/接口及控制器通信状态，原V111和版本门禁保持；未自动启动抓取。[完整记录](../../artifacts/firmware_query_20261112_1229/README.md)。

**12:29通信复查（2026-11-12）：** 固件查询仍在使能前失败；初查can0 UP/1Mbps但RX=0，约4.5秒监听及3次固件只查询均无原始反馈。12:33 USB-CAN断开重连后接口变为DOWN；助手恢复因权限/sudo密码未完成，用户表示自行执行`sudo ip link set can0 up type can bitrate 1000000`。尚未确认恢复后反馈，不自动启动抓取。[证据与时间线](../../artifacts/firmware_query_20261112_1229/README.md)。

**11:19启动失败诊断（2026-11-12）：** 固件查询未返回版本，在使能/清轨迹前退出，原轮记录`arm_setup`、`motion_sent=false`。随后3次只查询均无回复，CAN RX计数不变、TX增加3；can0为UP/1Mbps、无bus-off。先核对供电、控制器和CAN连接，具体实物原因待确认；没有改固件校验或重跑抓取，原V111命令保持。[诊断证据](../../artifacts/firmware_query_20261112_1119/README.md)。

**预抓取途中停止修正（2026-11-12 11:02轮次）：** 第二段预抓取的路径间隙73.9mm已通过，但旧欧拉角逐项误差把俯仰90°附近的等价姿态算成254.56°而拒绝。保存关节FK与目标的真实旋转差仅0.000697°。共享姿态比较已改用相对旋转角，原3mm/1°一致性门限和碰撞门限保留；保存计划8个端点离线通过、73项相关测试通过。继续使用下方原命令，无需新增参数；未做新实机抓取。[诊断及证据](../../artifacts/execution_pose_check_20261112_1102/README.md)。

**环境小簇去噪（2026-11-12）：** 当前PARK＋奥比＋GraspGenX＋普通`move_j`完整抓取命令已在[HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md)顶部更新，增加`--motion-compact-noise-filter`。单视角和多视角命令都需显式保留此开关；不增加补拍。新增全高度小簇几何过滤（默认20mm连通、≤30体素、≤50mm对角线，保护多视角支持/目标15mm邻域/长结构）；补齐标定遮罩后的边缘小岛处理及桌面配准重建时的逐帧三维自身过滤。GenX目标沿用原过滤，显示与路径碰撞使用清理后的环境地图；每轮在`environment_filter/`保存审计。A–H共99点离线去除、4条接近路径通过原5mm检查、117项测试通过；未做新真机或完整抓取路线验证。[实现、参数与证据](../../artifacts/compact_noise_filter_validation_20261112/README.md)。

**全局相机适配（2026-11-11）：** 已将交接采集入口改为Femto Bolt `CL87B530020`、独立Orbbec RGB1280×720@30，腕部Gemini335/PARK不变。仅相机预览使用`python scripts/preview_handover_camera.py --serial CL87B530020 --receiver-side Right`，不连接CAN；完整说明见[HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md)顶部。全局观察/录像60帧已通过，不代表下面记录的MIT故障已修复。

**当前固件修正（2026-11-11）：** 已从现接Nero读取到固件`1.11`，当前整套脚本与命令使用`V111`。抓取/独立伺服在使能前校验一次设备固件；版本不符或查询失败就退出，不自动复位或切换驱动。先按[HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md)顶部命令使能并核对夹爪反馈，之后用普通`move_j`验证抓取。新机械臂的MIT保持波动尚未修复验证，增益与保护阈值保持原值。

**当前MIT反馈故障排查中（2026-11-11 11:00）：** 实机切入MIT后反馈老化、电子急停并出现下坠；已停稳、无人受伤。先不要直接重跑下方MIT入口，故障与当前状态见[HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md)。

**识别到抓起的参数记录（2026-11-11）：** 使用PARK外参、奥比和GraspGenX，准备及执行命令见
[HRI_TEST_COMMANDS.md：只做识别、抓取和抬升](../../HRI_TEST_COMMANDS.md)。成功后到配置持物关节位，不进入人手跟随/交接。

人机交互的独立测试命令集中在 [HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md)，
包括直接真机交接、仅跟随、空夹爪比例开合、相机深度诊断及关闭记忆接近的对照命令。
本次跳过抓取直接测新交接逻辑，使用该文件第1项。
从多视角抓取到双手松夹的完整流程使用该文件第7项。

先进入环境：

[历史命令已集中到 HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md#legacy-easychange-command-01)。

当前 `config/pipeline.yaml` 已启用当前腕部相机的夹爪自身遮罩，
safe 脚本不再强行关闭它。适用条件：相机 `243622072771`、彩色 1920×1080、
原生深度 1280×720、当前安装与本轮 100 mm 工作开口。遮罩 JSON 为
`config/2026-10-26_camera_self_mask_100mm_multiframe.json`，使用四次保存图像的稳定区域和边缘包络，并保留彩色目标边缘；每帧会核对内参和黑色夹指轮廓。原 85 mm 遮罩仍保留用于历史数据。
更换安装、开口或图像模式后，需重新标定遮罩；不匹配时会中止采集。
每次抓取采集目录会保存 `camera_self_mask_overlay.png` 和
`camera_self_mask_report.json`，用于检查实际删除区域。
点云与抓姿预览窗口由独立 Python 进程运行，避免窗口事件循环占用主控制进程的解释器锁；父进程等待时仍检查 MIT 状态。

机械臂碰撞几何默认使用 `urdf_capsules`：从 IK URDF 的七段 collision 网格生成独立包络，覆盖全部三角形并保留 3 mm 几何余量，替换原来统一 60 mm 的关节／连杆模型。
NBV、抓取规划和运行时保护共用此模型，连接机械臂前预加载；相机支架与夹爪沿用现有模型。原抓取命令无需增加参数。
新旧模型对比、原始深度支持修复和离线复查命令在 [HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md) 第9项。

新采集还会保存整个深度采样窗口的 `depth_raw_frames.npz`，与各帧序号、
时间戳一起归档到 `multiview_raw`。SDK 滤波中值现需通过同一原始窗口的有效帧数和 MAD 检查；
默认七帧至少五帧有效、MAD 不超过 4 mm，SDK／原始中值差不超过 8 mm。不会仅凭最后一帧原始无效就删除此前有充分支持的测量。
采集新增 `depth_support_report.json`、`depth_support_rejected.png`、`depth_raw_valid_count.npy` 和校验前的 `depth_sdk_m.npy`，
`depth_m.npy` 为校验后的结果。MIT 模式使用数值子进程和临时数组文件；缺测不填成桌面，碰撞间隙要求保持原值。

<a id="src-easychange--mgpc-离线重建可视化不运行-graspnet"></a>

#### MGPC 离线重建可视化（不运行 GraspNet）

已生成单视角、多视角、单视角＋MGPC、多视角＋MGPC 四窗对比，使用 22:19 保存的双视角短瓶数据。
默认显示 RGB 原色，可切换来源配色（青色实测、橙色 MGPC 预测）。预测表面只有深度观测支持的部分上色，未观测部分为灰色。

[历史命令已集中到 HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md#legacy-easychange-command-02)。

页面支持同步旋转、缩放、只看目标及叠加实测参考。
图片预览为 `artifacts/mgpc_compare/environment_comparison.png` 和 `target_comparison.png`，
四组完整场景 PLY 也在同目录。模型和权重位于 `third_party/MGPC/`。

四组 GraspNet 候选、完整筛选记录及碰撞位置可视化：

[历史命令已集中到 HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md#legacy-easychange-command-03)。

在页面下方各组的候选下拉框选择姿态；可按淘汰原因筛选，查看红色碰撞见证点及对应部件。
四组共用实测碰撞环境。结果是离线数值预检，不代表真机成功率，详细限制见同目录 `README.md`。
只重建页面无需 GPU：`bash scripts/run_mgpc_graspnet_compare.sh --stage render`。

如需用已下载的权重重新计算（需要 GPU，不连接机械臂）：

[历史命令已集中到 HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md#legacy-easychange-command-04)。

<a id="src-easychange--当前高目标场景的多视角测试命令"></a>

#### 当前高目标场景的多视角测试命令

23:17 数据中，瓶子位于纸盒上，正上方 35 cm 姿态未找到 IK；保持 35 cm 观察半径的
15° 倾斜回退已通过保存数据的离线路径检查。以下命令只先试一个正上方 roll，
跳过固定高位的小角度光轴搜索，尽快进入原有倾斜回退。适用于这次已排查的场景，
保留实际运行的完整 IK、碰撞检查和运动确认。

[历史命令已集中到 HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md#legacy-easychange-command-05)。

这会真实移动机械臂；上一轮退出请求过电子急停，测试前应恢复正常就绪。
预期出现 `[active][center-fallback] selected ... tilt=15.0deg ...`，
随后等待观察运动确认。此检查只覆盖初始位姿到倾斜观察锚点，后续侧视角和抓取仍需验证。

<a id="src-easychange--1-修改yolo分割模型"></a>

#### 1. 修改YOLO分割模型

推荐运行时指定，不改源码：

[历史命令已集中到 HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md#legacy-easychange-command-06)。

默认模型路径在：

```text
real_nero_grasp/paths.py
DEFAULT_YOLO_WEIGHTS = .../models/yolo26m-seg.pt
```

<a id="src-easychange--2-更换腕部相机标定参数"></a>

#### 2. 更换腕部相机标定参数

将验证合格的JSON放入：

```text
/home/yx/yx/panda_ws/src/whole-grasp/config/
```

当前奥比序列号为 `CP0F4630000K`，使用 `config/pipeline_orbbec.yaml`；夹指遮罩已改为11月11日新相机参考版本。按2026-11-11用户确认，后续统一使用11月10日的
`2026-11-10_29poses_PARK_multigroup_selected_calibration.json`，
抓取和伺服共用这一份。原JSON可直接读取，无需改格式：
`translation_m`单位为米，`quaternion_xyzw`顺序为`[x, y, z, w]`，
变换将相机坐标转换到法兰坐标。

当前配置为：

```yaml
wrist_camera:
  grasp_calib_json: 2026-11-10_29poses_PARK_multigroup_selected_calibration.json
  grasp_convention: flange_camera_xyzw
  servo_calib_json: 2026-11-10_29poses_PARK_multigroup_selected_calibration.json
  servo_convention: link7_cam
  servo_mount_frame: feedback_link7
```

整套入口 `scripts/collect_handover_shadow.sh` 的 `--calib-json` 和
`--handeye` 也已指向该PARK文件；以后换外参时，这两项需与YAML同步。

<a id="src-easychange--3-完整联调多视角抓取--人手跟踪可选相机可视化"></a>

#### 3. 完整联调：多视角抓取 + 人手跟踪（可选相机可视化）

下面以 `bottle` 和 `yolo26m-seg.pt` 为例；换目标时同步修改类别和模型路径。
启动时用 `--servo-preview` 选择打开窗口，省略该参数就关闭，不修改配置默认值。

[历史命令已集中到 HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md#legacy-easychange-command-07)。

该命令会真实驱动机械臂。只有抓取流程成功后才进入人手伺服；抓取失败不会强行切换。
窗口仅在进入伺服阶段后打开，显示 RGB 骨架／掌心、相机和基坐标 XYZ、深度有效点数、
`TRACKING / LOST / HOLD / ACQUIRING` 及原因；不是另开一个相机测试程序。
`--servo-follow-only` 表示只跟踪、不进入自动递交／松爪／撤退；目标距离为 20 cm，
不代表真实手部与全臂始终具有 20 cm 安全间距。首次仍应空载、固定替代目标验收后再接真人手。
命令已开启 `--preview-cloud`，关闭点云窗口后才继续；无需预览时可去掉此参数，不影响数据保存。
可视化需要桌面环境，不要同时运行另一个相机预览程序。预览本身不证明位姿精度或近人安全。

<a id="src-easychange--保存每个视角供离线更换融合方法"></a>

##### 保存每个视角，供离线更换融合方法

主动多视角默认保存融合前输入，可显式加 `--save-active-raw-views`。
每次成功采集后立即保存，早于重叠检查、配准和融合；被质量门拒绝的视角也保留。
归档路径在终端显示为 `[active][archive] ...`，位于本次初始采集目录下：

```text
logs/<会话>/<初始采集时间>/multiview_raw/
  manifest.jsonl
  initial_<时间>_<唯一ID>/
  center_<时间>_<唯一ID>/
  side1_<时间>_<唯一ID>/
  side2_<时间>_<唯一ID>/
```

每个视角目录包含：

- `target_camera.ply`、`scene_camera.ply`：该视角相机坐标系的目标和场景。
- `target_base.ply`、`scene_base.ply`：只应用手眼变换到 `base_link`，未做 ICP 或多视角修正。
- `obstacle_camera.ply`、`obstacle_base.ply`：有非目标障碍云时保存。
- `clouds.npz`：完整精度的相机／基坐标 XYZ 与 RGB 数组，避免 PLY 字节颜色量化。
- `metadata.json`：时间戳、`T_base_camera`、关节角、手眼快照、单位及视角接受／拒绝状态。
- `color.png`、`depth_m.npy`、`capture_meta.json`、`selected_target_mask.png`：已有 RGB-D、内参、掩码文件的副本；缺失会明确记录。

`manifest.jsonl` 用相对路径索引全部视角；重复侧视标签使用不同目录，不覆盖之前的尝试。
离线配准可直接使用 `*_camera.ply` 和 `T_base_camera`，或使用未修正的 `*_base.ply`。
这些是**经过单视角处理、未配准和未融合**的点云；重新建云可从保存的对齐深度和彩色图开始。
深度可能已做多帧中值，实际参数见 `capture_meta.json`；位姿来自当前流程反馈采样，不宣称 RGB-D 严格同步。
初始视角也会归档，但中心优先模式下它不参与目标融合。需要节省磁盘时用 `--no-save-active-raw-views`。

<a id="src-easychange--先单独测试人手伺服跳过抓取nbv"></a>

##### 先单独测试人手伺服（跳过抓取／NBV）

先将机械臂放在周围无遮挡的测试位姿；首次去掉 `--execute` 检查相机／识别链路。
此时用的是模拟关节，不读取真实机械臂，不能验收基坐标定位或实际运动。
以下带 `--execute` 的命令会真实运动，以 20 cm 为跟踪目标距离，不自动递交、松爪或撤退：

[历史命令已集中到 HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md#legacy-easychange-command-08)。

人手伺服已恢复原独立脚本的低增益关节跟随辅助：`Kp=[2,2,2,2,1,1,1]`，
随参考速度启用（`--follow-min-qdot 0.02`），助力增加时按
`--follow-kp-rise-time 0.20` 限制上升速度，被推到参考前方超过 `0.02 rad` 时释放。
启动时不加辅助；零参考速度和安全 HOLD 时关闭辅助。短时丢手会在
`0.30 s` 内将速度与辅助增益平滑衰减，超过目标超时后才清空旧参考。
加 `--follow-kp 0` 可关闭辅助做对照；也支持如 `--follow-kp 2,2,2,2,1,1,1`。
`--max-joint-vel 0.08` 限制参考关节速度（rad/s），`--follow-max-error-rad 0.03`
独立限制每轴参考与实测角度差（rad）；调速度不会同时放大参考领先角度。
辅助仍按每轴实际参考 `qdot` 衰减：`qdot=0.005 rad/s` 时目标为 25% 增益，
达到 `0.02 rad/s` 时目标为满额；从零升到设置上限约需 `0.20 s`。
每轴单独计算，零参考速度时仍撤去助力；提高速度上限不保证满额 Kp，也不保证解决跟踪问题。
上述命令使用末端参考限速 `0.01 m/s`；笛卡尔 K/B 和 15 mm 目标限幅沿用现有设置。
`--max-joint-vel` 不是实际关节速度硬上限。
MediaPipe VIDEO 跟踪的检测、存在和跟踪置信度默认均为 `0.35`，减少连续视频中的
`no_hand_2d` 短暂断档；需要更严格筛选时可显式传回 `0.5`。

<a id="src-easychange--已能连续跟手后对比-2-cms-参考速度"></a>

###### 已能连续跟手后，对比 2 cm/s 参考速度

2026-10-20 的 `21-38-40` 实测日志中，连续跟踪阶段约为 26～28 Hz，阻抗内环约
180～190 Hz；原 PBVS 核心与本工程一致。命令中的 `0.01 m/s` 使参考移动 5 cm
至少需要 5 秒，15 mm 参考偏差上限也经常触发，实际机械运动可能更慢。
以下命令保留该次的 `Kp=4`、关节参考速度和偏差限制，只将两处末端速度上限同步
改为 `0.02 m/s`（原独立阻抗脚本默认的参考限速），用于下一轮实际响应对比：

[历史命令已集中到 HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md#legacy-easychange-command-09)。

这会真实运动；参数上限不是实际速度保证。此次未增大跟随增益、笛卡尔刚度或参考偏差，
也未放宽反馈超时保护。预览改为最高 30 Hz，不代表实际机械响应已验证。
若继续单独对比滤波延迟，可用 `--target-filter-alpha`、`--normal-filter-alpha`、
`--target-blend-alpha`、`--twist-smooth-alpha`；默认分别为 `0.34 / 0.24 / 0.82 / 0.72`，
与原 PBVS 默认值一致。取值范围 `(0, 1]`，越大越快接受新观测，也越容易传递噪声；
上面命令保持这些默认值，不同时改变滤波。也支持 `servo:` 下同名下划线 YAML 配置，
命令行优先。诊断日志元数据 `pbvs_filters` 记录实际使用值。

<a id="src-easychange--2026-10-21力矩限幅参考饱和恢复与跳变目标重确认"></a>

###### 2026-10-21：力矩限幅、参考饱和恢复与跳变目标重确认

伺服配置现在分开使用原工程的两项上限：笛卡尔任务力矩在叠加重力补偿前限制为
`±10 N·m`，加上重力及其他前馈项后的主机前馈力矩限制为 `±14 N·m`。
后端若配置了更低总上限，仍会继续限制；重力补偿并非无限制，固件 Kp/Kd 力矩也不包含
在该主机前馈限幅中。诊断元数据记录 `task_torque_limit_nm` 与
`total_feedforward_torque_limit_nm`。这修正了旧配置将两项上限都设成 10 的问题；
当前姿态若仍需要超过总上限的力矩，仍会饱和，不能保证仅凭此修改解决实际运动问题。

位置参考仍采用 15 mm 偏差上限。实测运动将旧参考带出上限后，新参考按原有速度限制
缓慢朝限幅内恢复，同时允许改变方向，避免因微小反馈变化而长期冻结；不会一步跳回实际 TCP。
零请求速度、丢失目标时仍保持既有位置参考，不根据未知手部位置盲目后退。

MediaPipe 的目标跳变仍先拒绝并保持。只有连续有效的新帧在至少 `0.40 s` 内保持在
固定锚点的 `2 cm / 15°` 范围内、至少有三帧，且重新计算的 TCP 目标误差不超过现有
`20 cm` 范围，才清空旧 PBVS 滤波／积分历史并重新接受目标。
慢速漂移也会越过固定锚点而重新计时，不能靠逐帧小位移通过稳定检查。
丢手会清除该确认过程，重复帧不增加计数；ArUco 沿用原跳变拒绝逻辑。
诊断中 `jump_reacquire` 标记 `accepted_stable_target` 或 `outside_tracking_envelope`。
重新接受后仍按原来的速度、关节偏差和位置偏差限制推进，不直接跳到新目标。

离线验证覆盖手从 25 cm 靠近至 15 cm 后的后退方向、参考由前向后反转，以及稳定跳变到
近处时的重确认；这只验证已观测目标的位置跟踪，不是全臂近人避碰能力。原运行命令不变，
该版本尚需真实机械响应验证。

<a id="src-easychange--2026-10-21保持低速增加低速跟随助力"></a>

###### 2026-10-21：保持低速，增加低速跟随助力

满助力门槛由 `0.08` 改为 `0.02 rad/s`。例如仍使用 `--follow-kp 4` 时，某轴参考速度为
`0.02 rad/s`，目标辅助增益从旧设置的 1 提高到 4；运动速度和 Kp 设置上限是独立的。
增加的助力按 `--follow-kp-rise-time 0.20` 逐步加上：从零升到设置上限约需 0.2 秒，
较小的目标增益会按同一上升速度更早达到。降低助力不受该上升限速拖延。

零参考速度撤去辅助；被推超前和安全 HOLD 立即释放。短暂丢手沿用 0.30 秒衰减，
重新识别后从已经衰减的助力继续缓慢加起，不恢复到丢手前的满额值。
长时间丢手或重新进入阻抗控制时清零辅助状态。
该修改仅处理低速辅助；仍需真机验证是否减轻停顿，摩擦补偿本次未改。

`config/pipeline.yaml` 的 `servo.follow_min_qdot` 与 `servo.follow_kp_rise_time` 已记录新设置，
命令行可覆盖。诊断元数据记录 `follow_min_qdot_rad_s` 与 `follow_kp_rise_time_s`，
实际每轴 Kp 仍见 `kp_command` 和 `control_cycles.jsonl`。
原独立视觉伺服脚本保留原设置。主流程中 `--follow-kp-rise-time 0` 可显式关闭增加助力的限速；
`--follow-min-qdot 0` 仍为旧的固定增益模式，零参考速度也不自动撤去助力，常规跟手采用上面的正值。

下面保留末端参考速度 1 cm/s、Kp 上限 4、关节参考偏差 0.03 rad；任务／前馈总力矩上限仍为
10／14 N·m，位置参考偏差仍为 15 mm：

[历史命令已集中到 HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md#legacy-easychange-command-10)。

<a id="src-easychange--2026-10-21掌心居中与距离跟随七轴共同调整位置和朝向"></a>

###### 2026-10-21：掌心居中与距离跟随，七轴共同调整位置和朝向

新增显式开关 `--hand-camera-center`，仅用于 `--target-source mediapipe`。
不开启时沿用上面的固定朝向跟随。开启后，把掌心相对图像几何中心的偏差、TCP 到掌心的
距离偏差放进同一个七轴速度求解，允许平移和转动同时发生；不会指定必须由手腕或大臂完成。
相机雅可比包含手眼旋转、相机相对 TCP 的位置偏移；不把夹爪轴当成镜头轴，不跟随手掌翻面。
画面中心采用当前分辨率的 `((width-1)/2, (height-1)/2)`，内参主点不必等于这个位置。

采用后端实际的软件关节边界，内侧再留 `0.02 rad` 规划余量；接近边界时逐渐压低向外速度，
允许向内返回。关节参考也限制在规划边界内。任务同时约束末端线速度、角速度及关节速度，
正常跟随的关节参考加速度默认不超过 `0.5 rad/s²`；安全保持优先于加速度平滑。
若约束无解、求解不收敛或相机几何无效，则保持并记录原因，不发送未验证的中间解。
这些是参考约束，不保证实际关节绝不越界；原内环限位停机、反馈超时及正常退出保护继续生效。

姿态参考按角速度连续积分，并保留原来的 `5°` 相对实际姿态误差上限；该上限不是相对启动
朝向的总转角上限。位置参考仍限制在实际 TCP 的 `15 mm` 内。丢手时不再推进参考，不主动搜索。
`--hand-center-gain 2` 控制图像/距离误差收敛速度；
`--hand-center-max-joint-accel 0.5` 控制关节参考加速度。
不能与 `--visual-orientation` 混用；为了让检测到的掌心真正居中，`--hand-offset-base` 必须为零。

下面保留本次使用的末端线速度 `3 cm/s`、关节速度 `0.15 rad/s`，新增转动上限 `0.15 rad/s`：

[历史命令已集中到 HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md#legacy-easychange-command-11)。

该模式尚未经过真机验证，上面带 `--execute` 会真实运动。
预览中的黄色十字为居中目标，连线连接检测到的掌心。
日志新增 `camera_center`：`pixel_error` 为当前关节姿态下投影的滤波后掌心偏差，
不是未经滤波的 MediaPipe 像素；另含距离误差、各轴距软件边界的余量、受约束关节及求解状态。
`command_angular_rad_s` 记录实际安装的姿态参考角速度。终端同步显示居中误差与求解状态。

本轮新增专项 35 项通过，扩大回归 626 项通过、2 项既有失败（见下方）。
另对 9 组已记录的关节/掌心状态重新计算指令，参考速度和位置边界检查通过；使用同相机
另一次采集的内参做运动学核对，不是历史图像逐帧回放。5 段各 15 秒的移动目标运动学仿真，
共 2250 步未出现求解保持。本机完整控制更新耗时中位约 0.84 ms、99 分位约 1.6 ms，
不包含图像检测及设备交互。这些验证不模拟摩擦、动力学和真实相机延迟，未连接真机。

低速助力与平滑增加修改后的扩大离线回归：591 项通过，2 项此前已存在的失败仍保留：
`tests_servo/test_execute_impedance_engage.py::test_visual_impedance_passes_pbvs_twist_to_cartesian_damper`
（独立脚本将速度裁到参考上限，而测试期望原始速度）；
`tests_servo/test_impedance_law_units.py::test_moving_target_disables_discontinuous_coulomb_kick`
（移动目标仍存在原有摩擦补偿项，而测试期望零力矩）。两项涉及的实现本轮未修改，
该结果不代表全部回归通过。

`--servo-diagnostics` 是可选排查开关，不改运动参数。终端每秒输出 `[servo][diag]`，
带时间戳的完整记录保存在 `logs/servo_diagnostics/日期时间_p进程号/samples.jsonl`。
不带 `--execute` 的 MediaPipe 诊断会额外在同目录 `rgbd/` 留存同帧 RGB、对齐深度、
内参、关键点和失败原因：间隔至少 5 秒，最多 12 组。`.npz` 保存原精度数据，
`.png` 左侧为 RGB、右侧为深度；黑色表示无深度，品红色表示有深度但超出筛选范围，
绿圈对应五个关键点采样窗口。`samples.jsonl` 的 `depth_health` 区分全图与六个
采样区域的缺失、过近、过远像素及深度分位数，`perception` 记录当帧检测原因。
图像落盘与统计在后台诊断线程完成；带 `--execute` 时不启用该图像采样。
dry-run 的关节角为模拟零值，保存的基座坐标与关节角不能用于真实手眼标定验证。
同目录的 `control_cycles.jsonl` 逐周期记录最终发给 SDK 的关节目标、Kp/Kd、
参考误差、前馈力矩和退出过渡；若抓取已开启内环日志，则复用原日志，路径打印在终端。
`kp_12bit_estimate` 是主机对 V111 编码量化的估计，不是设备回执；前馈力矩不包含固件 PD。
`actual_mm` 是实际 TCP；`eq_mm` 是内部控制目标；`goal_mm` 是视觉期望位置。
`move_mm / eq_move_mm` 是相邻两次报告的净位移；`cycles+ / inner_hz` 表示阻抗内环推进情况。
第一条报告还没有前次样本，位移／周期增量显示 `--` 或 `None`；从第二条开始判断。
先让手保持稳定，窗口显示 `TRACKING` 后观察约 5 秒，再缓慢横向移动几厘米；
若出现明显异常立即用正常退出停止测试，不加大增益或放宽保护。
把连续 10～20 秒终端输出和日志路径发来，区分“识别暂停／目标未推进／目标推进但实际没动”。
日志异步写入，有界队列满时丢诊断；诊断失败不会调用控制接口，也不改变退出保持逻辑。

`--servo-diagnostics` 还会每秒读取一次 SDK 已接收的设备状态，不发送 CAN 查询或控制命令。
`device_feedback` 保存设备实际 `ctrl_mode / mode_feedback / arm_status / err_code`、
七轴使能、驱动错误、堵转／碰撞状态及各自时间戳；缺失字段为未知。
终端 `device_mode` 是设备反馈模式（当前 V111 SDK 中 `6=MIT`、`1=move_j`），
不能用主机的 `inner=impedance` 代替。
`enabled_at_sample` 只统计采样时反馈在 0.5 秒内且使能为真的轴，
需同时看 `status_age_ms`、`device_sample_age_ms` 和 JSON 中各轴时间戳；不是持续使能保证。
2026-10-20 `21-49-00` 日志中，视觉更新连续，实际 TCP 三轴变化均不到 0.1 mm，
并发生退出设备保持未确认。该旧日志未保存上述设备状态，不能据此确定掉使能、
控制模式未切换或机械阻力中的哪一项，也不能将提高参考速度视为解决办法。
新退出日志增加 `device_hold_ack_sample / device_hold_unconfirmed`，保存交接时的
实际模式、使能、反馈时效和停稳判断；失败时异常信息也附最后设备状态，不自动重使能。

正常 Ctrl+C、窗口退出共用抓取的停稳协调器：冻结目标，在原 MIT 内环中用约 `0.4 s`
从伺服跟随平滑过渡到固定保持，随后统一检查每轴新反馈、速度和漂移。
位置与增益采用力矩连续的过渡，任务力矩逐渐撤去，重力补偿持续；最终仍确认
`move_j` 设备保持后退出并保留使能。切换后保持同一连接观察至少 `0.5 s`，继续检查新反馈、
停稳及漂移；`control_cycles.jsonl` 中的 `device_hold_sample` 记录这段 q/dq/力矩和各轴时间戳，
`device_hold_confirmed` 汇总最大漂移／速度。它用于定位切换抖动，不代表已消除抖动，也不放宽保护。

`--servo-preview` 同时打开伺服相机窗口：骨架／掌心圈、相机与基坐标 XYZ、深度有效点数、
`TRACKING / LOST / HOLD / ACQUIRING` 和具体原因。窗口按 `Q`、`Esc` 或关闭窗口走正常退出保持，
不是急停。预览复用本次识别结果，不额外打开相机；单独显示进程只接收图像／状态，
不连接 CAN。显示队列只保留最新待发送帧，子进程持续读取图像、不等待 GUI 刷新；
预览发送上限为 30 Hz，不改变识别帧率。画面／状态过期时标红 `STALE DISPLAY`。
无桌面环境去掉此参数；运行时预览崩溃会退出伺服并走受控清理，不能靠旧画面判断机械臂状态。

独立预览掌心 XYZ（只相机，不连接 CAN）：

[历史命令已集中到 HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md#legacy-easychange-command-12)。

<a id="src-easychange--全流程统一-ctrlc-退出"></a>

##### 全流程统一 Ctrl+C 退出

`main.py`／`run_grasp_safe.sh` 的抓取、NBV、多视角采集、保持、抬升、人手伺服共用以下规则，原命令不用改：

1. 终止任务，锁存停止；不自动返程、不额外松爪，不执行下一阶段。
2. MIT 正在运行时，先固定当前关节目标、速度目标置零，用新反馈确认停稳。
3. 停止并确认 MIT 发送线程退出后，用**同一 CAN 连接**交接设备零速当前位置保持，
   核对模式与七轴使能，再断开。该交接只在退出时发生，任务中不切换控制方式。
4. `move_j` 路径沿用轨迹普通终止／当前位置保持；已经静止时不会额外执行返程。

清理期间再次 Ctrl+C 不打断保持交接，清理结束时会提示已延后处理；窗口 `Q`／`Esc` 也走正常退出。
已有急停不会自动复位／重新使能；失联、限位、无法确认停稳／线程退出等故障仍可能触发保护。
强杀进程、断电以及设备自身保护不属于正常 Ctrl+C 的保证范围。
夹爪不会因退出额外打开，但已发出的夹爪指令可能完成；未做负载防坠认证。

成功交接日志：`[shutdown] device position hold confirmed; motors left enabled; no disable/e-stop sent`
（独立伺服的对应日志以 `Servo exit:` 开头）。若报保持未确认，不能当作已安全保持。

<a id="src-easychange--伺服启动失败时的处理2026-10-20"></a>

##### 伺服启动失败时的处理（2026-10-20）

- 先只读检查七轴反馈、配置限位和启动余量，通过后才切模式／使能。
- 接管前检查不通过：只退出接收连接，保留设备原状态，不发使能、掉使能或急停。
  日志包含 `rejected before control takeover`；不是已进入伺服后又退出。
- 已开始接管后失败：先停稳并确认设备位置保持，再退出；不调用掉使能清理。
  若反馈不可信或保持无法确认，仍走故障保护，不假报保持成功；已确认保持后的断连错误不额外急停。
- 本次未调整限位或 Kp/Kd。J4 若仍超过配置上限，会继续拒绝启动，不能靠删参数绕过。

<a id="src-easychange--异常停机第一批-r1r2-分流2026-10-19"></a>

##### 异常停机：第一批 R1/R2 分流（2026-10-19）

- 已确认静止的任务失败不额外发普通关节运动；执行异常、碰撞检查计算失败先请求受控保持，不能跳过检查继续走。
- MIT 进入软件限位缓冲区时，使用现有位置保持增益锁住旧目标，保留重力补偿；
  需连续新反馈确认停稳。没有可用保持配置、2 秒未确认、保持丢失仍进入故障保护。
- 人手伺服的阻抗配置／更新失败先确认保持；关节反馈失信、失控和硬限位保护仍保留。
- 停机与日志清理分离：确认设备位置保持之后再收尾日志；日志异常不作为急停理由。
- `move_j` 普通停机也检查各轴反馈时间戳，重复缓存和历史“已停稳”标志不能冒充新确认。
- 此批 R2 仍是**终止当前轮任务并保持后退出**，不会自动重试、返程、松爪、复位或续发旧轨迹。
  沿用现有固定位置保持停车，尚未新增减速度受限刹车轨迹或程序内人工授权重规划。
- 统一停止入口的分级、时间戳与确认结果记录在实验结果的 `fault_events`；
  MIT 软件缓冲停止原因也进入控制周期日志（启用 `--mit-q-log` 时）。

原命令无需新增参数。这里只改变异常处理，不放宽反馈、间隙、硬限位阈值，不更改正常运行 Kp/Kd。
仍需离线回归与空载隔离环境验收；不能把“急停次数减少”当作近人作业已经安全。

目标恢复修正：

- 人手持续丢失超过 0.45 秒后清理旧目标，连续 3 张稳定新 RGB-D 帧后恢复跟踪；
  保留原跳变保护、限速和跟踪距离。重复帧不算新检测，识别失败时停止目标速度前馈。
- 终端 `lost reason=` 区分 `no_hand_2d`（未检测到手）、`invalid_palm_depth`（深度不足）、
  `camera_frame_stale`（帧过期）；`[servo][hold]` 给出限位／跳变等拦截原因，
  `[servo][tracking]` 显示掌心基坐标和位置误差。

以上为离线验证，尚未验证真机退出后的持续保持。先空载、远离人手检查正常退出；
若退出报保持未确认，不代表已安全停止，勿徒手进入机械臂工作范围。

离线全量回归：858 项通过，仍有 6 个原有失败，其中 2 个涉及伺服前馈／摩擦补偿；预览窗口／真机尚未实测，
不能据此认定近人跟踪已安全。首次运动应空载、空旷，并以固定替代目标先核对方向／保持行为。

沿用原来的抓取／多视角命令接人手跟踪：把 `--phase grasp` 改成 `--phase all`，加上：

[历史命令已集中到 HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md#legacy-easychange-command-13)。

完整流程也可加 `--servo-preview`，仅进入伺服后打开；不要同时另跑相机预览程序占用设备。

只有抓取和抬升成功才进入伺服；`--servo-follow-only` 不会自动释放物体。

<a id="src-easychange--阻力大与阻尼不是一回事"></a>

##### “阻力大”与阻尼不是一回事

- 目标丢失时保留原位置目标，位置弹簧仍在，手推会有回拉感；笛卡尔平移刚度当前为 `200 N/m`。
- 当前笛卡尔平移阻尼 `B=5 N·s/m`（`--cart-b-scale` 默认 `1`）；固件关节 `kd` 另外为
  `[1, 1, 1, 0.5, 0.3, 0.2, 0.2]`，两层不是同一个参数。
- 命令限制为 `0.01 m/s`、`0.03 rad/s`（约 `1.72°/s`），所以跟随会慢，但限速不等于阻尼。

目前没有数据证明就是阻尼过大，本次没有修改刚度／阻尼／重力与摩擦补偿参数，也不建议直接降为零。

<a id="src-easychange--mit-静止保持的短暂超时等待"></a>

##### MIT 静止保持的短暂超时等待

统一 MIT 抓取会话默认 `--mit-hold-recovery-timeout-s 0.5`，单位秒，可设 `0` 关闭，最大 `1`。
仅已停稳的固定 `hold` 可等待反馈恢复：预算包含已经发生的中断，
不发送过期结果、不改变保持目标；七轴反馈重新通过原年龄／一致性检查、
连续 3 次新帧确认低速且相对中断前漂移不超过 0.5°后，重算原位置保持。
运动轨迹／主动阻抗伺服不使用此宽限；持续失联、异常漂移和限位保护仍可能急停。
独立 `--phase servo` 创建自己的后端，不应用这个抓取会话参数。
新记录位于 `mit_control_cycles.jsonl` 的 `type=hold_recovery`。
这不是实时性修复或设备断流行为认证；未进行真机验收，不能保证中断期间持续保持使能。

<a id="src-easychange--4-只执行抓取不执行视觉伺服"></a>

#### 4. 只执行抓取，不执行视觉伺服

[历史命令已集中到 HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md#legacy-easychange-command-14)。

不要添加`--enable-servo-delivery`。

固定抓取`cup`、自动分割并强制执行中心视角 + 2个NBV侧视角：

[历史命令已集中到 HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md#legacy-easychange-command-15)。

这里不要再加`--target-prompt`，否则程序会询问`object name / CLICK / POINT`。初始画面使用`--yolo-conf`，换视角后会自动用较低的`--active-yolo-conf 0.05`重识别同一个`cup`；若重识别失败会放弃该次主动融合，不再把目标周围的球形区域误当成分割结果。

<a id="src-easychange--5-打开相机可视化"></a>

#### 5. 打开相机可视化

查看RGB-D、YOLO分割和目标点云：

[历史命令已集中到 HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md#legacy-easychange-command-16)。

查看真人手掌心识别：

[历史命令已集中到 HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md#legacy-easychange-command-17)。

按`Q`或`Esc`退出可视化。

<a id="src-easychange--空夹爪两指间距连续控制开口"></a>

##### 空夹爪：两指间距连续控制开口

先退出原跟手／抓取程序，停止其他程序发运动指令，把机械臂置于已使能、静止的位置保持。
下面是独立的**空夹爪**测试，只开彩色流，不需要手眼标定或有效深度，也不启动 MIT 控制器。
默认只写夹爪目标；下方命令显式加了 `--prepare-can-hold`，必要时会切换主控来源、设置
主控速度、发送当前关节位置保持。它不使能／失能或复位，不移动到预设姿态。
机械臂未处于静止位置保持或反馈无效时，不发送夹爪指令。不要用于持杯交接。

2026-10-22 17:36这次记录中，手势学习完成并调用SDK发送89次，夹爪实测仍为84.959毫米；
主控始终 `ctrl_mode=3`。随后只读CAN监听也读到 `0x2A1=0300010001000000`，未发送任何报文。
[SDK控制来源定义](https://github.com/agilexrobotics/pyAgxArm/blob/master/pyAgxArm/protocols/can_protocol/drivers/nero/default/driver.py)
中3是以太网，1是CAN；原抓取程序有控制初始化，独立脚本此前遗漏了这一环。
这支持优先补齐控制权交接；尚未真机验证它是否完全解决不响应，不能仅凭主控模式推断夹爪硬件故障。

`--prepare-can-hold` 只允许从已使能、静止的以太网J保持交接：先清旧轨迹，第一条选择CAN的
模式报文速度设0，再清队列并发送当前关节角作为保持目标。收到发令后新鲜的CAN/J反馈、
新目标到位标志且位移检查通过后，才把主控速度设10%，继续观察保持，再允许夹爪控制。
准备失败不自动重试；进入切换后失败会尝试设回速度0，停发夹爪，保留使能。已经处于CAN时
跳过交接。运行中丢失CAN控制权会锁定故障，不反复争抢控制。
退出保留当前控制来源／保持，不恢复旧以太网目标。此选项涉及主控交接，未做真机切换验证。

普通跟随前的静止判断使用实际关节反馈稳定窗口，不要求SDK的 `motion_status` 到位标志为0；
显式交接中则需要这个标志确认刚发送的当前位置保持目标，之后才允许恢复主控速度。
已观察到正常、已使能、实际静止的机械臂仍报告 `motion_status=1`。故障码、位置模式、
七关节使能／反馈新鲜度和手臂位移检查继续有效。终端每秒打印 `FOLLOW/WAIT/FAULT`、具体原因、
夹爪实测开口和机械臂状态数值，同步写入日志，避免只在预览画面中提示拦截原因。

[历史命令已集中到 HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md#legacy-easychange-command-18)。

去掉 `--execute` 时只做相机和比例预览，不连接 CAN，也不执行保持交接。
不加 `--prepare-can-hold` 时不发送任何手臂命令；若主控仍是以太网控制，会明确等待并停发夹爪。

启动后只需**拇指食指捏合停约1秒，再充分张开停约1秒**，不需要 `C/O/A` 或其他
标定／启动按键。连续3帧识别同一只手后锁定左右身份，自动记录两个稳定端点；学习期间
不发送夹爪目标，两个端点记录完成后自动连续跟随。请让手掌尽量正对相机，并确实展示
你希望对应全开的最大张幅：仅观察某个中间开度，程序无法知道你还能再张开多少。

几何输入仍是“两指间距÷掌宽”，但不再错误地把0和1当作每个人的捏合、全开端点。
捏合有指尖关键点的中心偏移，也会被记录为0%；充分张开才记作100%。两个端点各保留
3%的抖动死区，中间线性映射到 `0–85 mm`；50%对应42.5毫米。学习完成后固定尺度，
不会因为这次只张开一点就重新把它当作100%，丢手恢复也不用重新学习。每次重启会重新学习。
如需复用日志中的端点，可同时传入 `--pinch-closed-ratio` 和 `--pinch-open-ratio` 跳过学习。

画面显示比例目标、经过限速的指令和实测开口。5秒／2秒是全测试行程的指令渐变时间，
部分行程按相同速度变化；不能当作已验证的机械响应时间。可用
`--min-width-mm`／`--max-width-mm` 缩小测试行程。

`Q`／`Esc`／Ctrl+C退出。丢手、多手、左右标签改变、画面过期或设备反馈异常都会暂停，
反馈有效且同一只手重新连续识别3帧后自动继续，从当前实测开口重新限速，避免跳变；
机械臂位置检查保留最初的参考，不会因丢手恢复而隐藏手臂位移。本测试为空载全行程，
不使用持杯方案的“最多额外闭合1毫米”限制；两者丢手都停发目标，不自动回夹。

此前实机日志中实测始终为84.959毫米，2毫米领先上限把目标卡在82.959毫米；因此旧画面
的 `ACTIVE` 不能证明夹爪正在跟随。现在空载测试默认最多领先5毫米（与现有慢速闭合的
默认5毫米步长一致，CLI不允许更大），仍受5秒／2秒限速。目标不变时约每0.1秒重发；
目标偏离实测超过1毫米，持续1秒没有至少0.2毫米的同方向进展，就显示 `FAULT / NO RESPONSE`
并停止继续发令。故障锁定后丢手重入不会自动重试，需退出检查并重启。

力参数改为0.50，维持项目现有0.50上限；[厂商ROS接口](https://github.com/agilexrobotics/agx_arm_ros/blob/ros2/README_EN.md)
列出的范围从0.5开始，但这不能证明直接调用Python SDK时旧0.30一定被固件拒绝。
5毫米领先量用于避免旧2毫米限制长期卡住，并非已经测得硬件死区；以上修改未操作真机验证。

暂停、故障、退出后，最后一个至多领先5毫米的小目标仍可能完成，不能保证机械瞬间刹停。
退出不额外开合夹爪或切换机械臂使能。记录保存在 `logs/pinch_gripper/<时间>/samples.jsonl`，
包括学习到的端点、每次成功调用SDK发送的目标、发送次数、实测开口／力、驱动使能和
反馈新鲜度；若收到 `0x159` 控制帧，也单独记录，其含义是观测到控制报文，不能当成
夹爪接受／完成动作的确认。

<a id="src-easychange--双手递杯比例开合已接入主伺服"></a>

##### 双手递杯：比例开合已接入主伺服

通过显式开关 `--gesture-handover` 启用，必须配合 `--hand-camera-center`，
不与 `--servo-follow-only` 同时使用。
按已确认的单人双手操作设计；只锁定左右手身份，不识别人员身份。
原来的跟随测试和旧递送入口保持原行为；这个开关使用新的双手交接流程：

1. 先只伸出接杯手。连续识别3帧后锁定其左右身份；跟随这只手，另一只手出现也不会抢走目标。
2. **跟随目标仍为5厘米**；准备交接的距离独立设为TCP到掌心**不超过15厘米**
   （`--gesture-ready-distance 0.15`）。掌心距画面中心小于12像素，并且掌心在机器人
   基座坐标里**连续停稳3秒**，就进入交接待命，不必等接杯手先消失。单纯追着移动的手
   保持居中不算停稳。停稳初始容差为1厘米：计时期间三维位置包围盒的对角线不超过10毫米，
   可用 `--gesture-still-tolerance-mm` 调整；这是待实测验证的初始值。计时用实际经过的秒数，
   通过 `--gesture-stable-seconds` 设置，不受旧 `--handover-stable-frames` 控制。
   **待命前**丢手、深度失效、不居中、距离不满足或有效帧间隔超过0.25秒，都重新计时。
   **松夹前**，A手新的有效三维位置偏离待命位置超过上述1厘米容差、不再居中或离开准备距离，
   都撤销松夹授权并恢复跟随。保留已学端点，但作废旧张开请求；A重新稳定3秒后需要B重新捏合确认。
   单纯遮挡或深度失效不等同于撤回；二维仍可见但明显偏离记忆投影时也会撤销授权，等待新深度。
   这里量的是TCP到掌心；停稳仅用于进入待命，不能证明杯子已经被人接稳。
3. 进入待命时，把阻抗目标固定到当前实际姿态，机械臂原地保持。另一只手先捏合约1秒、
   充分张开约1秒以学习范围；**学习期间不动夹爪**。
4. 出现 `GESTURE_ARM` 后，再捏合并稳定约0.4秒，进入 `GESTURE_READY`；**这时仍不发送夹爪目标**，
   保持原抓取夹持指令。B随后主动张开，且A仍满足交接条件、机械臂已停稳，才开始比例开合。
   同一帧A移动与B张开同时发生时，A优先，禁止松夹。之后不用按键。
   0%对应原夹杯开口附近，最多额外收紧1毫米；100%对应允许的全开位置，默认85毫米。
   **持杯时0%不是把夹爪闭到0毫米。** 中间开度按这个允许区间连续映射。
5. **第一条松夹目标发送前即锁定 `release_started`**，本轮不再恢复A手跟随；不等到全开才停止跟随。
   不存在“部分松开后继续追手”的路径。控制手丢失、出现两个同侧可信候选、身份不明或画面过期时，
   **停发夹爪目标，保持当前开口，
   不自动回夹**。无论开到多少都生效，不需要先确认全开。同一只控制手连续识别3帧且机械臂
   静止后，已开始松夹的流程从当前实测开口恢复比例控制；未开始松夹时则要求重新捏合确认。
   松夹后如A相对待命位置持续偏移超过5厘米、有效测量持续0.5秒，进入 `HANDOVER_CANCELLED`，
   夹爪保持当前开口、机械臂原地保持，不自动回夹或追赶；丢手本身不作为撤回证据。
6. 两指给出全开目标，且3份不同时间戳的夹爪反馈确认到达全开附近（1毫米容差），本次交接结束。
   此后停止手势控制，也不自动撤退；机械臂继续原地保持，直到用户退出。

2026-10-25增加有限位置记忆，仅作用于上述手势交接的**待命前、尚未松夹**阶段：

- A手此前连续至少0.3秒有可靠三维测量，位置包围盒变化不超过1厘米；现在只有深度失效，
  RGB中同一只A手仍可信且与记忆点投影相符，才允许一次有限接近。
- 记忆保存最后实测的基座坐标和采集时间。最长0.3秒、最多额外3毫米、线速度最高1厘米/秒，
  任一预算达到就停止；3毫米同时检查新参考累计路径和实测TCP累计路径，不能重复使用旧坐标刷新预算。
  开始时重设当前实际姿态的阻抗保持，避免把此前位置领先量也带进记忆接近。
- A手二维也消失、身份不明、图像与记忆不符、相机过期、预算耗尽或松夹已开始时，不使用记忆继续运动。
  必须取得新的可信三维测量才可能重新获得预算。安全保护和求解检查照常生效。
- 记忆不刷新“最后有效三维测量”时间、不累计稳定3秒、不产生松夹授权。预览显示 `MEMORY_APPROACH`，
  诊断独立记录 `hand_memory`；无效深度仍标为无效，不伪装成实测。可用 `--no-hand-memory-approach` 关闭。
- 上述限制是软件指令与反馈检查，不保证物理瞬间停止，也不能用来跨越任意大的相机盲区。

以上已接入主伺服及抓取成功后的同一入口；力反馈仍只记录，不用于判断接稳或触发松夹。

开合参考限速仍为全允许行程张开5秒、闭合2秒，目标最多领先实测5毫米；这些是指令约束，
不是实机响应保证。丢手后不再发送新目标，但最后已发送的小目标仍可能完成，不能保证瞬间刹停。
额外闭合下限从启动时新鲜的**实测夹杯开口**固定计算，不跟着后续开度漂移。
抓取切到伺服时保留抓取阶段最后的实际夹持指令，不用更宽的测量值悄悄替换承载指令。
夹爪力参数不超过原抓取设置和0.50上限。关节力矩继续通过 `--servo-diagnostics` 记录，
仅作为观察量，不触发松夹。

图中这类很小的假手，现已先检查候选关键点是否有效、掌宽是否至少15像素，再计数。
空夹爪脚本也复用这个筛选；两只几何可信的手不会按“谁大就选谁”处理。
空夹爪预览中被剔除的候选显示为灰色，并标记 `ignored`，不参与比例计算。
这能减少小候选误检造成的暂停，**不能保证剔除所有看似合理的假骨架或左右标签错误**，
没有重训练模型。诊断记录候选数、剔除原因、手的角色、交接阶段、比例和夹爪开口。
画面及日志同时显示停稳计时、待命是否已锁定和未满足条件的原因；尚无有效三维目标时也显示状态。

2026-10-23远距离接近保护已调整（仅 `--hand-camera-center` 人手跟随）：

- 远处但连续识别、深度有效的人手，允许按当前速度逐步接近；不会再因为距最终目标
  超过20厘米、持续1秒就同时停止接近和居中。最终交接距离仍是下面命令设置的5厘米。
- 跟踪误差改查**已经安装的阻抗位置／关节参考**与实测反馈，原来的15毫米位置领先、
  0.03弧度关节领先及速度、力矩、目标跳变、关节限位保护继续生效。
- 即使手在模型估算的最远范围以外，也允许在速度、关节与参考领先限制内逐步靠近；
  不会因为最终够不到手就提前停在原处。URDF最外侧边界球只记录诊断，
  `outside_reach_bound=true` 不触发暂停；稳定跳变目标的重新接收也遵循这一规则。
- 因姿态、关节限制或实际跟不上而无法继续取得进展时暂停。连续3秒，实测关节运动对
  “距离＋居中”任务的有效改善不足等效2毫米，就暂停。小幅居中时门槛降为剩余任务
  误差的20%（取两者较小值）；这里的等效毫米包含图像任务权重，不是TCP路径长度。
  手自己靠近、深度抖动或主机参考向前走，不算机械臂取得进展。
- 暂停后同一位置不会定时重试；手从暂停位置移动至少2厘米后才允许重新尝试，
  仍需通过已有的有效帧／目标跳变确认。日志及预览给出
  `hand_approach_stalled_hold` 或 `reference_tracking_hold`；触及关节保护范围也会暂停。
  这些暂停表示软件保护条件已触发，不证明机械臂已达到全部姿态中的最远位置。
  详细数值在诊断的
  `camera_center.execution_safety` 中。

以上停滞时间和进展门槛是首版软件参数，已做离线验证，未验证真机响应；本次没有调整
相机配置，持瓶遮挡和最大深度分辨率的近距离盲区仍需单独处理。

下面用于**已经夹住杯子后，单独运行跟随与手势交接**，沿用已有跟随速度；空爪对比跟随
也可沿用这条命令（空爪开口附近仅有很小的手势开合余量）：

[历史命令已集中到 HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md#legacy-easychange-command-19)。

主流程已经由MIT后端持有控制权，**这里不加空夹爪脚本的 `--prepare-can-hold`**，不会在MIT运行中
切回J模式或新建第二个夹爪CAN连接。带 `--execute` 会真实跟随和开合；本次合入只做了离线验证，
完整持杯交接尚未实测。

如需只看相机与状态流程，去掉 `--execute` 并显式加 `--gesture-preview-grip-width-mm 40`
（40只是例子，表示模拟起始开口，不是读到的硬件数据）。预览不连接CAN；真机执行时禁止
这个模拟参数，必须从新鲜反馈读取夹持开口。抓取成功后自动接入时，在原 `--phase all`
命令中加 `--enable-servo-delivery --gesture-handover --delivery-distance 0.05`，并移除
`--servo-follow-only`；其他抓取参数沿用原命令。

<a id="src-easychange--6-d435系列最大分辨率与深度去噪"></a>

#### 6. D435系列最大分辨率与深度去噪

2026-10-22只读枚举确认：序列号`243622072771`实际报告型号为 **D435IF**，支持彩色
`1920×1080@30`、原生深度`1280×720@30`。`config/pipeline.yaml`现已设为这两路最大模式，
不能把深度也设成1920×1080；输出深度对齐到1080p彩色图，不等于原生深度分辨率提升到1080p。

SDK主流程的空间去噪、时间去噪和独立补洞已全部开启，保留`High Density`、红外发射器和
激光功率360。滤波链为：深度对齐→转视差→空间滤波→时间滤波→转回深度→补洞。
空间滤波使用2次迭代、alpha=0.5、delta=20、4像素补洞；时间滤波alpha=0.4、delta=20，
只允许近期有效历史，不使用无限保留；独立补洞使用邻近较近值。
**降采样保持关闭**，因为它会降低深度分辨率；这些选项的含义见
[SDK滤波说明](https://github.com/realsenseai/librealsense/blob/master/doc/post-processing-filters.md)。

当前配置：

```yaml
wrist_camera:
  serial: "243622072771"
  width: 1920
  height: 1080
  fps: 30
  depth_width: 1280
  depth_height: 720
  depth_fps: 30
  depth_filters: all
  depth_preset: high_density
  emitter_enabled: true
  laser_power: 360
```

**命令行会覆盖YAML**。旧命令里的`--camera-width 640 --camera-height 480`要删除或改成下面的参数，
其余跟随/交接参数沿用本文件上一节的完整命令：

[历史命令已集中到 HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md#legacy-easychange-command-20)。

`--camera-depth-filters off`可关闭后处理。未指定独立深度宽高/帧率时，SDK保持兼容，沿用彩色参数。
不读取本配置的独立旧测试脚本仍使用其自身参数。启动日志应包含：

```text
[camera] visual_preset=... (high_density)
[camera] emitter_enabled=1
[camera] laser_power=360/360
[camera] RGB=1920x1080@30; depth=1280x720@30
[camera] depth_filters=all; decimation=off; raw aligned depth retained when filtering
```

已只启动相机读取12帧，确认两路最大模式同时出图、滤波链可运行，整帧读取及处理约38毫秒；
这是相机测试，不包含MediaPipe、机械臂控制和预览负载，不能当作端到端30fps的保证。
滤波可能降低实时性；采集侧丢弃排队旧帧，避免积压后逐帧追赶，帧龄包含对齐及滤波耗时。

随后`2026-10-22_21-12-06`真实执行在启动阶段出现关节反馈103.2毫秒未更新，触发100毫秒
保护。之前的单相机验证不足以验证与控制并行运行；该次测试**没有证明最大画质组合可稳定上机**。
合成帧测试也发现SDK滤波会阻塞同进程Python接收线程。全滤波模式现自动使用独立相机进程，
通过两个有锁共享图像缓冲区传递最新RGB/深度，避免图像大包序列化和SDK滤波占用控制进程。
相机子进程不继承机械臂连接，并禁止打开CAN；异常会向父进程报告，不自动重启或复位机械臂。
独立伺服入口先完成首次人手推理预热，再创建机械臂后端。控制的100毫秒反馈保护保持原值。
以上为隔离与启动顺序修复，仍需区分不连接CAN的并行测试和真实控制验证。
修复后已进行50帧“真实相机＋MediaPipe＋预览数据序列化＋模拟接收/控制线程”并行检查：
模拟接收线程最大间隔4.99毫秒，模拟控制线程最大间隔8.71毫秒，模拟反馈最大年龄3.20毫秒；
从相机收帧到推理完成的帧龄中位数66.81毫秒、P95为76.13毫秒。该检查没有连接CAN，
没有发送机械臂/夹爪命令，不能替代真实CAN负载及设备反馈验证。

补洞和时间历史可能产生当前帧未实测的值。相机保留同帧未滤波的对齐深度，手部伺服只使用
当前原始深度有效且在允许距离内的位置上的滤波结果，**不会仅凭补洞把原先0/5变成可运动目标**。
抓取采集时额外保存`depth_raw_m.npy`；纯相机伺服诊断的NPZ同时保留原始、滤波和实际用于跟踪的
深度，便于检查“确实没读数”还是“被范围过滤”。相机验证没有证明此前的手部深度故障已解决。

激光功率设置后，设备预设名称可能显示为`Custom`，表示在`High Density`基础上覆盖了设置。

<a id="src-easychange--7-夹爪接近阶段的距离阈值"></a>

#### 7. 夹爪接近阶段的距离阈值

手眼标定不包含默认桌面高度。桌面高度是抓取运行参数`TABLE_Z`，与手眼标定JSON无关。

本次日志是：

```text
source=environment
phase=target_approach
gripper_finger_+1 clearance=3.5mm, required >= 5.0mm
```

因此这次不是`TABLE_Z`触发，而是最终抓取接近阶段的“手指—环境点云”阈值触发。

<a id="src-easychange--已修复接近阶段容差参数实际生效"></a>

##### 已修复：接近阶段容差参数实际生效

`real_nero_grasp/collision.py` 已接入 `motion_runtime_target_approach_finger_clearance_slack`。按安全脚本原有配置，规划仍要求 5 mm；只有最终接近时打开夹指对环境的运行阈值为 `5 mm - 2 mm = 3 mm`。本体、相机、连杆和其他阶段不使用这项接近容差，原有自由运动手指容差也没有改变。

这不是关闭碰撞保护：小于 3 mm 的接近夹指间隙仍会按现有连续采样规则触发停止。执行前新增 `[motion][clearance-policy]` 日志，方便核对生效值。17:05 的触发记录由原 4.83/5 mm 改为 4.83/3 mm；只证明保存的记录在新规则下通过，不证明未来运动或实物间隙。

`--grasp-table-reference-z 0` 也已支持中心单视角和多视角，目标现有融合不变，各原始环境视角单独注册；完整命令和验证顺序见 [HRI_TEST_COMMANDS.md 第9节](../../HRI_TEST_COMMANDS.md)。运行时只对打开夹指应用接近容差，规划检查、桌面检查和接触确认仍保留。

<a id="src-easychange--桌面高度单独设置"></a>

##### 桌面高度单独设置

`scripts/run_grasp_safe.sh`中的默认值是：

[历史命令已集中到 HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md#legacy-easychange-command-21)。

如果实际桌面在机械臂`base_link`坐标系中更低，用实测值覆盖，例如实测为`-0.05m`：

[历史命令已集中到 HRI_TEST_COMMANDS.md](../../HRI_TEST_COMMANDS.md#legacy-easychange-command-22)。

必须使用`base_link`坐标系下的实际值，`-0.05m`只是示例。修改`TABLE_Z`只影响桌面高度保护，不会改变本次`source=environment`的手指—点云阈值。

<a id="src-easychange--临时方法的影响"></a>

##### 临时方法的影响

在代码接入专用slack之前，把`MOTION_RUNTIME_STOP_CLEARANCE`改为`0.003`虽然可以让本次`3.5mm`通过，但它会同时将机械臂、相机和夹爪本体的全局运行阈值降为`3mm`，不如上面的定向修改安全。


</details>
