# Compact v3 字段映射与首版 FiLM 条件设计

原始 ZIP 只读。逐条派生审计的身份键为 `(scene_id, candidate_id, variant_id)`。同源组为 `(scene_id, candidate_id)`，划分训练和验证时先锁定整个场景，再保留候选组和全部派生样本。两场的内部目录都叫 `scene_0001`，以 `scene_meta.scene_id` 为全局场景身份。

这批数据只有两个场景级初始构型，且构型与物体、摆放和障碍布局一起变化。留一场验证可检查代码和数据接口。M3 需要在同一目标和场景中有变化的关节起点，以及相近关节构型下有变化的障碍布局，才能判断条件本身带来的收益。

| 来源 | 原始字段 | 派生字段或用途 |
|---|---|---|
| `scene_meta.json` | `schema_version`, `scene_id`, `units`, `pose_frame`, `gripper_reference` | 版本 3、全局关联键、米/rad、base_link、canonical asset root |
| `scene_meta.json` | `q_generation_start`, `q_planning_start`, `joint_state_consistency` | 两次实测关节与时间戳。前者为输入和主 IK 起点，后者单独用于敏感性检查 |
| `scene_meta.json` | `T_base_camera`, `T_base_object_points`, `T_base_genx_centered_camera`, `genx_model.model_input_origin_camera_m`, `T_genx_asset_tcp` | 点云与抓姿的共享坐标转换。基座下的模型输入原点可由中心相机变换的平移列取得 |
| `scene_meta.json` | `table_height_m`, `required_table_clearance_m`, `pregrasp_offset_m`, `environment_map`, `configuration.tcp_offset` | 桌面、已过滤环境及机器人几何配置。桌面阈值不从下游拒绝状态反推 |
| `scene_meta.json` | `genx_model`, `gripper_model`, `configuration_files` | 模型、采样、数据、URDF 及资产身份 |
| `object_points.npy` | base_link、float32、N×3 | 保存的是模型使用点恢复到基座后的副本。通过记录变换取得去中心化相机表示，再进入冻结编码器的实际点云格式转换 |
| `environment_points.npy` | base_link、float32、M×3 | 已经规划场景过滤的环境点；环境特征从实际可提供的场景数据计算 |
| `raw_grasps.json` | `candidate_id`, `generation_scene_id`, `pose_base_asset`, `genx_score`, `sampler_pass`, `sample_index`, `retained_by_sampler_topk` | 原始候选键、位姿、评分及排序溯源，全候选分母使用过滤前集合 |
| `raw_grasps.json` | `table`, `table_clearance_m`, `ik`, `collision`, `full_path`, `failure_category`, `failure_stage` | 保留各阶段独立证据。桌面测试通过或失败只写入对应阶段 |
| `refined_grasps.json` | `candidate_id`, `variant_id`, `generation_scene_id`, `planning_scene_id`, `generation_state_ref` | 候选和场景关联、训练分组、q 引用来源 |
| `refined_grasps.json` | `pose_base_asset`, `measured_pose_base_tcp`, `measured_joints_rad`, `pregrasp_pose_base_tcp`, `pregrasp_pose_base_flange` | 人工目标、实测 FK 和参考点交叉校验；用于监督目标或审计 |
| `refined_grasps.json` | `method`, `operator_visual_usable`, `label_source` | `manual_refined` 与人工标签来源 |
| `refined_grasps.json` | `ik`, `full_path`, `executed`, `execution_started`, `physical_grasp_success` | 原值保存。人工确认和新增离线证据提供规范化的 `ik_feasible`；路径、运动事件和抬升状态缺证时为 `unknown` |
| 包外 `experiment_result.json` | `target.selected_label`, `stage_events`, `outcome` | 物体类别、运行级运动信息和异常；当前没有可核实的持久实例 object_id |

## Stage 1 的 1207 训练对照

[P1 配置](../configs/stage1_1207_p1.yaml)启用 `mask_failed_training`。按原规则划分场景后，仅将训练集中 `physical_grasp_success == false` 的目标及对应纠偏对权重置零。保持原同源组分母、顺序及验证和测试标签。未知结果仍作为弱监督，不能计入实抓成功。有效计数与屏蔽 ID 见训练输出 `split_manifest.json` 的 `audit.active_train`。

[D10 配置](../configs/stage1_1207_p1_drop10.yaml)另外设置 `train_object_drop: 0.10`。每个训练场景按种子生成一个固定的目标点云子集，偶数轮使用，奇数轮使用原始观测。重算目标编码和局部观测特征。保持环境点云、坐标原点、桌面、起始关节、目标位姿及纠偏标签。两个开关默认关闭，均不进入推理。

## 坐标约定

Stage 1 的 [A1 配置](../configs/stage1_1207_reg_a1.yaml)使用 `use_recorded_table_plane: true`。优先读取 `configuration.table_plane` 的基座系向上单位平面 `[nx, ny, nz, d]`，点到桌面有符号距离为 `n·p + d`，传给特征函数的平面偏置为 `-d`。倾斜桌面记录中的 `table_height_m` 可能是桌面坐标系的零高度。无平面时回退到基座系水平桌面 `z = table_height_m`。旧训练配置和旧权重仍沿用原水平条件。该开关只改变环境、桌面和障碍特征，不改动抓姿、坐标变换或监督标签。

`T_A_B` 表示把 B 坐标中的点变换到 A。记 `C` 为 GenX 实际消费的去中心化相机系，`A` 为 canonical asset，`L` 为 URDF 的 `link7`，`B` 为 base_link。M0.5 用相同的变换定义校验 48 条数据。

- GenX 干净抓姿为 `T_C_A = inv(T_B_C) @ T_B_A`。上线解码后用 `T_B_A = T_B_C @ T_C_A`。
- `T_B_TCP = T_B_A @ T_A_TCP`。实测 TCP 还原 canonical asset 时右乘 `inv(T_A_TCP)`。
- `T_B_L = T_B_TCP @ inv(T_L_TCP)` 为 IK 目标。两场 `T_L_TCP` 平移为 `[0.165, 0, -0.025] m`，旋转为单位矩阵，来自记录的 `configuration.tcp_offset`。
- `T_B_C = T_B_camera @ Trans(model_input_origin_camera_m)`。按该式核对两场的闭环误差不超过 `5.56e-17`。记录的资产到 TCP 变换也可按两个 URDF 固定关节和 TCP offset 重算。点云位置使用列向量约定，旋转矩阵正交且行列式为 +1。

## M1 固定维度输入设计

M1 采用可在两端复现的几何环境编码。特征向量及其版本、原点定义、点云处理、归一化和边界参数随 Adapter 配置导出。网络只读取采样时可取得的数据。实测结果见 [M1 实施报告](M1_IMPLEMENTATION_REPORT.md)。

| 条件 | 维度 | 首版构造 |
|---|---:|---|
| `z_obj` | 512 | 冻结 GenX 的实际 `ptv3vanilla` 场景嵌入。使用原点云坐标与内部处理，场景级计算后按候选索引展开。实际通道数在运行时检查 |
| `z_env` | 17 | 在 base_link 中以 GenX 目标中心为原点，取半径 0.35 m 局部环境。对桌面以上超过 0.015 m 的障碍点按基座 XYZ 符号分成 8 个八分区，每区计算占局部障碍点比例及最近距离/0.35。空区取 (0,1)，加 1 维环境有效标记区别有效空场景与缺测。裁剪范围是首版配置，后续可用轻量 PointNet 对照 |
| `z_table` | 6 | 向上的单位法向 `n` (3)、以米计的平面高度或平面偏置 `d` (1)、目标中心的有符号平面距离 `n·c-d` (1)、采样场景配置的净空余量 (1)。当前水平桌面用 `n=[0,0,1]` 和 `d=table_height_m`；在线实际平面沿用同一方程 |
| `q_cur` | 7 | `q_generation_start.value_rad`，依 Nero URDF 的 `joint1…joint7`。用相同限位做区间归一化；超限应报错并保留审计证据 |
| `z_frame` | 9 | `T_base_genx_centered_camera` 的平移 (3) 与旋转前两列 (6)，表达目标在基座中的位置和相机方向。长度尺度固定在配置内，训练和推理一致 |
| `t_embed` | 64 | 用原 Scheduler 的实际整数时间步做固定 sinusoidal 嵌入；时间索引和步数沿用原进程 |
| `x_t`, `eps_base` | 6 + 6 | GenX 原生位姿编码及同形状的冻结原噪声预测，按候选拼接，保留上游编码尺度 |

FiLM 条件向量共 615 维，每候选输入向量 12 维。固定型号的 GenX 夹爪条件仍由原模型处理；变更夹爪几何、工作空间或特征尺度时重新验证 Adapter 权重兼容性。场景链路有缺失时保留缺测状态，桌面参数和转换缺失时不得填造。

## 监督与评价的边界

本轮用户补充的准入规则适用于 M1，覆盖开发规格第 5.3 节对首版正样本的完整路径要求。有效干净目标需为人工修正且终点 IK 可达。完整路径、闭爪和抬升有各自标签，未知值继续保留。

首版训练对 `T_C_A` 调用原 `matrix_to_rt` 构造 `x_0^*`。分别用位置、旋转 Scheduler 将同一时步的随机噪声加到对应 3 维切片，冻结网络的 `eps_base` 从真实 `x_t` 得到。每块监督量为该块的 `eps - eps_base`，按位置和旋转分别统计回归损失。

人工修正前后相对位姿 `inv(T_raw) @ T_refined` 可用于分析修正幅度、构造接近的纠偏配对。配对监督如需从固定 `x_t` 反解匹配干净目标的噪声，必须分别用两个 Scheduler 的累积 alpha，并处理极低噪声步。后续规划约束教师、可行性评分器或逐步约束梯度蒸馏为独立的研究选项。M1 的目标是学习人工修正且 IK 可达的抓姿分布，完整路径通过率及后处理收益由 M3 的实际离线对照确定。
