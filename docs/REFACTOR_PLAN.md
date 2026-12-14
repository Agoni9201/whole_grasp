# 杂物场景主动多视角扩散抓取系统改造计划（2026-12-09）

> **当前主力基线**：`stage1_1207_reg/best.pt`（真机 `test1207` Joint40 = 59.9%，5.1× 原生 GenX） + 在线 `Teacher v2`（4 状态 Log-Odds 证据场 + TCP 枢轴旋转引导，0.23s/32 抓姿）+ L2/L3 三层闭环。
> **施工原则**：严格按依赖顺序分阶段单变量推进，每阶段改完立刻跑单测与对应仿真验收，不混因。

---

## 执行总览与阶段顺序

| 阶段 | 包含条目 | 核心目标 |
|---|---|---|
| **阶段 1** | **第 9 项** | 先校直离线评测尺子（修正 `Both jaws ≤ 15 mm` 对瘦小物体的几何歧视） |
| **阶段 2** | **第 1、2 项** | 优化 Teacher v2（障碍物 margin + 统一 5 mm 体素“物体肚子”贴合项），并用新尺子单变量验证锁定 |
| **阶段 3A** | **第 6、7、8 项** | 救活三层闭环：对齐 L2/L1 全程 IK + 关强制中心视角 + 提高 MuJoCo 摩擦 |
| **阶段 3B** | **第 4、5 项** | 清理 L2 感知逻辑：去掉粗糙 NBV 耗时估计 + L2 判撞统一至共享 4 状态 SDF（保留障碍物 ID 并按穿透深度归因） |
| **阶段 4** | **第 3 项** | 在新 Teacher v2 定型后，对 Stage 2 离线蒸馏做公平对齐实验（换 `1207_reg` 底座 + 修 `eps_base` 错位 + 特征聚合改进） |

---

## 阶段 1：校直离线评测指标（第 9 项）

### 9. 用 MuJoCo 运动学对称闭合扫描替代 `Both jaws ≤ 15 mm`
- **问题根源**：现行指标在夹爪全开（100 mm 开口）状态下要求左右两指到目标表面均 ≤ 15 mm，任何宽度 < 70 mm 的物体（如香蕉、黄瓜、细棍）正常居中抓取在物理上都不可能通过。
- **涉及文件**：
  - `grasp_simulation/scripts/diag_guidance.py`（`OpenGripperCollision` 及 `measure_contact`）
  - 其他复用该口径的评测脚本（如 `diag_multiview_nbv_evidence_ablation.py`、`diag_stage2_head_to_head.py` 等）
- **具体改法与防坑约束**：
  1. **全开态检查**：保持全开态（`gripper_joint1 = +0.05`, `gripper_joint2 = -0.05`）检测——不撞非目标障碍物/桌面，且初始不穿模目标物体。
  2. **均匀步进闭合扫描（严禁使用二分查找）**：以固定小步长（如 `2.5–3 mm`，共 17–20 步）将 `gripper_joint1 / 2` 从 `±0.05 m` 同步闭合到 `0.0 m`，每步仅调用 `mj_kinematics` + `mj_geomDistance`（纯运动学，微秒级）。禁用二分查找以防偏心细棍被跳过漏判。
  3. **记录双指首次触碰位置**：分别记录左、右指首次碰到目标表面（`dist ≤ 1 mm`）时的闭合位置 `w_left`、`w_right`。
  4. **软分级、不硬拒偏心解**：
     - **有效判据（Effective）**：全开态无碰撞且闭合过程中**左、右两指均触碰目标**即判为有效抓姿（不因偏心一刀切淘汰，保留窄缝中的唯一可行解）；
     - **居中度指标**：单独记录左右触碰差值 `|w_left - w_right|` 作为附加质量指标与排序优先级（优先居中解，无居中解时保留偏心解）。
- **验收标准**：
  - 单元测试覆盖宽物体（苹果）、窄/细物体（香蕉/细棍，居中与偏心）、抓空气、初始穿模 4 类用例；
  - 用新尺子重评 `stage1_1207_reg` 与旧 `E2`（± Teacher v2），核实之前“双指贴合偏松 45.5% vs 61.5%”的真实情况。

---

## 阶段 2：优化 L1 在线引导 Teacher v2（第 1、2 项）

### 1. 下调障碍物避碰 margin（原 `8 mm`）
- **问题根源**：`OnlineGraspEnergy.__call__` 中 `obstacle_penetration(sweep, 0.008)` 的 8 mm 软缓冲在真机需要贴边/进窄缝抓取时仍会产生排斥惩罚。
- **涉及文件**：`genx_adapter/energy_guidance.py`（及对应配置项）
- **具体改法**：将 `0.008` 抽为可配置参数，单变量测试更小阈值（如 `0.000`, `0.002`, `0.003` m），结合阶段 1 新尺子选出最优值。

### 2. 统一 `support` 贴合项（5 mm 体素“物体肚子”零惩罚方案）
- **问题根源**：当前 `OnlineGraspEnergy.from_scene` 用 `np.quantile(np.linalg.norm(obj - center, axis=1), 0.65)` 计算 3D 球半径作为双指半宽 `span`，对细长物体（香蕉/细棍/胡萝卜）会顶到 45 mm（虚拟指宽 90 mm），拧歪横向抓姿；同时真机仅能拍到物体外表皮，不能强行把 TCP 拉向表皮。
- **涉及文件**：`genx_adapter/energy_guidance.py`
- **具体改法与防坑约束**：
  1. **直接复用现成 5 mm 体素网格，不使用 OBB**，保证对所有物体形状一套公式完全统一；
  2. **构建目标实心域（“物体肚子”）**：将目标表皮点云映射到 5 mm 网格并沿桌面法向向下填充，但**照顾悬空叠放物体（如 `red_cube_stack`）**——向下填充时一旦遇到**已占据的其他障碍物体素**或 **`Confirmed Free` 体素**即刻停止（绝不一路盲目拉到桌面，避免把垫底障碍物吞成目标肚子）；
  3. **零惩罚死区能量**：基于该目标实心域计算外部距离场，**仅惩罚 TCP 跑出目标实心域的外部距离平方**——TCP 在物体肚子里惩罚严格为 `0`（不往表皮拽），一旦被避障推飞出物体外立刻平滑拉回。
- **验收标准**：
  - `genx_adapter` 全部单测通过，新增 `red_cube_stack` 悬空目标肚子不吞并垫底障碍物的单测；
  - 用阶段 1 新尺子在 7 场景（4 Dev + 3 Held-out）做单变量对比，锁定最终 Teacher v2 参数。

---

## 阶段 3A：打通三层闭环与仿真物理对齐（第 6、7、8 项）

### 6. 关闭 `center_view_first` 强制拍中心视角
- **涉及文件**：`grasp_simulation/sim_framework/state_machine.py`、`active_bridge.py`、配置 YAML
- **具体改法**：取消每次清障/抓取前强制飞中心视角拍一帧的硬逻辑，改为仅当当前视野证据不足（无 `supported` 可行抓姿或目标点云缺失）时按需触发。

### 7. 对齐 L2 与 L1 的全程 IK 预检标准
- **问题根源**：L2 探针只查终点 `Endpoint IK`，而 L1 执行器要求 `pregrasp → grasp → lift` 全程轨迹满足关节限位且无碰撞，导致远端边缘障碍物在 L1 预检被全拒（此前 2/4 闭环 `CLEAR_FAILED` 的直接病因）。
- **涉及文件**：`grasp_simulation/sim_framework/active_bridge.py`、`executor.py`
- **具体改法**：在 L2 放行候选抓姿前，复用到 L1 同一套 `pregrasp → grasp → lift` 全程 IK 与限位校验（可先用终点 IK 快筛，再对通过者查全程轨迹），确保 L2 放行即 L1 可执行。

### 8. 提高 MuJoCo 夹爪与物体接触摩擦力
- **涉及文件**：`grasp_simulation` 下夹爪/物体 MuJoCo XML 或环境摩擦配置
- **具体改法**：调高仿真里夹爪指垫与光滑刚体（如苹果）的接触摩擦系数（如滑动/扭转摩擦对齐真机软指垫），减少抬升与保持阶段的虚假滑脱。
- **验收标准**：
  - `sim_framework` 单测全绿；
  - 用 `stage1_1207_reg` + 阶段 2 新 Teacher v2 跑齐 4 闭环场景（重点验证 `real_cucumber_clutter` / `real_bottle_sideways` 是否救活、苹果是否减少滑脱）及 7 场景完整闭环表。

---

## 阶段 3B：重构 L2 主动感知的耗时估计与判撞标准（第 4、5 项）

### 4. 去掉粗糙的 NBV 直线移动耗时估计
- **问题根源**：`est_time_s = 0.8 + dist / 0.25` 仅算相机 3D 直线距离，忽略机械臂关节大幅转腕耗时。
- **涉及文件**：`grasp_simulation/sim_framework/active_bridge.py`（`_view_ranking`）
- **具体改法**：去掉直线耗时估测；改为直接按信息增益降序取首个 IK 可达且 `_safe_view_path` 无碰撞的视角（或仅对 Top-5 候选计算真实 `ContinuousJointCurve.duration` 作为分母）。

### 5. 统一 L2 判撞至共享 4 状态 SDF（保留障碍物 ID + 按穿透深度归因）
- **问题根源**：L2 探针目前用“手写尺寸盒子 + 只要 1 个噪声点落入即判死”，既容易被深度/分割噪声误杀，又与 Teacher v2（4 状态 SDF）和 L1（MuJoCo 网格）三套标准打架，且只傻数点数不看穿透深度。
- **涉及文件**：`grasp_simulation/sim_framework/_grasp_probe.py`、`active_bridge.py`
- **具体改法与防坑约束**：
  1. 改用与 Teacher v2 共享的 **4 状态 SDF + 夹爪 CAD 扫掠点**进行碰撞检测；
  2. 引入**穿透深度阈值**（如 `> 2 mm`）+ **最小命中点数阈值**，彻底消除单点深度噪声误杀；
  3. **严禁丢失障碍物 ID（`blockers`）**：对筛出的真实穿透点，保留将其映射回多视角深度/障碍物点云 `non_target_instance_ids` 的归因逻辑；
  4. **按穿透深度加权计算 `blocking_ratio`**：用每个障碍物 ID 对应的穿透深度之和（而非简单点数计数）归一化，让 L3 VLM 准确优先清除挡得最狠的障碍物。
- **验收标准**：
  - 单元测试验证单点噪声不再误杀、真实穿透能准确归因到对应 `instance_id` 且穿透越深权重越高；
  - 复跑 7 场景三层闭环对比，确认视角数、耗时与成功率均优于或持平阶段 3A。

---

## 阶段 4：Stage 2 离线蒸馏公平对齐实验（第 3 项，放最后）

### 3. 基于 `stage1_1207_reg` 与新 Teacher v2 重探 Stage 2 对齐
- **前提**：必须等阶段 2 的新 Teacher v2 定型后再做，避免老师改动导致重训返工。
- **涉及文件**：
  - `genx_adapter/configs/stage2_1207_v2.yaml`
  - `genx_adapter/train_stage2.py`
  - `genx_adapter/local_geometry.py`
  - `genx_adapter/model.py`
- **具体改法**：
  1. **换底座 + 正则化**：`init_weights` 从过拟合的 `stage1_1207_run01/best.pt` 换为 `stage1_1207_reg/best.pt`，补上 `weight_decay: 0.01`；
  2. **修复输入姿态错位 Bug**：将 `LocalGeometry.query_step` 查 32 锚点 SDF 时传入的 `eps_base` 改为 `eps_s1`（确保学生看到的障碍物位置与老师实际求导的 $\hat{x}_0^{\text{s1}}$ 完全一致）；
  3. **改进局部特征聚合与评估多步漂移**：审视 `LocalGeometryEncoder` 中 `max/mean` 池化对逐指空间力矩信息的压缩损失，训练完成后用阶段 1 新尺子在 7 场景同台对比，最终定案 Stage 2 在论文中的定位（主方法 / 消融对照 / 移除）。
