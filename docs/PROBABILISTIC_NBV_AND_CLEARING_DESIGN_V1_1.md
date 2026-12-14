# Whole-grasp 主动视角选择与遮挡清障决策完整设计方案（V1.1）

> **文档说明**：本文档汇总了 `whole-grasp` 项目中**基于目标空间距离约束与抓取潜力引导的主动视角选择方法（`probabilistic_nbv` V1.1）**以及**两阶段“能绕则看、卡爪再清”遮挡清障决策优化方案**。文档中的所有坐标系、标定路径、候选池数量、相机参数和模块接口均已对照当前仓库代码与实测归档核实。

---

## 1. 设计目标与核心原则

### 1.1 方法定位

- **主动视角选择（`probabilistic_nbv`）**：面向 Nero 七自由度机械臂、眼在手上的 Orbbec Gemini 335 RGB-D 相机和平行双指夹爪（100 mm / 85 mm 开口），在桌面及杂乱场景（目标默认位于场景中心 40×40 cm 工作区内）中，以尽量少的观察次数、极低运动代价和清晰避障能力，获取**有利于抓取的真实几何信息**，而非追求物体完整重建。
- **遮挡与清障决策优化（Grasp-Driven Clearing）**：彻底解耦“视觉遮挡”与“物理阻塞”，避免仅凭单帧 2D 遮挡率产生不必要的清障（假阳性）或漏掉 0 遮挡却卡死夹爪的邻居物体（假阴性）。

### 1.2 核心架构原则

1. **只替换视角选择与直达观察顺序，不改变视角选择之外的任何部分**：
   - 多视角后的**点云配准、桌面对齐、目标与环境点云融合、目标分割、最终 GraspGenX 抓取规划与执行、原有清障执行** 100% 沿用现有旧方案。
   - 保留原有视角选择策略（`--active-view-strategy legacy`，默认），新方法以独立可选策略 `--active-view-strategy probabilistic_nbv` 接入。
2. **地图与最终抓取解耦**：5 mm 概率体素地图仅服务于空间不确定性表达与视角评价；最终抓取始终采用原有高精度真实融合点云与原有安全检查。
3. **占据、任务价值与物理遮挡严格分离**：绝不将距离权重、Amodal 先验或 GenX 抓取潜力写入占据概率；虚拟观测绝不写回真实地图。
4. **取消额外中心观察与强制返回中心**：从当前机械臂关节位置直接规划至下一安全视角。
5. **安全约束不可妥协**：任何高信息收益不得抵消 IK、关节限位、自碰撞、场景/桌面碰撞或轨迹安全检查。

### 1.3 V1.1 相对 V1.0 的核心定案更新

| 维度 | V1.0 原设想 | V1.1 实测与商定定案 |
|---|---|---|
| 候选视角池 | 理论 336 球壳（50/55/60 cm，统一滚转） | **75 组实测高安全固定候选**（棱柱间隙 $\ge 5\text{ mm}$、关节裕度 $\ge 1.5^\circ$、含专用 `roll_deg` 与 `joints_deg`） |
| 桌面参考 | 水平 `z = -0.008 m` | 复用接触标定的 **1.51° 倾斜平面 `TablePlane`**；固定球心 `center_base_m = [-0.4267, -0.0939, +0.0044]` m |
| 可见性模型 | `R1`（未知无限穿透）/ `R2`（5 mm 下 13 cm 空气早死） | 默认 **`R1_soft` 三态分段透射**（已知空闲 $1.0$、已知占据 $0.0$ + 5 mm 非目标膨胀、ROI 内未知 $\gamma=0.92$），兼容 `R1`、`R2` |
| 信息熵计分 | 绝对二元熵 $H_i$（已知空闲仍有 0.88 刷分） | **有效信息熵 $\tilde{H}_i$**（已确认空闲体素置 0，彻底消除空气刷分） |
| 射线评分模式 | 336→64→16 三级粗到精 | **全量 `160×90` 统一精评**（等比例对应 Orbbec 1280×720，配合零近似 ROI 预裁剪，零粗筛偏差） |
| GenX 潜力过滤 | Top-20，桌面裕度 +5 mm | **先滤碰撞再取 Top-40**；观察潜力分支桌面裕度放宽至 **-10 mm**，场景障碍仅检查 `signed_height > 10 mm` 排除贴桌伪障碍 |
| 加速后端 | Numba | **PyTorch（GPU/CPU）+ NumPy 向量化**，不改动 `grasp_yolo26` 现有依赖 |
| 运动代价与规划 | 纯贪心 $\eta = 1.0$ | **近最优 $\eta = 0.90$ + 三级漏斗**（预存关节角直达 + 完整场景/自碰撞校验） |
| 清障决策 | 仅靠 2D 遮挡率或视角内 60% 射线阻挡 | **两阶段“能绕则看，卡爪再清”**（压覆硬遮挡粗筛 + 融合后抓取阻塞归因 `UnblockScore`） |

---

## 2. 整体系统架构

```mermaid
flowchart TD
    A["固定初始视角 RGB-D (Orbbec 1280×720)"] --> B["目标选择 / Visible / Amodal 分割"]
    B --> C{"阶段 A: 是否重度压覆且 75 视角均不可绕开?"}
    C -->|"是 (极端压覆)"| CL1["调用原有清障流程移除压覆障碍"]
    CL1 --> A
    C -->|"否 (常规/侧向遮挡)"| D["真实点云 + 5 mm 概率体素地图 (VoxelMap)"]
    D --> E["潜在目标空间 R_target + 距离权重 (M1/M2/M3)"]
    D --> F["现有 GenX 抓取潜力 (先滤碰撞再取 Top-40 + CAD 映射 A_i)"]
    K["75 组实测高安全候选池 (含预存 joints_rad)"] --> L["160×90 全量 DDA + ROI 预裁剪 (R1_soft / R1 / R2)"]
    D --> L
    E --> G["联合评分 G(v) = I_D(v) + lambda * I_G(v)"]
    F --> G
    L --> G
    G --> H["近最优 eta=0.90 + 三级漏斗 (预存关节/终点碰撞/全路径+自碰撞)"]
    H --> I{"预算未满且有安全视角?"}
    I -->|"是 (最多额外 2 次)"| J["从当前姿态直达执行最佳视角 + 采集 RGB-D"]
    J --> M["沿用旧方案: 重叠检查 / 桌面对齐 / 配准 T_scene / 点云融合"]
    M --> D
    I -->|"否 (达到 1+2 预算或无可行视角)"| N["沿用旧方案: 融合点云 + GenX 最终抓取规划与安全检查"]
    N --> O{"是否存在安全可执行抓取?"}
    O -->|"是"| P["执行最终安全抓取"]
    O -->|"否"| Q["阶段 B: 抓取阻塞归因 UnblockScore(o)"]
    Q --> R{"存在可移动阻塞物体 o*?"}
    R -->|"是"| CL2["精准清障移走 o* 并重新采集"]
    CL2 --> A
    R -->|"否 (撞不可移动障碍或无解)"| S["安全终止"]
```

---

## 3. 固定球心、标定参数与 75 组高安全候选池

### 3.1 仓库已核实的真实硬件与标定参数

| 项目 | 真实数值 / 来源 |
|---|---|
| 坐标系 | `base_link` |
| 固定观察球心 $\mathbf C$ | `[-0.4266864, -0.0939258, +0.0044031]` m（`artifacts/fixed_observation_ik_20261207/free_radius_prism_ik.json`） |
| 倾斜桌面平面 `TablePlane` | `[0.02601034, 0.00437808, 0.99965209, 0.00710789]`（倾角 1.51°，RMS 1.21 mm，`config/pipeline_orbbec.yaml`） |
| 目标默认工作区 | 场景中心 **40 × 40 × 25 cm** 范围内 |
| 手眼标定 ${}^{\text{flange}}T_{\text{cam}}$ | `config/2026-11-26_11-11-14_calibration.json`（PARK 方法，平移均值误差 3.04 mm，旋转 0.456°） |
| 相机与内参 | Orbbec Gemini 335，软件 D2C 对齐并去畸变，`1280×720`，`fx=691.71, fy=691.97, cx=642.16, cy=366.30`（实测 FOV **85.5° × 55.0°**），深度单位米（光轴 Z 值） |
| 夹爪轴向与预抓取 | Nero TCP `+X` 接近、`±Z` 开合（`nero_2f_100` / `nero_2f_85`），实机预抓取距离 `0.05 m` |

### 3.2 75 组高安全静态候选池

直接加载仓库归档 `free_radius_prism_ik.json`（原角度无碰撞解）与 `prism_neighbor_angles.json`（微调角度解），按严格安全门槛筛选：
- 静态禁入棱柱间隙 $\ge 5.0\text{ mm}$；
- 各关节距限位裕度 $\ge 1.5^\circ$；
- 微调方向偏离 $\le 10.0^\circ$，倾角 $< 90^\circ$。

经筛选剔除 2 组 0.05 mm 边界解及 6 组低于安全裕度的原角度解后，保留 **75 组高安全候选**（65 组原角度 + 10 组安全微调），每组均携带实测专用 `roll_deg` 与 `joints_deg`。经 URDF 正运动学（`base_link → link7` 右乘 ${}^{\text{flange}}T_{\text{cam}}$）交叉核验，全部候选位置误差 $< 1\text{ mm}$，最大光轴瞄准误差仅 **0.00139°**。

| 原始倾角层 | 入池原角度 | 入池微调 | 小计 | 半径范围 |
|---:|---:|---:|---:|---:|
| 20° | 14 | 0 | 14 | 40.56–50.00 cm |
| 30° | 10 | 4 | 14 | 40.64–50.00 cm |
| 35° | 10 | 2 | 12 | 42.12–50.00 cm |
| 45° | 9 | 0 | 9 | 43.42–50.00 cm |
| 55° | 8 | 1 | 9 | 44.09–50.00 cm |
| 60° | 8 | 1 | 9 | 42.11–67.66 cm |
| 75° | 6 | 2 | 8 | 37.46–70.28 cm |
| **合计** | **65** | **10** | **75** | **37.46–70.28 cm** |

---

## 4. 局部概率体素地图、逆传感器模型与有效信息熵

### 4.1 网格定义与倾斜桌面

- **网格范围**：水平以固定球心 `center_base_m[:2]` 为中心，范围 `[x_c - 0.4, x_c + 0.4) × [y_c - 0.4, y_c + 0.4)`；垂直范围 `[-0.008, 0.292)` m（完整包覆 1.51° 倾斜桌面）。
- **分辨率与规模**：5 mm 分辨率，`160 × 160 × 60 = 1,536,000` 体素。
- **状态存储**：保存对数几率 $L_i$、总观测次数 $n_i$、占据证据次数 $n_i^{occ}$、空闲证据次数 $n_i^{free}$、语义标签（`UNKNOWN / TARGET / NON_TARGET / TABLE`）与地图版本号 `version`；严格区分“从未观测（$n_i=0$）”与“证据冲突（$n_i^{occ}\ge 1, n_i^{free}\ge 1$）”。

### 4.2 真实深度逆传感器模型与单帧配准对齐

- **参数**：$p_0=0.50$，$p_{hit}=0.80$（$L_{hit}=1.3863$），$p_{miss}=0.30$（$L_{miss}=-0.8473$），截断 $[0.02, 0.98]$，占据判定阈值 $p_{occ}=0.70$，空闲判定阈值 $p_{free}=0.30$，表面前方保护带 `5 mm`。
- **更新规则**：
  1. 支持相机在地图外，先求射线与地图 AABB 交区间；
  2. 射线终点前 5 mm 之前穿越的体素记为空闲证据；5 mm 保护带内不更新空闲；终点体素记为占据证据；终点后方不更新；无效/超量程深度不产生空闲证据；
  3. **帧内去重且命中优先**：同帧内每个体素最多更新一次，命中与空闲冲突时优先保留命中；
  4. **单帧整帧配准同步对齐**：每轮补充视角更新地图时，必须使用**当前单帧经旧方案整帧场景配准矩阵 $T_{\text{scene}}$ 校正后的点云与经同一 $T_{\text{scene}}$ 校正后的当前帧相机光心**（绝不能用多帧融合全局点云从当前光心打射线，也不能将仅针对目标的局部 ICP 矩阵套用到整幅深度图）。

### 4.3 有效信息熵 $\tilde{H}_i$（消除空气刷分）

二元信息熵定义为：
$$
H_i = -p_i \log_2 p_i - (1 - p_i)\log_2(1 - p_i).
$$

单次观测后的已知空闲体素（$p_i=0.30$）原始熵仍高达 $0.8813$。若直接对 $H_i$ 求和，重复扫过已观测空闲空气的视角会刷出极高假分。V1.1 默认定义**有效信息熵**：

$$
\tilde{H}_i = \begin{cases}
0, & p_i \le p_{free}\ \text{且}\ n_i^{free} \ge 1 \quad (\text{已确认空闲不计信息收益}), \\
H_i, & \text{其他情况（未观测、已占据或证据冲突）}.
\end{cases}
$$

---

## 5. 潜在目标空间与 M1 / M2 / M3 距离权重

### 5.1 潜在目标空间 $\mathcal R_{target}$ 与公共评价区域 $\mathcal R_{eval}$

1. **Amodal 视锥构建**：统计可见目标点云在相机系深度的第 5–95 百分位数，前后各扩 60 mm 得 $[z_5-0.06, z_{95}+0.06]$；对 Amodal mask 按 `640×480` 基准缩放膨胀（基准 5 px），反投影并与桌面上方及地图范围求交；联合真实目标表面体素做 10 mm 欧氏外扩。
2. **无 Amodal 兜底**：自动回退为可见目标点云 PCA OBB 各向外扩 50 mm，并记录 `source = "obb_fallback"`。
3. **物理雕刻**：从 $\mathcal R_{target}$ 中排除倾斜桌面下方、明确非目标占据体素以及可靠空闲体素（随后续新视角自动雕刻掉多余推测体积），同时**始终保留真实目标表面体素**。
4. **公共评价区域 $\mathcal R_{eval}$**：取 $\mathcal R_{target}$ 的 3D AABB 各向外扩 150 mm，与地图和倾斜桌面上方求交，并排除明确非目标占据体素（非目标占据体素不计目标基础收益，但保留在 `VoxelMap` 中参与射线遮挡）；同步输出紧凑索引框 `eval_bbox_ijk` 供射线裁剪加速。

### 5.2 三种距离权重模型（$\sigma_d = 28.4\text{ mm}$）

$$
W(d) = \exp\left(-\frac{d^2}{2\sigma_d^2}\right),\qquad \sigma_d = 0.0284\ \mathrm{m}.
$$

- **M1（均匀）**：$W_i^{M1} = 1$（$\mathcal R_{eval}$ 内）；
- **M2（可见表面距离）**：$d_i^{M2}$ 为体素中心到真实目标点云的最近欧氏距离；
- **M3（默认，潜在目标空间距离）**：$d_i^{M3} = \operatorname{dist}(\mathbf x_i, \mathcal R_{target})$，$\mathcal R_{target}$ 内部权重为 `1.0`，外部连续高斯衰减。

---

## 6. 虚拟射线、ROI 预裁剪与 `R1_soft` 避障可见性

### 6.1 全量 `160×90` 批量 3D DDA 与零近似 ROI 预裁剪

- **全量精评（无粗筛偏差）**：按 Orbbec `1280×720`（16:9）等比例缩放为 **`160×90`**（14,400 条/视角），对全部剩余候选（最多 75 个）统一精评，彻底消除不同半径（37.5–70.3 cm）在粗分辨率下的采样偏差。
- **物理边界处理**：显式计算射线与倾斜桌面 `TablePlane` 的交点截断后方遍历；区分遮挡遍历起点（从射线进入地图即开始，绝不跳过 `z < min_depth` 的近距障碍物）与有效计分深度区间 `[min_depth, max_depth]`。
- **零近似 ROI 包围盒预裁剪**：进入 DDA 前先剔除完全不与评价框相交的背景射线，且射线穿出评价框后即终止遍历；数学结果与全量遍历**逐体素严格一致（最大误差 0）**，同时砍掉约 55% 无效背景射线。

### 6.2 三态分段透射模型 `R1_soft`（默认）

标准概率射线 `R2`（$T_i = \prod(1-p_k)$）在 5 mm 网格下穿过 13 cm 的已知空闲空气（$p=0.30$）即衰减至 $0.70^{26} < 10^{-4}$ 提前终止（“空气早死”）；而原始 `R1` 对未知体素完全透明（$t=1.0$），易在障碍物边缘打擦边球或斜穿厚未知视锥刷分。

V1.1 默认采用 **`R1_soft` 三态分段透射模型**（同时保留 `R1`、`R2` 供消融）：

$$
t_i = \begin{cases}
0.0, & \text{命中临时遮挡掩码（已知占据 + 非目标占据 1 格 5 mm 膨胀；先结算自身，再截断后方）}, \\
1.0, & p_i \le p_{free}\ \text{且}\ n_i^{free} \ge 1\quad (\text{已知空闲：完全透明，绝不在空气中早死}), \\
\gamma, & \text{其他未知/冲突体素（默认 } \gamma = 0.92\text{，仅在评价 ROI 内生效；ROI 外未扫描纯空气按 } 1.0 \text{ 放行）}.
\end{cases}
$$

单视角多射线去重采用最大可见性聚合：
$$
V_i(v) = F_i(v)\max_{r \ni i}\prod_{k < i} t_k.
$$

**三层避障保障**：① 已知障碍物硬截断（后方收益 $\times 0$）；② 非目标占据 5 mm 临时膨胀防擦边；③ 障碍物背面未知阴影按 $\gamma^k$ 软衰减，自然引导相机选择彻底开阔的一侧。

---

## 7. 现有 GraspGenX 抓取潜力与夹爪空间映射

### 7.1 潜力适配、先滤碰撞再截断与版本缓存

- **复用现有模型与原生置信度**：复用 `real_nero_grasp/graspgenx_integration.py` 现有 GenX 推理，原始评分已核实为 `[0, 1]` 区间 discriminator confidence（严禁逐帧 min-max 拉伸）；按 `voxel_map.version` 版本化缓存，每轮有效观测最多推理一次。
- **V1.1 过滤顺序与贴桌适配**：
  1. 取 GenX 模型裁剪前的全部候选（如 128 个），**先做碰撞过滤，再取 Top-40**（置信度下限 `0.30`），防止贴桌/遮挡场景下高分穿模抓取挤掉可用假设；
  2. **观察潜力分支专属贴桌规则**（仅用于观察引导，**绝不降低**最终抓取执行的 5 mm 安全底线）：
     - 桌面最小间隙阈值设为 **`-0.010 m`（-10 mm）**，保留贴桌扁平物体（如香蕉）的高潜力假设；
     - 场景障碍碰撞仅检查**距倾斜桌面高度 `signed_height > 0.010 m`** 的非目标占据体素，避免桌面点云冒充障碍物误杀贴桌抓取；
     - **放行与未知体素相交的抓取**（未知空间正是主动观察需要验证的区域）；
  3. 若本轮无有效抓取通过过滤，安全返回空快照（$A_i = 0$），自动退化为纯几何避障选角。

### 7.2 真实 Nero CAD 四子区域映射

从真实 `nero_2f_100` / `nero_2f_85` 开爪 CAD 提取精确夹指包络，对每个保留候选 $g_k$ 映射四个子区域（剔除倾斜桌面下方）：
- **左/右夹指潜在接触区**：左右指内侧夹持面外扩 `10 mm`；
- **闭合空间**：左右指之间开口扫掠包络；
- **接近通道**：从 `T_base_pregrasp_tcp` 到 `T_base_tcp` 的整爪扫掠空间。

多候选重叠时严格取**最大值聚合**：
$$
A_i = \max_{k : \mathbf x_i \in \mathcal R_{g_k}} \hat s_k.
$$

---

## 8. 联合信息收益与近最优安全视角选择

### 8.1 联合信息收益公式

在统一评价范围 $\mathcal R = \mathcal R_{eval} \cup \mathcal R_{grasp}$ 上，每个候选仅执行一次射线遍历，同步计算分项并立即释放局部可见性缓冲：

$$
I_D(v) = \sum_{i \in \mathcal R_{eval}} W_i\,\tilde{H}_i\,V_i(v),\qquad
I_G(v) = \sum_{i \in \mathcal R_{grasp}} A_i\,\tilde{H}_i\,V_i(v),
$$
$$
\boxed{G(v) = I_D(v) + \lambda I_G(v) = \sum_{i \in \mathcal R}(W_i + \lambda A_i)\,\tilde{H}_i\,V_i(v)}.
$$

默认 $\lambda = 1.0$（实测真实帧 Top-5 中抓取项占比 `20.7%–33.8%`，尺度均衡）；设 $\lambda = 0$ 时跳过 GenX 与夹爪映射，严格退化为纯几何避障模式。

### 8.2 近最优运动优选（$\eta = 0.90$）与三级漏斗安全检查

为了避免两个视角信息量相差无几却选中大幅抡臂构型，启用近最优约束 $\eta = 0.90$，配合**三级漏斗**直达规划（不回中心）：

1. **基准寻找**：按 $G(v)$ 降序依次过 **Level 1（预存 `joints_rad` 限位/IK 验证）+ Level 2（终点姿态动态场景碰撞 + 机械臂自碰撞）**，首个通过者记为基准 $G_{ref}$；
2. **近最优集合**：收集满足 $G(v) \ge \eta G_{ref}$ 且通过 Level 1 + Level 2 的候选集合 $\mathcal C_{\text{near}}$；
3. **运动代价代理排序**：计算加权关节位移代理代价（优先减少底座/肩部大关节转动）：
   $$
   J_{\text{proxy}}(v) = \|\mathbf w_q \odot (\mathbf q_v - \mathbf q_{\text{cur}})\|_2,\qquad \mathbf w_q = (1.5, 1.5, 1.2, 1.2, 1.0, 0.8, 0.6);
   $$
4. **Level 3 完整轨迹规划与 0-IK 极速路径**：
   - 按 $J_{\text{proxy}}(v)$ 从小到大，优先直接校验 $\mathbf q_{\text{cur}} \rightarrow \mathbf q_v$ 的**单段关节空间直线**（0 次在线 IK，但**100% 执行全路径场景碰撞与自碰撞校验**）；
   - 若直达路径碰撞，可尝试经预存高位安全关节角 $\mathbf q_{\text{mid}}$ 的两段关节桥接（依然 0 次在线 IK，**两段均执行 100% 全路径碰撞校验**）；
   - 最多收集前 2 个规划成功者，有时间参数化预计时长 `motion_time_s`（复用 `trajectory_time_param`）时选最短者，否则选 $J_{\text{proxy}}$ 最小者；
   - 若当前 $\mathcal C_{\text{near}}$ 全部失败，自动向后扩搜寻找下一基准 $G'_{ref}$。

### 8.3 闭环预算与多视角融合衔接

- **观察预算**：初始 1 次 + 最多额外 2 次 = 最多 3 次有效真实观测；已执行候选不再重复；无效采集/配准失败帧自动回滚不污染地图。
- **旧融合 100% 复用**：拍完第 1 补充视角后，完全调用旧方案的重叠检查、桌面对齐、配准与点云融合；如需第 2 补充视角，则在“初始 + 第 1 补充融合后”的最新目标点云与整帧场景变换 $T_{\text{scene}}$ 上重复更新地图并评分选角。

---

## 9. 遮挡与清障决策优化方案（两阶段：能绕则看，卡爪再清）

### 9.1 原有单帧遮挡率决策的局限

| 误判类型 | 典型场景 | 原有纯遮挡率决策的问题 |
|---|---|---|
| **假阳性（过度清障）** | 胡萝卜在侧面挡住香蕉 40% 视线，但两者相距 6 cm | 盲目触发清障；实际上主动视角绕到另一侧就能直接抓起香蕉 |
| **假阴性（漏掉清障）** | 俯视看香蕉 0% 遮挡，但紧贴香蕉左右 1 cm 卡着两个土豆 | 视觉 0 遮挡不触发清障；但平行双指夹爪物理上根本插不进去，导致抓取失败 |

### 9.2 职责解耦原则

- **主动视角选择模块（`probabilistic_nbv`）只管“怎么看”**：不越权在视角选择内部硬塞“60% 射线遮挡率触发清障”的独立门槛，专注于在 1+2 预算内绕开障碍物、产出高质量融合点云。
- **清障决策只基于两个物理事实**：① 观察前是否被**彻底压覆且所有视角均无法绕开**；② 观察融合后，是否**因具体可移动障碍物物理卡死夹爪**而找不到可行抓取。

### 9.3 阶段 A：观察前 —— 压覆硬遮挡前置粗筛

提高观察前直接清障的门槛，**中轻度或侧向遮挡一律先不急着清障**，直接交由 `probabilistic_nbv` 绕到开阔侧观察。仅同时满足以下条件时才在观察前直接触发原有清障：
1. 目标处于重度压覆遮挡（例如 Amodal 2D 遮挡率 $> 65\%$ 且遮挡物位于目标上方/正前方紧邻处）；
2. 快速检查 75 组安全候选视角对 $\mathcal R_{target}$ 的最佳可达可见性仍极低（说明**换任何安全视角都绕不开**）。

### 9.4 阶段 B：观察融合后 —— 基于抓取阻塞归因（Unblocking Gain）的精准清障

多视角观察与融合结束后，进入原有 GenX 最终抓取规划与安全碰撞检查：

1. **存在安全可执行抓取**：直接执行抓取，**零清障完成任务**。
2. **所有候选均因场景碰撞失败时，执行物理阻塞归因**：
   - 筛选出所有“自身置信度达标、满足桌面与自碰撞要求、**仅因与非目标场景点云碰撞而被剔除**”的失败抓取候选集合 $\mathcal G_{\text{blocked}}$；
   - 利用现有 YOLO 可移动物体实例分割（`banana, carrot, cucumber, potato, radish, tomato`），对每个失败抓取 $g_k \in \mathcal G_{\text{blocked}}$ 统计其开爪 CAD 及预抓取接近通道撞到的可移动障碍物实例集合 $\mathcal O_{\text{hit}}(g_k)$（若同时撞到不可移动障碍物如篮筐壁，则该候选不可通过清障解封）；
   - 对每个可移动障碍物实例 $o$ 计算**解封收益（Unblocking Gain）**：
     $$
     \boxed{\text{UnblockScore}(o) = \sum_{g_k \in \mathcal G_{\text{blocked}}} \hat s_k \cdot \mathbb I\big(\mathcal O_{\text{hit}}(g_k) = \{o\}\big)}
     $$
     *(扩展：若需要处理双物体同时卡爪的极端场景，可对 $|\mathcal O_{\text{hit}}(g_k)| \le 2$ 赋予衰减权重 $1 / |\mathcal O_{\text{hit}}(g_k)|$。)*
3. **清障与终止分流**：
   - 若 $\max_o \text{UnblockScore}(o) > 0$：精准选中 $o^* = \arg\max_o \text{UnblockScore}(o)$，调用原有清障执行模块移走 $o^*$；
   - 清障完成后，调用 `session.reset_after_scene_change("obstacle_cleared")` 清空旧概率地图与缓存，由外层流程**重新采集 RGB-D 与目标分割**后继续抓取原目标；
   - 若所有失败抓取均撞向不可移动障碍物（桌面/篮筐壁）或无 IK/轨迹解（$\text{UnblockScore} \equiv 0$）：明确记录不可清障原因并**安全终止**。

---

## 10. V1.1 统一配置参考（`config/probabilistic_nbv.yaml`）

```yaml
active_view:
  strategy: probabilistic_nbv
  preserve_legacy: true
  length_unit: m
  frame_id: base_link
  target_workspace_xy_m: [0.40, 0.40]

  candidates:
    exact_archive_json: artifacts/fixed_observation_ik_20261207/free_radius_prism_ik.json
    neighbor_archive_json: artifacts/fixed_observation_ik_20261207/prism_neighbor_angles.json
    handeye_calib_json: config/2026-11-26_11-11-14_calibration.json
    pipeline_config_yaml: config/pipeline_orbbec.yaml
    min_prism_clearance_mm: 5.0
    min_joint_limit_margin_deg: 1.5
    max_direction_change_deg: 10.0
    expected_safe_count: 75
    extra_center_view: false
    return_to_center: false

  voxel_map:
    resolution: 0.005
    size_xyz: [0.8, 0.8, 0.3]
    z_min: -0.008
    z_max: 0.292
    grid_shape: [160, 160, 60]
    p_prior: 0.50
    p_hit: 0.80
    p_miss: 0.30
    p_min: 0.02
    p_max: 0.98
    occupied_threshold: 0.70
    free_threshold: 0.30
    surface_guard_distance: 0.005
    deduplicate_frame_updates: true
    hit_precedence: true
    use_registered_single_frame_scene_transform: true

  target_region:
    depth_percentiles: [5.0, 95.0]
    depth_padding_front: 0.06
    depth_padding_back: 0.06
    amodal_dilate_px: 5
    amodal_reference_resolution: [640, 480]
    region_padding: 0.01
    fallback_obb_padding: 0.05
    evaluation_roi_padding: 0.15

  geometry_gain:
    distance_model: M3                        # [M1, M2, M3]
    distance_sigma: 0.0284
    visibility_model: R1_soft                 # [R1, R1_soft, R2]
    unknown_transmittance: 0.92               # 1.0 等价于严格 R1
    apply_unknown_decay_only_in_roi: true
    zero_gain_for_known_free: true
    obstacle_occlusion_dilation_voxels: 1     # 5 mm 非目标避障裕度

  raycast:
    algorithm: dda
    backend: torch_or_numpy
    resolutions_wh: [[80, 45], [160, 90]]     # 对应 Orbbec 1280×720 (16:9)
    max_ray_distance: 1.2
    transmission_cutoff: 0.0001
    roi_preclip: true

  scoring:
    mode: full                                # 全量 160×90 精评，零粗筛偏差
    full_resolution_wh: [160, 90]

  grasp_potential:
    enabled: true
    filter_known_obstacle_collision_first: true
    allow_unknown_voxel_intersection: true
    table_margin_m: -0.010                    # 仅用于观察引导，保留贴桌物体假设
    table_obstacle_min_height_m: 0.010        # 排除紧贴桌面体素冒充障碍物
    mapping_top_k: 40
    min_normalized_score: 0.30
    contact_padding: 0.01
    pregrasp_distance: 0.05
    overlap_reduce: max
    lambda: 1.0

  motion:
    selector: near_optimal_min_motion
    eta: 0.90
    funnel_stages: [ik, terminal_collision, full_trajectory]
    joint_weights: [1.5, 1.5, 1.2, 1.2, 1.0, 0.8, 0.6]
    max_full_plannings_in_near_optimal: 2
    mandatory_return_to_center: false

  observation:
    initial_views: 1
    max_additional_views: 2
    max_total_views: 3
    repeat_executed_candidate: false
    adaptive_stop_enabled: false

  clearing_policy:
    pre_view_heavy_occlusion_threshold: 0.65  # 阶段 A 前置重度压覆门槛
    post_fusion_mode: unblocking_gain         # 阶段 B 抓取阻塞归因清障
    reset_map_after_clear: true
```

---

## 11. 实现进展与后续落地清单

### 11.1 已完成并通过全套离线验收的模块（114 / 114 通过，旧控制流 22 / 22 通过）

- `real_nero_grasp/probabilistic_nbv/camera_pose.py` & `candidate_views.py`：75 组高安全候选池与 URDF FK 交叉核验。
- `real_nero_grasp/probabilistic_nbv/voxel_map.py`、`sensor_model.py`、`entropy.py`：5 mm 概率地图、批量 DDA 逆传感器模型、倾斜桌面掩码与有效信息熵 $\tilde{H}_i$。
- `real_nero_grasp/probabilistic_nbv/target_region.py` & `distance_field.py`：Amodal 视锥 / OBB 兜底、自由空间雕刻与 M1/M2/M3 距离权重。
- `real_nero_grasp/probabilistic_nbv/raycast.py` & `visibility.py`：批量 3D DDA、零近似 ROI 预裁剪、`R1` / `R1_soft` / `R2` 可见性（RTX 4060 全量 75 视角 `160×90` 耗时 3.40 s）。
- `real_nero_grasp/probabilistic_nbv/geometry_gain.py`、`genx_potential.py`、`grasp_region_mapping.py`、`task_gain.py`：9 种几何收益组合、GenX 先滤碰撞再取 Top-40（含 -10 mm 贴桌适配与版本缓存）、真实 Nero CAD 四子区域映射与联合评分。
- `real_nero_grasp/probabilistic_nbv/session.py`、`view_optimizer.py`、`stop_condition.py`、`selector.py`：1+2 闭环状态机、$\eta=0.90$ 三级漏斗与总控接入；`cli.py`（+6 行）与 `active_view.py`（+5 行）仅增独立开关，默认保持 `legacy`。

### 11.2 真机上机前待补齐的两步收尾工作

1. **真机补看就绪补丁（高优先级，零改动旧主流程）**：
   - 补齐 `make_repository_view_checks(...)` 的**终点与全路径机械臂自碰撞验证回调**（复用 `collision.py` URDF 胶囊与相机/夹爪包络，解除 fail-closed 拦截）；
   - 将已有感知流程产出的 `amodal_mask` 常规透传给 `selector.py`；
   - 固定观察预算下直接交回 `workflow.py` 原有最终抓取规划，去掉末尾冗余的只规划 GenX 预检。
2. **两阶段清障决策落地（中优先级，待 3 视角真机验证稳定后推进）**：
   - 在 `clear_policy.py` / `workflow.py` 中落地阶段 A（提高前置清障门槛并结合 75 视角可见性检查）与阶段 B（基于失败抓取 CAD 碰撞点与 YOLO 可移动实例计算 `UnblockScore(o)` 并接入清障后重采交接）。
