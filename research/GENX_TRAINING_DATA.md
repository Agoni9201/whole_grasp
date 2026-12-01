# GraspGenX 训练数据采集与核验协议

整理日期：2026-11-21。[文档导航](../docs/README.md)。

原精简采集协议使用固定文档名维护。普通GenX规划默认附带五文件训练数据；full保留原有日志，compact仅控制留存方式。11月21日新增table-only对照明确排除Adapter训练场景及标签，详见[GenX专题](GENX_EXECUTION.md)和[测试命令](../HRI_TEST_COMMANDS.md)。当前点云保存坐标约定见下一节。

## 当前目标点云：保留场景中心位置（schema 3）

按用户修正，新采集的 `object_points.npy` 保存为 **base_link 基座坐标系中的 N×3 float32 点云，单位米，保留物体在场景中的位置**，与 `environment_points.npy` 及 `pose_base_asset` 同系。仍使用 GenX 实际消耗的那组点，保存前恢复 worker/sampler 去掉的相机中心，再乘 `T_base_camera`；不另存第二份目标点云。

`scene_meta.json → object_points.frame="base_link"`，`T_base_object_points` 为单位阵。新字段 `T_base_genx_centered_camera` 保留模型局部点到基座的变换，`genx_model.model_input_origin_camera_m` 保留相机系中心偏移；后续训练如需中心化输入可离线还原。文件中的点坐标本身已在真实位置，不需要先读偏移才能放回场景。内部 GenX 推理及其临时中心化输入保持原流程。

新场景版本升级至 `schema_version=3`，原五文件数量、采集命令、环境点云、抓姿与控制保护保持原协议。旧 schema 1/2 文件继续按各自元数据解释，不自动改写；旧中心化数据的原始中心已保存在变换中，可以恢复。下文四项补充中的 schema 2 是此前的字段版本，当前以本节坐标约定为准。

离线验证：238 项测试、49 subtests 通过，包含非零中心与旋转相机坐标的恢复、原始输入/抓姿保持及旧版本兼容。四组旧实采点云在临时目录经新保存逻辑转换后，点数不变、中心位置恢复、仍为五文件，原数据未改写；本次未执行相机、模型推理或机械臂。[核验记录](../artifacts/genx_object_frame_validation_20261121.json)。

## 阅读顺序与原记录

| 内容 | 原文件 |
| --- | --- |
| [GraspGenX Adapter 精简数据采集](#src-genx-compact-collection-20261118) | `research/GENX_COMPACT_COLLECTION_20261118.md` |

## 主要记录

<a id="src-genx-compact-collection-20261118"></a>

### GraspGenX Adapter 精简数据采集

原文件：`research/GENX_COMPACT_COLLECTION_20261118.md`。记录日期、结论和证据范围按原文保留。

<a id="src-genx-compact-collection-20261118--graspgenx-adapter-精简数据采集"></a>


日期：2026-11-18；采集字段补充：2026-11-21。实现范围是记录和文件留存；没有实现 FiLM、Adapter 训练、扩散引导、Jacobian 或约束梯度计算，也没有调整候选预算、搜索顺序、碰撞门限或机械臂保护。

<a id="src-genx-compact-collection-20261118--四项字段核对与补充2026-11-21"></a>

#### 四项字段核对与补充（2026-11-21）

本节字段补充时的版本为 `schema_version=2`；当前 schema 3 及目标云位置更正见前节。仍保存原五文件，普通 GenX 抓取自动生效，无需增加命令参数。`--graspgenx-table-only` 原生姿态对照继续排除训练场景与标签采集；该命令不能用于本节的 Adapter 数据采集。实际规划环境、桌高和抓姿的数据来源与保存方式保持原有定义。

| 项目 | 核对结果及位置 |
| --- | --- |
| 接触几何 | 既有算法已经计算，补充转存至 `refined_grasps.json → contact_metrics[]`：`left_contact_depth_m`、`right_contact_depth_m`、`center_offset_m`、`max_finger_penetration_m`，并保留各夹指的 `finger_clearances`、门限和具体原因。未运行到的测量为 null。 |
| 预抓位姿 | 每个路径尝试保存 `pregrasp_pose_base_tcp`；实际 IK 调用另存 `pregrasp_ik_calls[].pose_base_tcp` 和 `.pose_base_flange`，均为基座系 4×4 矩阵，法兰矩阵就是送入求解器的目标。若在 CAD/桌面筛选时就拒绝，IK 调用列表为空、法兰矩阵为 null，不伪造已求解标签。 |
| GenX 配置 | 已有，无需重存：`scene_meta.json → genx_model` 的 `release`、`checkpoints`（路径、大小、mtime）、`source_sha256`、`grasp_repr`、`kappa`、`effective_schedulers`、`inference_steps` 及原始模型配置继续复用，每场景一份。 |
| 失败原因 | 增加 `failure_category`、`failure_stage`、`failure_evidence`，原始 `failure_reason` 保留。类别包括 `table_collision`、`contact_geometry`、`pregrasp_ik`、`path_failure`；超时与异常仍单独分类。桌面类别代表模型净空/保护检查拒绝，不代表已经发生真实接触。 |

左右“接触深度”指接触带相对指尖前沿的内缩量，不是 GenX 的沿接近方向推进量。`center_offset_m` 是局部 TCP 开口轴方向的有符号偏移，`centering_applied` 区分仅提出偏移与已用于几何检查。穿入量由已经计算的最小指面净空得到 `max(0, -clearance)`，使用现有夹指胶囊模型；本次不重算接触、碰撞或路径。几何检查失败但已做居中的尝试，也保存其实际检查的修正位姿，不把修正后的接触结果错配到未居中的原姿态。

关节状态保持三种语义：`q_generation_start` 是模型加载完成、开始推理前的实际反馈；`q_planning_start` 是生成结束、进入候选规划前的实际反馈；`teacher_contexts[].initial_q_ref` 指向 `teacher_joint_states` 中**该次教师规划真正使用的 q_start**。第三项直接观察规划器原有的读取，不额外读取硬件，不用前两项替代。相同数值的关节状态只存一次，每次实际规划用 context ID 关联。

修正记录的 `teacher_context_ids` 关联本场景教师状态，`generation_state_ref` 关联其原候选的生成场景与 `q_generation_start`。重观察复用旧候选时，生成状态仍指向源场景，不与新一轮生成 q 混用；跨场景比较不填本地差值。`joint_state_consistency` 及各教师 context 的 `generation_max_abs_delta_rad` 如实反映可比较的关节差值，不强制相等或把漂移覆盖掉。使用机械臂约束标签时读取对应教师初始状态；若训练输入使用生成 q，需要按这些差值审核状态漂移。

每个实际路径尝试都保留，成功方案按冻结 plan 对象匹配，避免多个方案接触姿态相同但预抓距离/初始 q 不同造成错配。`passed_variant_ids` 汇总所有 `full_path=pass` 的记录，`counts.unselected_full_path_pass` 统计未被选中的通过记录；不只保存执行的一条，也不为了采集扩大搜索或验证预算。`pickup_path=pass` 与包含所需后续持物资格的完整 `full_path=pass` 保持区分，同姿态多次验证不自动合并。预抓 IK 失败以实际求解器拒绝为证据；复用失败缓存时显式标记 `reused_from_cache`，其余通用路径拒绝不被强行标成碰撞失败。

核验工具兼容旧 schema 1；历史文件不改写、不虚构当时未保存的预抓/关节数据。新数据的 `teacher_context_complete` 检查通过记录是否有关联的教师状态；完整性仍需结合 `training_complete`、缺项与标签语义判断。234 项测试、49 subtests 通过，原有 4 组实采场景只读核验通过；合成新格式示例五文件合计 395,490 字节（0.3772 MiB），未运行相机、CUDA 推理或机械臂。详见[本次核验记录](../artifacts/genx_training_supplement_20261121.json)。

<a id="src-genx-compact-collection-20261118--自动采集与数据位置"></a>

#### 自动采集与数据位置

**按用户后续要求，GenX 抓取已默认自动附带采集，无需修改现有命令，也不用另加采集参数或更换 `--save-dir`。** 直接使用 [HRI_TEST_COMMANDS.md](../HRI_TEST_COMMANDS.md) 中你当前已验证的 GenX 抓取命令；相机、标定、固件、桌高、NBV、融合、MGPC、运动后端及原有执行确认均沿用原命令。

默认 `full` 现在表示“原有完整测试日志＋五文件训练数据”。`compact` 仍作为可选的旧产物留存方式，表示“只长期保留训练数据与小型结局记录”；两种方式都会采集，采集不再依赖这个选项。纯 servo 阶段不创建抓取训练记录；GraspNet 运行不会伪造 GenX 模型输入或候选。

最终位置：**`<原命令的 save-dir>/<run_id>/scene_0001/`**，就在原本本轮测试日志目录中。抓取规划开始后，规划失败、预算结束、拒绝执行或执行异常也保留已取得的数据，缺项标记为不完整，不会因为没有抓取成功就丢掉整组记录。若感知在进入抓取规划前已经失败，则只有本轮错误日志，还没有可保存的 GenX 场景输入。

每次调用抓取规划生成一个场景；清障、重观察后再次规划会生成 `scene_0002/…`，不把搬物前后的环境混成一帧。每场景恰好五个文件：

| 文件 | 内容 |
| --- | --- |
| `object_points.npy` | GenX 实际使用的目标点集恢复场景中心后保存的基座系 XYZ，N×3 float32，单位米；保留位置，仍包含模型内部过滤的点集选择 |
| `environment_points.npy` | 实际 `MotionSafetyScene.environment_base`，N×3 float32、base_link；记录端不再下采样、裁剪或删除障碍 |
| `scene_meta.json` | 状态时刻、坐标变换、配置、模型及 scheduler、完整性、计数、实际字节数 |
| `raw_grasps.json` | 内部 top-k **之前**各采样轮的全部原始抓姿，保留分数、唯一 ID 和原始位姿摘要。进入规划的候选附桌面净空，其余标为 `table=not_checked` |
| `refined_grasps.json` | 实际检查过的 auto 推进、姿态族、路径中的夹指／roll／阶段回退，以及最终资格和执行观察 |

默认 full 保留原有 RGB、深度、各视角原云、MGPC 中间文件、轨迹及可视化等测试日志；五文件数据单独位于场景目录，大小统计只计算这五个文件。只有主动选择 compact 时，旧产物才在临时目录中供原流程使用、整轮结束后清理。MGPC、手眼／桌面参考和安全检查仍读取原文件；普通异常和 Ctrl+C 走收尾路径，强杀／断电不能保证临时目录自动清理。

<a id="src-genx-compact-collection-20261118--坐标与时刻"></a>

#### 坐标与时刻

约定 `T_A_B` 将 B 系中的点变换到 A 系。距离米、七轴状态弧度。原始和修正抓姿都保存为 **`pose_base_asset = T_base_genx_asset`**，参考点都是 GenX canonical gripper asset root，不把 Nero TCP 原点混入位姿对。

```text
新目标云已经在基座：p_base = p_object（T_base_object_points = I）
相机点到基座：p_base = T_base_camera @ [p_camera, 1]
模型中心化点到基座：p_base = T_base_genx_centered_camera @ [p_model, 1]
抓姿转实际 TCP：T_base_tcp = pose_base_asset @ T_genx_asset_tcp
转成模型局部抓姿：T_model_asset = inv(T_base_genx_centered_camera) @ pose_base_asset
```

schema 3 的 `object_points.npy` 位于基座系，保留场景位置。`T_base_genx_centered_camera` 包括 worker 的外层中心和 sampler 内部过滤后的第二次中心；离线恢复的模型点仍以米为单位，尚未乘生成器 `kappa`。旧 schema 1/2 的目标云才位于中心化坐标系，其 `T_base_object_points` 对应上述模型局部变换，读取时必须检查版本。模型每轮实际输入会做摘要比较；若不同，就标记输入不一致和样本不完整。`object_points.sha256` 校验实际保存的基座点，`model_centered_points_sha256` 记录当时内部中心化点的摘要；浮点坐标转换后不要求逆变换字节级相同。

两次 q 均调用实际 `arm.get_joint_angles()`，记录读取起止时间及来源：

- `q_generation_start`：worker 加载模型后发 ready，主进程读取七轴反馈并放行生成，避免把加载前数秒的状态当成生成开始状态。
- `q_planning_start`：候选返回后、接触／可达性与完整抓取规划开始前读取。不能取得七个有限数时记 `unavailable`，不以零或目标关节角代填。

桌面由规划器既有环境点和 `table_height_m`／相关安全距离共同表达。规划器若用解析桌面平面，日志也保留其高度和门限，不额外伪造一片桌面采样点。环境文件保存规划器实际使用的非目标占据；它不等于未过滤的全场景原云。hard／uncertain 来源数量和地图版本记录在元数据中。若同一场景的实际环境发生变化，不覆盖先前文件，登记错误并将 `training_complete` 置假。

模型元数据包括发布目录标识、生成器／判别器 checkpoint 路径、大小及 mtime、实现源码摘要、实际 diffusion／discriminator／data 配置、`grasp_repr`、`kappa`、实际 scheduler 配置及推理步数；没有保存每一步去噪张量。夹爪资产目录、Nero 资产说明、开口和映射也记录；手眼及 URDF 文件有路径和摘要，搬电脑时仍须自行带上这些原文件和权重。

<a id="src-genx-compact-collection-20261118--候选对应与标签"></a>

#### 候选对应与标签

`candidate_id = <run_id>/<scene_id>:g<generator_index>`，`variant_id` 额外带修正序号。所有修正通过 `candidate_id` 关联，原始行的 `variants` 提供反向索引。原始 `pose_base_asset` 与分数不被修正覆盖，原始位姿另有 SHA256 校验。

内部 top-k 保留的候选沿用主流程的 `generator_index`，同时保留 `sampler_pass` 和 `sample_index`。例如两轮各生成 64 个、保留 20 个时，原始记录有 128 条，桌面预筛只算保留的 40 条。落选的 88 条保存姿态与分数，桌面结果为 `not_checked`。

反馈循环复用旧候选时保留 `training_candidate_id` 和原生成场景引用，避免新旧相同 `generator_index` 串线。复用姿态的原输入／生成 q 属于源场景，不应当成当前场景重新生成的输出；`reused_in_this_scene` 和 `contains_reused_generation_context` 显式记录，训练读取端须遵循来源引用。

| `validation_status` | 意义 |
| --- | --- |
| `pass` | 配置要求的完整路线资格通过；并非实物成功 |
| `fail` | 实际执行了相应规划验证并被拒绝；仅代表既定搜索器／预算下的结果 |
| `not_validated` | 未完成完整资格验证，不能直接作为不可执行负样本 |
| `timeout_or_budget` | 超时或预算结束，不等于物理不可行 |
| `error` | 硬件／程序异常；保留异常类型和原因 |

`contact_geometry`、`ik`、`collision`、`full_path` 单独记录 `pass/fail/not_checked/unknown/error/timeout_or_budget`。不能从一句“IK 或路径失败”反推出全部 IK 分支无解或碰撞失败。延后到完整规划的端点 IK 不算已通过。开口或 CAD 拒绝、未送入路径验证的记录，`full_path` 仍为未检查。

**桌面与场景碰撞检查一直存在。** 原始桌面预筛、auto／姿态族 CAD 桌面检查、最终抓姿 CAD 复检和整条路线保护没有关闭。明确的 CAD 桌面安全净空失败会记录 `table=fail`、`collision=fail` 及 `gripper_mesh_table_clearance` 来源；具体路径尝试中的 CAD 失败还保留原检查返回的实际净空和要求值。`unknown` 仅表示现有返回信息不足以把失败归为这一子项；`not_checked` 表示该项尚未检查。要求至少 5 mm、模型只有 3 mm 也属于安全检查失败，不等于已经真实撞桌或几何穿透。

`attempt_stage=pickup_path` 保存具体路径回退的结果。`pickup_path=pass` 时仍需按配置确认后续持物位，不能提前标为完整 `pass`；最终 `attempt_stage=route` 才记录整个资格结果。`minimum_safety_margin_m` 是既有路径阶段返回的最小**余量**，不是绝对障碍距离；没有返回数值时为 null。`table_clearance_m`／`minimum_table_clearance_m` 是 CAD 对桌面的净空。绝对 `minimum_clearance_m` 无观测时为 null，不为补齐字段重算规划。

执行信息分为 `execution_started`（进入开爪／接近流程）、`close_command_attempted`（即将调用闭爪）、`executed`（闭爪调用返回）、`software_grasp_success`（现有抬升后夹爪保持代理）和 `physical_grasp_success`（独立实物观察）。闭爪中途异常时，已发起动作和闭爪返回不混为一谈。没有独立观察，物理结果为 null；`experiment_result.outcome.success` 也不直接填入物理标签。

一次真实采集结束后，可以根据人工或录像观察补标最终执行的候选：

```bash
/home/yx/miniconda3/envs/grasp_yolo26/bin/python tools/verify_genx_training_data.py \
  '原测试日志目录/实际run_id/scene_0001' \
  --record-physical-result success \
  --observation-source '人工确认：物体抬起后稳定保持；填写日期或录像索引'
```

失败用 `failure`，撤销不确定结论用 `unknown`；默认选 `selected_variant_id`，也可显式传 `--variant-id`。只允许给已执行候选补实物标签；记录来源并重新计算统计及文件大小。请在采集进程结束后使用，避免被运行中的内存记录覆盖。该工具不连接机器人。

<a id="src-genx-compact-collection-20261118--离线验收"></a>

#### 离线验收

本轮 14 个相关测试文件共 **230 项测试、49 个 subtests 通过**，覆盖原有安全／规划回归及新采集链路。新增检查默认无参数自动采集、原日志保留、纯 servo 不触发，以及真实 CAD 桌面检查仍拒绝并携带明确失败证据。`compileall` 与 `git diff --check` 通过。实际 CPU 几何搜索已做记录开关前后结果一致性核对；没有运行 CUDA 完整推理链路或连接真实机器人。

只读核验一个场景或递归核验一个采集根目录：

```bash
/home/yx/miniconda3/envs/grasp_yolo26/bin/python tools/verify_genx_training_data.py \
  '原测试日志目录'
```

检查五文件、float32 Nx3、有限数、点云摘要、七轴反馈、刚体变换、原始位姿摘要、双向父子对应、状态语义和实际字节数，并输出原始数／规划通过数／已执行数／已确认实物成功数／实物未知数。`refined_planning_pass` 按记录计数，同姿态多次尝试不自动合并；不能把它当作独立真实抓取成功次数。

训练前首先筛 `training_complete=true`、确认生成上下文与复用标记，再按用途选择标签；还须按物理场景／物体划分训练和测试。数据完整不等于样本质量已经验证。本次仅提供数据基础，未验证后续监督噪声残差或约束梯度训练的有效性。

离线示例和统计：[验证报告](../artifacts/genx_training_log_validation_20261118/validation_report.json)。示例显式标为 `offline_synthetic_validation`，使用假关节反馈、合成点云与规划结果，只验证记录链路，不充当新真实抓取实验。示例含 900 目标点、28,000 环境点、2 原始／2 修正、1 条模拟规划通过、0 实际执行／实物成功，五文件合计 **382,311 字节（0.3646 MiB）**。全量数据完整保留；达到 0.3～1 MB 是目标区间，复杂环境或数千次实际尝试可能超过 1 MB，不会为压缩尺寸静默丢候选或障碍点。

<a id="src-genx-compact-collection-20261118--本次修改文件"></a>

#### 本次修改文件

| 文件 | 记录侧改动 |
| --- | --- |
| `real_nero_grasp/genx_training_log.py` | 场景记录、来源、坐标、状态、五文件持久化、物理补标和 worker 关节读取握手 |
| `real_nero_grasp/cli.py` | 可选模式和参数校验 |
| `real_nero_grasp/experiment_log.py` | GenX 默认自动采集、可选临时目录生命周期、最终选择和收尾 |
| `real_nero_grasp/grasp_workflow.py` | 场景边界、规划 q、执行观察 |
| `real_nero_grasp/grasp_planner.py` | 实际路径尝试和中断观察 |
| `real_nero_grasp/collision.py` | 观察实际构建的规划环境 |
| `real_nero_grasp/graspgenx_integration.py` | 接收全部原候选、记录推进几何、附来源 ID |
| `real_nero_grasp/nero_refinement.py` | 记录实际几何／路线修正及资格结果 |
| `real_nero_grasp/active_grasp_feedback.py` | 复用时保留训练来源 ID |
| `tools/run_graspgenx_worker.py` | 输入／筛选前输出观察、模型配置、ready 握手 |
| `third_party/GraspGenX/graspgenx/grasp_server.py` | 两个可选观察回调，不更改模型参数或采样张量 |
| `tools/verify_genx_training_data.py` | 无硬件核验、统计及显式物理补标 |
| `tests/test_genx_training_log.py` | 记录链路、异常、索引、坐标、完整模式兼容及实际几何搜索一致性测试 |
| 本说明、`research/GENX_EXECUTION.md`、`RESEARCH_STATUS.md` | 入口与实施边界 |

工作区中原先已有其他未提交改动；上表是本次记录侧接入涉及的文件，不代表这些文件的全部 git diff 均由本次产生。

