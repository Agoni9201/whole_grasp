# GenX Adapter M0 与 M0.5 审计

审计范围为本地 `whole-grasp` 快照、用户提供的香蕉和萝卜 compact 采集包、预训练 GenX 及其公开推理入口。依据完整开发规格和最新的 M0.5 补充要求。原始采集文件、权重和实机工程均以只读方式使用。

## 阶段结论

| 检查 | 结果 |
|---|---|
| GenX 生成与判别的源码、配置、权重和夹爪资产 | 已定位并记录身份；两个关键模型文件与采集哈希吻合 |
| 公开 worker 是否加载并使用 discriminator | 源码链路确认，采集数据的每轮 Top-k 与记录的分数对应；原模型 CPU 复现确认实际调用 |
| 原始 GenX 固定输入预训练推理 | 两套 checkpoint 在 CPU 与 CUDA 加载成功；两个场景均完成去噪、评分和固定 seed 重复测试 |
| 11 月 21 日采集任务的数值等价复现 | 待核实，采集版 worker 缺失，现有 compact 点云回变换后的字节哈希与模型输入记录不同 |
| M0.5 字段、分组和离线终点 IK | 48/48 通过；4 个原始候选组、2 个独立场景 |
| M1 | 本轮未进入；48 条记录均符合人工修正且 IK 可达的干净目标定义 |

## M0 源码、模型和部署接口

### 版本及配置身份

- `whole-grasp` 包含集成模块，快照无法解析 Git 提交，且缺少它引用的 `tools/run_graspgenx_worker.py`。已只读取得 [公开 worker](https://raw.githubusercontent.com/Agoni9201/whole_grasp/main/tools/run_graspgenx_worker.py)，本次下载内容 SHA-256 为 `0b838571d952dc2a9029fafa3d7f693cc5986f7608c019b5181420d735375fb7`。该 worker 写出 per-pass Top-k 合并后的候选和桌面检查。采集包记录了 Top-k 之前的全部 128 条候选，因此公开 worker 的静态核查不能证明采集时运行的是同一份文件。当前材料未提供采集版 worker 或 `GENX_COMPACT_COLLECTION_20261118.md`。
- 本地 GenX HEAD 为 `b9429097728cb1c430dd78b92edf17ba318aad03`。忽略拷贝引起的执行权限变化后，`graspgenx/` 未见内容差异，`assets/x_grippers/` 为本地未跟踪资产。两包均记录 PyTorch `2.6.0+cu126`。
- 采集记录的 IK URDF SHA-256 `c297c4bd2caeff44c673ae69070fc80f950510c0cb33cfa8b81b5bc774e91278` 与本地一致。`pipeline_orbbec.yaml` 哈希与记录不同，采集版标定文件 `2026-11-10_29poses_PARK_multigroup_selected_calibration.json` 在快照中缺失。此次审计使用每场采集记录的实际外参和运行配置，避免使用当前默认配置代填。

| 本地 GenX 文件 | SHA-256 | 对照采集记录 |
|---|---|---|
| `graspgenx/models/generator.py` | `e42f3b4d9356ba23211159d98029b9bfc26c67ce3d99e918b5127307172c7f3c` | 完全相同 |
| `graspgenx/models/discriminator.py` | `6c6ba9a75ad035b9cdd0d62185bde9a031550386cc2e62fb5a1f1fba98e71067` | 完全相同 |
| `release/gen/epoch_736.pth` | `8b55f31cdb8340a573b4df27b027c15cff326bd6debcb389bf631d2aaab7ac44` | 1,210,918,342 字节，采集记录无权重哈希 |
| `release/dis/epoch_1056.pth` | `cbf3f3bdb2e4c03fca8486ed24de0e6a8a859e6bd22bce2f1434a610335abd3e` | 483,889,478 字节，采集记录无权重哈希 |
| `release/gen/config.yaml` | `16aedbdc23441a1db818261b865f55bd71451d6224fc514615e0d1ab744b7dcb` | 生效扩散设置与采集一致 |
| `release/dis/config.yaml` | `43cf8ea0ade67d938040bde0df318b3f4c9c19e4f88d97052dc175df2c28c8e7` | 用其 `discriminator` 块组装模型 |
| `nero_2f_100/gripper.urdf` | `71d653010e5f12da2dec58bde6ea2be983a84b865238f651c6b366f940532112` | 重算 asset→TCP 矩阵与记录一致 |
| `nero_2f_100/config.json` | `d581a4fecb8876708eaa042b34f3951eb38405f9890506d3887ac223794fea27` | 100 mm 开口，sweep-volume 条件 |
| `nero_2f_100/coll_mesh.obj` | `b3625dc781edba754c39f54e6d620c6e90cfc78d902280f618ac1335e03a9c53` | 本地身份，采集记录无资产哈希 |
| `nero_2f_100/points.json` | `ba0441eee15feecca67069600aa6bc04c4c8b36ef7af79ad33fbf2dbad69354a` | 本地身份，采集记录无资产哈希 |

### 单步预测与评分链

1. 本地 `real_nero_grasp/graspgenx_integration.py:117` 生成请求并启动独立 worker。公开 worker 使用 `load_model_cfg(gen, dis)`，解析两份 checkpoint 和两个有效配置块，创建 `GraspGenXSampler`，按 `planner="diffusion"` 采样。入口先用相机点云均值去中心化。公开 diffusion planner 和 sampler 中各有一处去离群点逻辑；sampler 又用其实际保留点重新计算中心并恢复解码平移。M1 必须共享与线上一致的实际模型输入语义，避免对 compact 中已经过处理的点云再隐式去噪或重复去中心化。
2. `graspgenx/grasp_server.py:32` 的 loader 实际调用双权重加载，`models/grasp_gen.py:100` 将两个 state dict 装入实际模块。`grasp_server.py:424` 调用 `model.infer`；`models/grasp_gen.py:56` 先调用生成器，再调用判别器。`models/discriminator.py:490` 用 sigmoid 输出 `grasp_confidence`，sampler 读该字段并做阈值过滤，`run_inference` 按该分数每轮降序保留 Top-k；下载的 worker 对合并结果再次排序。两场各有两轮，每轮记录 64 条、保留 20 条，记录与分数 Top-k 一致。香蕉分数范围约 0.0614–0.9686，萝卜约 0.1370–0.9280；该置信度不作执行成功的概率解释。
   两包的判别器配置记录为 `ptv3vanilla + sweep_volume_v2 + r3_so3`，与加载出的模型一致。`discriminator.checkpoint=null` 是模型配置块的字段，实际加载路径来自合并配置的 `eval.dis_checkpoint`。
3. 有效生成器配置为 `ptv3vanilla` 目标编码器（512 维）、`sweep_volume_v2` 夹爪编码、`pose_repr=mlp`、`r3_so3`、`kappa=3.27`。在 `models/generator.py:830` 的 `diffusion_head(obs_embedding, k, samples)` 之后、两次 Scheduler.step 之前接入残差。扩散位姿和预测均为每候选 6 维。本地训练样式中位姿为 `[B*K,6]`；场景条件按候选映射广播。`utils/transformations.py:511` 编码平移为 `kappa*p`，旋转为 `Log(R)/pi`，原解码执行逆操作。
4. 位置/旋转是两个 epsilon DDPM Scheduler，分别为 `scaled_linear`、`squaredcos_cap_v2`，训练时序和推理步数均为 20，均启用 clipping。两块按真实进程分别正向加噪和去噪；新增参数仍使用一个 6 维输出层。首版冻结生成器、编码器和原判别器，保留现有评分及排序链。

### 复现的验证层级

- 保存的目标/环境点云均为 `base_link` 下的 float32；两场数组内容 SHA-256 匹配记录。目标点是模型实际使用点恢复到相机、再变换到基座后保存的副本。逆变换得到合理的近零中心点云，但两个重建 float32 数组 SHA-256 均未匹配原 `model_centered_points_sha256`。当前不能用该派生点云宣称精确重放旧采集。
- `scripts/replay_genx.py --model-input-cpu` 直接用重建的去中心化点云和真实夹爪 sweep-volume 条件调用上游 `GraspGen.infer`，加载两套预训练权重并求解完整扩散链。香蕉和萝卜均用 seed 42 重复两次，每次生成两个 64 候选批次并按分数保留合计 40 条。每次重复判别器调用 2 次，两个场景的位姿矩阵和分数最大绝对重复误差均为 0。结果见 [香蕉 CPU 基线](../outputs/m0/banana_cpu_baseline.json) 和 [萝卜 CPU 基线](../outputs/m0/radish_cpu_baseline.json)。
- 原版 `matrix_to_rt` 与 `rt_to_matrix` 对 48 条目标的编码/解码最大矩阵元素误差为 `1.19e-7`，编码形状 `[48,6]`。两个原 Scheduler 的 `add_noise` 分别输出 `[48,3]`，与各自累计 alpha 的直接计算最大差为 0。该检查使用随附的 PyTorch `2.6.0+cu126` 与 Diffusers `0.11.1`。
- 当前物理 GPU 为 RTX 5060 Laptop GPU（`sm_120`）。随附的 PyTorch `2.6.0+cu126` 仅包含至 `sm_90`，最小 CUDA 算术报 `no kernel image is available for execution on the device`。项目内的 `genx_adapter/.venv-m0` 使用 Python 3.11.18、PyTorch `2.7.1+cu128`、Diffusers `0.11.1`。PyTorch 版本高于这份 GenX 快照的包声明上限，本次验证已覆盖对应的 `ptv3vanilla` 推理和评分路径。环境的 `pip check` 通过；依赖版本见 [环境快照](../outputs/m0/cuda_environment.txt)。
- CUDA 模式使用原公开 diffusion planner 和采集记录的 seed 42。两场各重复两次，每次返回 40 条候选，并实际调用判别器两次，位姿和分数均在 `1e-5` 重复容差内。香蕉的位姿矩阵最大元素差与分数最大差分别为 `8.65e-7`、`2.98e-7`，萝卜分别为 `1.50e-6`、`1.13e-6`。CUDA 测试的公开入口会在重建点云上应用自身预处理，可作为这个入口的固定输入基线。结果见 [香蕉 CUDA 基线](../outputs/m0/banana_cuda_baseline.json) 和 [萝卜 CUDA 基线](../outputs/m0/radish_cuda_baseline.json)。
- 若要复现旧采集，应取得该次 worker 或其提交、对应依赖和原始输入 `proposal_camera.npy` 或精确 model-centered 数组及其入口语义。使用原 seed=42、相同的 checkpoint/夹爪和两个采样轮次，比较每轮的全部位姿和分数、Top-k 顺序以及用于 A1 的下游配置。当前记录也可作为离线统计的历史基准。

## M0.5 数据审计与离线 IK

独立终点复核采用与采集 SHA-256 完全一致的 Nero URDF，沿 `base_link → link7` 的 `joint1…joint7` 顺序计算 FK，使用 SciPy 有界最小二乘迭代，限制为 URDF 原关节限位。从记录的初值运行，使用求解结果再做 FK，平移残差和旋转测地误差阈值分别为 `1e-5 m`、`1e-5 rad`。它核实相同运动学模型上的终点逆解。采集配置使用的 `TRAC-IK Distance`、`0.02 s` 求解器运行时在本机不可用，因此没有复现该求解器的时间预算或关节解偏好。

| 场景 | 原始候选/保留 | 桌面通过/失败 | 修正记录及原始候选组 | q_generation_start IK | q_planning_start 敏感性 |
|---|---:|---:|---|---:|---:|
| 香蕉 | 128 / 40 | 15 / 113 | 25，g16×18，g36×7 | 25/25 | 25/25 |
| 萝卜 | 128 / 40 | 19 / 109 | 23，g1×15，g22×8 | 23/23 | 23/23 |
| 合计 | 256 / 80 | 34 / 222 | 48，4 个候选组 | 48/48 | 48/48 |

主复核最大平移误差 `3.57e-8 m`，最大旋转误差 `1.45e-8 rad`，最小关节限位余量 `0.119 rad`。48 条都没有出现与用户确认的 IK 可达性相冲突的离线结果。实测关节做独立 FK 后，最大平移和旋转误差分别为约 `0.0475 mm` 和 `0.00977°`。这佐证记录对应实测机械臂末端状态。原 `ik=not_checked` 字段继续保留，同时用派生字段记录用户确认的标签和本次验证证据。

在项目内的 Python 3.11 环境用 NumPy 1.26.4、SciPy 1.15.3 独立重跑，48 条记录 ID、主复核和敏感性检查结论一致。

桌面统计使用源记录，两场桌面高度均为 `-0.008 m`，候选桌面余量香蕉为 `0.001 m`、萝卜为 `0.003 m`。它们是各场记录的候选检查条件，应与后续整段路径的安全余量分别理解。

### 关节起点依据

| 场景 | generation 读完（单调秒） | 真正开始采样（单调秒） | planning 读完（单调秒） | 两次读取的最大关节差 |
|---|---:|---:|---:|---:|
| 香蕉 | 381332.293888 | 381332.296658 | 381333.960117 | 0.000139626 rad |
| 萝卜 | 385557.704168 | 385557.708031 | 385559.705715 | 0.000104720 rad |

48 条修正均显式通过 `generation_state_ref.field` 引用 `q_generation_start`。该字段是训练条件和主复核起点。`q_planning_start` 发生在采样之后，单独保留并复核。`teacher_contexts`、`teacher_context_ids`、`pregrasp_ik_calls` 未给出这 48 条人工点动各自的历史求解种子，不能从时间邻近推断当时每次 TRAC-IK 调用的确切初值。逐条实测 `measured_joints_rad` 用作最终 FK 证据，未输入主复核求解器。

### 标签口径

- `manual_refined=true`、`ik_feasible=true` 适用于全 48 条。所有记录均可纳入 M1 干净目标集合。
- `full_path_feasible=unknown`、`physical_success=unknown`。完整路径是否提高交给 M3 实验；M1 不以闭爪、抓取或抬升作为正样本门槛。
- 两场运行日志均有运动和点动，逐条标签均有实测 TCP 和关节读数，记 `runtime_pose_observed=true`。现有紧凑数据没有每个 `variant_id` 与独立运动事件的关联，`runtime_executed=unknown`。原 `executed=false` 和 `execution_started=false` 独立记录为抓取执行字段。萝卜场景 run 级别记录了一次回退点动的预检拒绝，该结果在附表保留，不能按行传播给 23 条抓姿。
- 物体类别来自两个 `experiment_result.json`，每个样本保留 `scene_id`、`candidate_id`、`variant_id` 和原始抓姿及评分。训练与验证先按完整场景划分，再按原始候选管理同源修正。两场可做留一场流程验证，正式训练可在试验结束后用全部 48 条拟合并另取独立场景评估。

[数据字段与 FiLM 输入约定](DATA_SCHEMA.md) · [机器可读汇总](M05_SUMMARY.json) · [48 条逐条审计](M05_MANUAL_RECORDS.jsonl)

在项目根目录可重跑 M0.5，Python 环境需要 NumPy 和 SciPy。

```bash
genx_adapter/.venv-m0/bin/python genx_adapter/scripts/audit_compact.py --output genx_adapter/docs
```

使用随附依赖复现原模型 CPU 基线的命令如下。将 `banana` 改为 `radish` 可重跑第二个场景。

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=whole-grasp/third_party/GraspGenX/.venv/lib/python3.11/site-packages \
genx_adapter/.venv-m0/bin/python genx_adapter/scripts/replay_genx.py \
  --genx-root whole-grasp/third_party/GraspGenX \
  --capture data/banana/scene_0001.zip --model-input-cpu \
  --output genx_adapter/outputs/m0/banana_cpu_baseline.json
```

在可访问 GPU 的会话中复跑公开入口 CUDA 基线。

```bash
PYTHONDONTWRITEBYTECODE=1 HF_HOME=genx_adapter/.venv-m0/hf \
TORCH_EXTENSIONS_DIR=genx_adapter/.venv-m0/torch-extensions \
genx_adapter/.venv-m0/bin/python genx_adapter/scripts/replay_genx.py \
  --genx-root whole-grasp/third_party/GraspGenX \
  --capture data/banana/scene_0001.zip \
  --output genx_adapter/outputs/m0/banana_cuda_baseline.json
```

去噪训练的目标是提高生成抓姿的直接可用性，降低无效候选筛选、几何微调、重复 IK 与救援以及路径搜索开销。实机阶段保留最终 IK、碰撞检查、路径安全检查和控制器保护。端点 IK 可达性、路径可行性、夹持质量和实抓成功各自使用独立证据。
