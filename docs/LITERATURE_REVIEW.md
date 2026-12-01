# 文献研读与论文改进路线

整理日期：2026-11-21。[文档导航](README.md)。

合并近三年Top10、点云融合/抓取专项、网络创新和GenX短期路线。各报告保留原核对日期、论文链接、开源状态和适配限制；整理不等于重新核验论文或更新其公开状态。当前研究决定查[研究进度](../RESEARCH_STATUS.md)，已实现的机制查对应专题。

## 阅读顺序与原记录

| 内容 | 原文件 |
| --- | --- |
| [Whole-Grasp 近三年文献研读报告（2024–2026，Top 10）](#src-literature-review-top10) | `LITERATURE_REVIEW_TOP10.md` |
| [点云分层与抓取质量：专项研读及改进路线（2024–2026）](#src-fusion-and-grasp-review-2026) | `FUSION_AND_GRASP_REVIEW_2026.md` |
| [whole-grasp：抓取网络文献与期刊创新路线](#src-network-innovation-review-20261101) | `NETWORK_INNOVATION_REVIEW_20261101.md` |
| [时间受限下的 GenX 改进：文献与可执行研究路线](#src-genx-practical-literature-20261105) | `GENX_PRACTICAL_LITERATURE_20261105.md` |

## 主要记录

<a id="src-literature-review-top10"></a>

### Whole-Grasp 近三年文献研读报告（2024–2026，Top 10）

原文件：`LITERATURE_REVIEW_TOP10.md`。记录日期、结论和证据范围按原文保留。

<a id="src-literature-review-top10--whole-grasp-近三年文献研读报告20242026top-10"></a>


2026-10-20 专项补充：[点云分层与抓取质量：近期论文、开源状态与改进路线](#src-fusion-and-grasp-review-2026)。针对当前融合重影、候选生成与最终排序问题，包含 BUFFER-X / TPAMI 2026、Generalized-CVO、GraspGen-X、EconomicGrasp、GraspMolmo 等。

> 核对日期：2026-10-14。范围：按正式会议/期刊发表年份筛选 2024、2025、2026 年论文。  
> 有些论文的 arXiv 首发早于正式发表，例如 VAMP、ForceSight 首发于 2023 年、正式发表于 ICRA 2024；这里明确区分，不把仓库更新日期当成论文年份。  
> 方法介绍来自各节所列官方论文、作者项目页及仓库；“如何用于本项目”和工作量是本报告的判断，尚未通过本项目实验验证。公开仓库均未在本机安装运行。

<a id="src-literature-review-top10--1-对上一版的修订与核心判断"></a>

#### 1. 对上一版的修订与核心判断

上一版把 Active Grasp（2022）、Ruckig（2021）、STORM（2021）、cuRobo 初版（2023）、Handover-Sim2Real（2023）放入主名单，没有满足近期文献要求。本版用五篇 2024–2025 年论文替换，重新组织方法建议和实验设计。旧方法可以作为经典参考或实现工具，但不占本版十篇名额。

还需要修正一个研究判断：**仅补上 2022 年论文缺少的碰撞检查，不能充分说明今天的创新性。** 主动抓取任务不确定性、在线轨迹调整、跨阶段联合规划和接触友好递送，都已有近期工作。你的方法需要解决一个可验证的问题，例如：

> 在部分可观测场景中，如何识别当前任务失败是因为“信息不足”还是“动作选择不合适”，进而分配观察与规划预算，并可靠地决定什么时候停止观察？

近期文献适合用于判断研究前沿；能否发表还取决于方法区别、实验强度和结论。采用近三年方法本身不会自动带来新意。

<a id="src-literature-review-top10--2-十篇总览"></a>

#### 2. 十篇总览

| # | 论文简称 | 正式发表 | 主要方向 | 官方公开资源 | 对本项目最有用的内容 |
|---|---|---|---|---|---|
| 1 | ActiveNGF | NeurIPS 2024 | 主动感知/抓取 | [仓库](https://github.com/mahaoxiang822/ActiveNGF)，仍有评测 TODO | 用抓取预测不一致决定观察 |
| 2 | Next Best Sense | ICRA 2025 | NBV/深度不确定性 | [仓库](https://github.com/armlabstanford/NextBestSense)，部分功能待补 | 比较几何重建与任务信息增益 |
| 3 | TARGO / TARGO-Net | IJCV 2026 | 遮挡目标抓取 | [代码、模型、数据](https://github.com/TARGO-benchmark/TARGO) | 按遮挡分层，以及单视图补全对照 |
| 4 | BoundMPC | IJRR 2025 | 在线轨迹规划/路径跟随 | [仓库](https://github.com/TU-Wien-ACIN-CDS/BoundMPC) | 在允许的位姿误差范围内优化轨迹 |
| 5 | VAMP | ICRA 2024 | 采样规划/碰撞加速 | [仓库](https://github.com/KavrakiLab/vamp) | 批量 FK/碰撞检查与快速候选评估 |
| 6 | cuTAMP | RSS 2025 | 任务与运动联合规划 | [仓库](https://github.com/NVlabs/cuTAMP) | 同时考虑抓取、后续位姿和完整任务 |
| 7 | PRESTO | ICRA 2025 | 轨迹初值/扩散/优化 | [代码、数据、预训练资源](https://github.com/kiwi-sherbet/PRESTO) | 好的轨迹初值和后续修复 |
| 8 | ContactHandover | IROS 2024 | 机器人到人递送 | [论文](https://arxiv.org/abs/2404.01402)；未核实到可用官方代码 | 为接收者保留物体接触区域 |
| 9 | ForceSight | ICRA 2024 | 视觉与力闭环 | [代码、模型、数据入口](https://github.com/force-sight/forcesight) | 视觉目标和力目标共同驱动动作切换 |
| 10 | GenH2R | CVPR 2024 | 动态人机交接 | [评测代码和预训练模型](https://github.com/chenjy2003/genh2r)，训练等部分未完整公开 | 短时运动预测与动态交接评测 |

这里区分的是领域重要期刊和会议：IJRR、IJCV 属于重要研究期刊，RSS、NeurIPS、CVPR 及 ICRA/IROS 属于相应领域的重要会议；它们不等同于同一个“中科院一区”或 CCF 分类。正式投稿时需按目标期刊及单位采用的分区版本核对。

<a id="src-literature-review-top10--3-分篇研读与落地建议"></a>

#### 3. 分篇研读与落地建议

<a id="src-literature-review-top10--01-active-perception-for-grasp-detection-via-neural-graspness-field"></a>

##### 01. Active Perception for Grasp Detection via Neural Graspness Field

发表：NeurIPS 2024。作者：Haoxiang Ma、Modi Shi、Boyang Gao、Di Huang。  
资源：[正式论文页面](https://proceedings.neurips.cc/paper_files/paper/2024/hash/4364fef031fdf7bfd9d1c9c56b287084-Abstract-Conference.html) · [官方仓库](https://github.com/mahaoxiang822/ActiveNGF)。

**在做什么。** 在线构建 Neural Graspness Field 表示抓取分布，利用该场与预训练 graspness 网络的预测不一致选择下一视角，同时通过神经场采样辅助抓取检测。作者在 GraspNet-1Billion 和真机上评估抓取表现与观察时间的权衡。

**对你有什么用。** 当前 `active_view_scoring.py` 的接触/扫掠评分使用几何代理。可以增加真实抓取候选的观测历史：每轮运行 GraspNet，把候选变换到基坐标系，按夹爪对称性聚类，统计位置、方向、物理接触质量和规划结果的变化，再观察最可能改变决策的区域。

**怎么快速借鉴。** 先实现“抓取簇历史 + 不一致评分 + 提前停止”，保留当前点云和 GraspNet。这个版本只是受 ActiveNGF 启发的替代实现，不能称为 ActiveNGF 复现。

**难点与论文边界。** 累计观测状态共享大量深度数据，预测一致不代表独立证据或真实正确；错误抓取也可能一直稳定。停止判断还应检查新视角是否提供了新的接触区域支持、完整工作流是否通过。官方仓库 README 仍注明开发中、评测代码待补。

**定位。** 主动抓取主线的近期对照对象；完整运行可行性通过后再决定是否作为直接数值基线。思想原型工作量：中；完整 Nero 接入：高。

<a id="src-literature-review-top10--02-next-best-sense-guiding-vision-and-touch-with-fisherrf-for-3d-gaussian-splatting"></a>

##### 02. Next Best Sense: Guiding Vision and Touch with FisherRF for 3D Gaussian Splatting

发表：ICRA 2025；官方仓库标注 Oral。  
资源：[论文](https://arxiv.org/abs/2410.04680) · [作者项目页](https://arm.stanford.edu/next-best-sense) · [官方仓库](https://github.com/armlabstanford/NextBestSense)。

**在做什么。** 少视图 3DGS 重建结合语义深度对齐及几何监督，再把 FisherRF 扩展到深度不确定性，用于选择视角和触摸位置。它的实验重点是重建与主动感知。

**对你有什么用。** 学习把“新看到了多少表面”与“消除了多少不确定性”区分开。你的任务还可以进一步限制感兴趣区域：只考虑抓取接触区、夹爪接近区域或运输扫掠体附近的信息价值。

**怎么快速借鉴。** 先用录制的 RGB-D、相机外参和共同候选视角做离线视角排序。如果 FisherRF 管线不能在时间预算内跑通，可先保留 surface coverage 和简单 unknown-space visibility 对照，不能把它们命名为 FisherRF。

**难点与论文边界。** 迁移到 Nero 需要整合 3DGS 训练、相机位姿和规划；官方环境包含 ROS1、Nerfstudio 分支及较高显存需求。仓库仍列出在线触觉选择和消融代码的待完成内容。3DGS 重建质量高，也不能直接视为机器人全身碰撞地图准确。

**定位。** 重建驱动 NBV 的参考/可选对照，不是同任务抓取成功率基线。离线 scorer 工作量：中高；完整系统迁移：高。

<a id="src-literature-review-top10--03-targo-and-targo-net-benchmarking-target-driven-object-grasping-under-occlusions"></a>

##### 03. TARGO and TARGO-Net: Benchmarking Target-Driven Object Grasping Under Occlusions

发表：International Journal of Computer Vision，2026；DOI：10.1007/s11263-025-02716-9。  
资源：[正式论文](https://doi.org/10.1007/s11263-025-02716-9) · [项目页](https://targo-benchmark.github.io/) · [代码、权重和数据](https://github.com/TARGO-benchmark/TARGO)。

**在做什么。** 建立按遮挡程度分层的目标抓取基准，研究单帧 RGB-D 下直接抓取目标。TARGO-Net 补全目标形状，再结合目标和场景特征预测抓取。其基准含合成及真实场景。

**对你有什么用。** 最重要的是评测方式：不同遮挡程度下，单视图强抓取器与主动多视图策略的优劣在哪里？这比仅与旧 GraspNet 单视图版本比较更有说服力。

**怎么快速借鉴。** 优先建立低、中、高遮挡场景，画成功率、观察次数和总时间的关系。若已具备相应数据格式，可先运行仓库最小测试场景和 checkpoint，评估作为离线抓取对照的成本。

**难点与论文边界。** 论文遮挡率需要同视角下的目标独立可见面积作参照；真实场景里不能把 mask 小直接叫“真实遮挡率”。使用覆盖代理时应标注 proxy；严格评测可在布置遮挡前采目标单独图像，或使用仿真真值。补全点不等于观测证据，也不能据此清除未知空间碰撞风险。

**定位。** 近期遮挡抓取基线候选和实验设计来源。分层评测工作量：低中；模型真机适配：高。

<a id="src-literature-review-top10--04-boundmpc-cartesian-path-following-with-error-bounds-based-on-model-predictive-control-in-the-joint-space"></a>

##### 04. BoundMPC: Cartesian Path Following with Error Bounds Based on Model Predictive Control in the Joint Space

发表：The International Journal of Robotics Research，2025，44(8):1287–1316；2025-01-16 online。  
资源：[期刊论文](https://doi.org/10.1177/02783649241309354) · [作者机构记录](https://repositum.tuwien.at/handle/20.500.12708/213519) · [官方仓库](https://github.com/TU-Wien-ACIN-CDS/BoundMPC)。

**在做什么。** 给定笛卡尔参考路径及位置/姿态误差边界，在线优化关节轨迹；允许末端在规定范围内偏离路径，以适应机械臂运动学和任务约束。作者在 7 自由度 KUKA 上展示窄空间搬运、动态抓取点等任务。

**对你有什么用。** 这篇与“安全路径 → 连续轨迹 → MIT 跟踪 → 视觉修正”最贴近。不同阶段可以给不同的修正自由度：抓取接近时严格约束接近轴，NBV 时允许相机在目标附近小范围调整，递送时允许末端适应接收者运动。

**怎么快速借鉴。** 先做“规划安全走廊内的视觉修正”：对局部候选位姿和关节路径重新检查碰撞，在允许的视角/姿态容差内选择更好目标，再通过现有 MIT 执行。它是轻量方法，不能称为完整 BoundMPC。

**难点与论文边界。** 末端位姿处于走廊内不保证整条机械臂和携带物无碰撞，仍需全身检查。官方代码使用 ROS2 Humble、CasADi/Ipopt，并注明公开配置缺少实现其实时表现所需的 HSL MA57 求解器，不能承诺直接获得论文实时频率。

**定位。** 轨迹控制方向最应先读的一篇；可借方法或做单独规划实验。轻量走廊修正工作量：中；完整 MPC 接入：高。

<a id="src-literature-review-top10--05-motions-in-microseconds-via-vectorized-sampling-based-planningvamp"></a>

##### 05. Motions in Microseconds via Vectorized Sampling-Based Planning（VAMP）

发表：ICRA 2024；DOI：10.1109/ICRA57147.2024.10611190。  
资源：[正式论文页面](https://ieeexplore.ieee.org/document/10611190/) · [公开论文](https://arxiv.org/abs/2309.14545) · [官方仓库](https://github.com/KavrakiLab/vamp)。

**在做什么。** 通过 SIMD 向量化加速采样规划中的正运动学和碰撞检查，以提高规划频率。论文研究几何规划性能，微秒级结果来自作者特定模型、硬件和测试设置。

**对你有什么用。** 每轮对 Top-K 抓取做完整预检会增加计算量。这篇提示应先测量主要耗时，再对 FK、碰撞距离计算和路径采样进行批量处理，降低闭环决策延迟。

**怎么快速借鉴。** 先记录单候选预检的 FK、碰撞、IK 和规划耗时；缓存同一关节状态的 FK，批量计算球/胶囊到环境距离。若瓶颈确实在碰撞检查，再评估 VAMP adapter。

**难点与论文边界。** 官方现成模型不含 Nero；自定义机械臂需要 tracing 编译生成相应代码和碰撞球分解。当前仓库还包含后续算法，复现 ICRA 2024 应固定版本和规划器。加速几何规划也不自动满足 jerk、力矩或携物稳定性约束。

**定位。** 近期快速采样规划基线候选；优化现有检查器也有直接工程收益。现有代码批量化工作量：低中；完整 Nero 移植：中高。

<a id="src-literature-review-top10--06-differentiable-gpu-parallelized-task-and-motion-planningcutamp"></a>

##### 06. Differentiable GPU-Parallelized Task and Motion Planning（cuTAMP）

发表：RSS 2025；DOI：10.15607/RSS.2025.XXI.050。  
资源：[正式论文页面](https://roboticsproceedings.org/rss21/p050.html) · [项目页](https://cutamp.github.io/) · [官方代码](https://github.com/NVlabs/cuTAMP)。

**在做什么。** 对动作序列骨架进行离散搜索，并在每个骨架下用 GPU 并行优化连续参数，求解抓取、放置及运动约束。项目还使用 cuRobo 生成完整运动轨迹。

**对你有什么用。** 当前抓取姿态会影响抬升、运输、递送和返回。应保留多个抓取候选，并允许部分后续位姿一起变化，而不是先固定最高分抓取，后续失败再逐个增加补丁。

**怎么快速借鉴。** 用现有规划器枚举“抓取簇 × 抬升方向/高度 × 运输中间位姿 × 递送姿态”，按完整任务成功、路径成本和接收者可达性统一选择。先做有限候选搜索，无需立刻实现可微 TAMP。

**难点与论文边界。** cuTAMP 已经联合考虑任务和运动，因此“把抓取和运输一起预检”不是充分创新；需要进一步证明你的部分可观测闭环决策、信息采集或失败预算分配有新贡献。官方仓库明确要求固定兼容的 cuRobo v0.7.8，不能随意安装最新版本。

**定位。** 全流程任务规划的近期相关工作；只有把任务和状态假设对齐后才能做直接比较。有限联合搜索工作量：中；完整 TAMP 迁移：高。

<a id="src-literature-review-top10--07-presto-fast-motion-planning-using-diffusion-models-based-on-key-configuration-environment-representation"></a>

##### 07. PRESTO: Fast Motion Planning Using Diffusion Models Based on Key-Configuration Environment Representation

发表：ICRA 2025。  
资源：[论文](https://arxiv.org/abs/2409.16012) · [项目页](https://kiwi-sherbet.github.io/PRESTO/) · [官方代码及模型入口](https://github.com/kiwi-sherbet/PRESTO)。

**在做什么。** 用关键关节配置表征配置空间障碍，条件扩散模型生成轨迹初值，再由轨迹优化修复碰撞片段。实验关注包括窄通道在内的困难规划。

**对你有什么用。** “现有规划器没找到路”可能来自初值和搜索预算，而非场景不可达。轨迹初值、局部修复和多样性应独立评估，这也会影响你如何解释失败并选择观察动作。

**怎么快速借鉴。** 先建立多初值优化：RRT 路径、上一次同抓取簇的成功路径，以及若干中间位姿路径；对这些初值统一做局部优化和碰撞复检。这个版本借鉴其规划流程，不包含 PRESTO 的学习贡献。

**难点与论文边界。** 当前代码依赖特定 cuRobo 版本；预训练模型不应假定能直接迁移到 Nero 的关节配置空间。完整复现可能涉及新机器人数据和训练，时间紧时收益不确定。

**定位。** 轨迹优化/多初值的思想来源；在相同机器人基准上可做直接规划对照。多初值原型工作量：中；完整 Nero 学习迁移：高。

<a id="src-literature-review-top10--08-contacthandover-contact-guided-robot-to-human-object-handover"></a>

##### 08. ContactHandover: Contact-Guided Robot-to-Human Object Handover

发表：IROS 2024；论文 arXiv 版本明确注明接收。  
资源：[论文](https://arxiv.org/abs/2404.01402)。截至核对日，未核实到可用的官方算法仓库。

**在做什么。** 同时预测机器人抓取和人的接触区域；抓取排序惩罚遮挡人类接触点的候选，递送位姿再考虑人的接触可达性和手臂运动代价。作者在多种日常物体上评估。

**对你有什么用。** 你已经有抓取和递送，最直接的连接方式是在选抓取时考虑“人接下来从哪儿接”。尤其是瓶子、工具和细长物体，机器人抓哪里会决定人能否自然接住。

**怎么快速借鉴。** 对有限物体类别定义或标注 human-contact region，再用夹爪/手掌几何计算遮挡比例，在通过完整预检的候选中重排序。递送姿态也按这一区域朝向接收者选择。

**难点与论文边界。** “给人留下接触区域”已经是该论文的核心，简单加同类评分仍是复现式改进。可研究接触区域被遮挡时是否值得主动观察，以及如何兼顾机器人抓取稳定、路径和人的可接触性。主轴端部不一定是正确人体接触区，几何启发需限定对象范围并验证。

**定位。** 当前 robot-to-human 任务高度相关的比较对象和设计来源。有限类别几何版本工作量：低中；完整网络复现：高。

<a id="src-literature-review-top10--09-forcesight-text-guided-mobile-manipulation-with-visual-force-goals"></a>

##### 09. ForceSight: Text-Guided Mobile Manipulation with Visual-Force Goals

发表：ICRA 2024；arXiv 首发 2023。  
资源：[项目页及发表信息](https://force-sight.github.io/) · [论文](https://arxiv.org/abs/2309.12312) · [官方代码](https://github.com/force-sight/forcesight)。

**在做什么。** 从 RGB-D 和文本预测末端运动学目标、夹爪宽度与力目标，通过视觉和力误差闭环执行操作，并切换动作原语。

**对你有什么用。** MIT/阻抗控制可以向递送提供接触反馈，但“启动阻抗”不等于“知道人是否接管”。借鉴其目标表达，可把展示物体、确认接管、释放和退让写成有观测依据的状态机。

**怎么快速借鉴。** 先保留现有视觉目标。记录递送时物体/手的相对运动、夹爪状态和关节力矩残差，用短时间窗口判断接管，再与位置阈值释放对照。无需重训语言视觉模型。

**难点与论文边界。** 原系统的力觉硬件和机器人不同。Nero 电机力矩包含摩擦、模型误差与加减速效应，不能直接当精确六维接触力；需做静止负载与运动条件下的误差评估。视觉-力目标本身也已有先例，创新应体现不确定性下的接管决策及可测收益。

**定位。** 人机递送控制的思想来源。适配完整模型为高工作量；现有反馈的状态机原型为中工作量。

<a id="src-literature-review-top10--10-genh2r-learning-generalizable-human-to-robot-handover-via-scalable-simulation-demonstration-and-imitation"></a>

##### 10. GenH2R: Learning Generalizable Human-to-Robot Handover via Scalable Simulation, Demonstration, and Imitation

发表：CVPR 2024，pp.16362–16372。  
资源：[正式论文页面](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_GenH2R_Learning_Generalizable_Human-to-Robot_Handover_via_Scalable_Simulation_Demonstration_and_CVPR_2024_paper.html) · [项目页](https://genh2r.github.io/) · [官方代码](https://github.com/chenjy2003/genh2r)。

**在做什么。** 合成交接场景并生成示范，用带未来预测辅助目标的时空模仿学习训练动态交接策略，测试未见物体和运动模式的泛化。

**对你有什么用。** 可借鉴“预测将到哪里”与“追踪当前在哪里”的比较。递送时，短时手部位姿历史可用于预测接收位置，减少末端滞后与反复追赶；不必立刻训练整套策略。

**怎么快速借鉴。** 先实现恒速/Kalman 预测作为基线，与当前目标跟随比较。加入目标突变、遮挡、暂停和撤手的试验，记录超调、交接时间和任务失败。

**难点与论文边界。** 其任务是人把物体交给机器人，与你的主要递送方向相反，不能直接比较交接成功率。官方仓库释放了评测与预训练模型，但仍注明场景生成、示范和训练代码待清理发布。

**定位。** 动态人机交互、预测和评测来源。轻量运动预测工作量：低中；完整训练迁移：高。

补充核对：MobileH2R 是 CVPR 2025 的后续移动交接工作，但其项目页 Code 链接在本次核对中指向上述 GenH2R 仓库；未核实到独立完整 MobileH2R 发布，因此本版选资源归属更明确的 GenH2R。[MobileH2R 正式论文](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_MobileH2R_Learning_Generalizable_Human_to_Mobile_Robot_Handover_Exclusively_from_CVPR_2025_paper.html) · [项目页](https://mobileh2r.github.io/)。

<a id="src-literature-review-top10--4-这些论文如何改变对你项目的建议"></a>

#### 4. 这些论文如何改变对你项目的建议

<a id="src-literature-review-top10--41-先确认现有能力与仍需实现的能力"></a>

##### 4.1 先确认现有能力与仍需实现的能力

根据本次和上一轮查看的代码：

- `active_view_scoring.py` 已有 surface/contact/sweep/occlusion/motion 项；其中 sweep 存在明确的方向代理模式，不能直接宣称已经建立完整 uncertain-voxel 地图。
- `grasp_candidates.py` 已有物理开口和左右接触点统计，以及完整工作流过滤；点数平衡不等于连续接触面，也不等于力闭合证明。
- `grasp_workflow.py` / `grasp_planner.py` 可用于跨阶段预检，适合作为新决策模块的基础。
- `trajectory_time_param.py` 已有保关节直线路径的五次时间缩放，`mit_trajectory_executor.py` 有持续 MIT 会话；完整运行表现仍以真机日志和实验为准。

因此，建议的新贡献应集中在“如何用现有检查结果作决策”，而非重复实现相同检查。

<a id="src-literature-review-top10--42-主线-a观察与规划预算的失败感知分配"></a>

##### 4.2 主线 A：观察与规划预算的失败感知分配

推荐优先级：最高。主要参考 ActiveNGF、TARGO、cuTAMP，必要时借鉴 VAMP 减少预检耗时。

闭环过程：

1. 更新观测和场景表示，运行 Top-K 抓取。
2. 在基坐标系维护对称性兼容的抓取簇与新观测支持。
3. 对代表候选分配有限的完整工作流规划预算。
4. 根据“失败证据 + 新视图可能产生的收益”选择动作。
5. 达到稳定性、执行条件和停止代价要求时执行，否则继续观察或重新搜索。

失败标签要准确：

| 可获得的证据 | 合理标签 | 对决策的意义 |
|---|---|---|
| 多视角下抓取/接触证据变化明显 | 抓取观测不一致 | 继续观察相关区域可能有益 |
| 已观测障碍与某条路径明确相交 | 当前路径确定碰撞 | 换路径/抓取；不等于该目标没有任何可行路径 |
| 路径进入未观测区域，保守模型拒绝 | 未知空间阻挡 | 新视角可能解除保守拒绝 |
| IK 求解器在给定种子/时间内失败 | IK 求解失败 | 换种子/姿态/求解器；不等于数学上不可达 |
| 规划器超时 | 搜索预算耗尽 | 增加/转移规划预算；不等于确定碰撞 |
| 至少一个候选完成全流程预检 | 模型下工作流可执行 | 与抓取证据、跟踪裕量共同决定执行 |

“未知空间阻挡”需要明确的 observed-free / occupied / unknown 表示及射线更新；仅有点云缺点区域不能提供该标签。若当前来不及实现占用图，第一版应先做抓取一致性、预检结果和预算决策，并明确简化范围。

可验证假设：相同总时间或运动预算下，失败感知决策减少无效观察和无效规划，提升完整任务成功率。这个假设需要实验，不能先当论文结论。

<a id="src-literature-review-top10--43-主线-b约束范围内的视觉轨迹修正"></a>

##### 4.3 主线 B：约束范围内的视觉轨迹修正

推荐优先级：第二。主要参考 BoundMPC、PRESTO、VAMP。

将固定路径上的执行扩展为：在经过验证的局部可行区域内，用视觉误差重新选择末端位姿/轨迹，并对整臂、相机和携物重新检查碰撞。可同时比较不同初值和局部修复方式。

这条线要求证明：修正带来的精度、成功率或时间收益，超过其计算和停顿成本。若只是到 NBV 后再拍一张图、调整一下，通常仍主要是工程闭环。

<a id="src-literature-review-top10--44-主线-c观察接收者需要的接触区域"></a>

##### 4.4 主线 C：观察接收者需要的接触区域

推荐优先级：有稳定递送实验条件时。主要参考 ContactHandover、ForceSight、GenH2R。

抓取不只考虑机器人左右手指的接触，还考虑人稍后从哪里接、该区域是否被看清、是否被夹爪遮挡，以及人在运动时如何确认接管。

可验证假设：在机器人抓取稳定性相近时，接收者接触区域可见性及可达性提高，能降低交接时间、失败和误释放。若无人体接触区域真值、重复交接实验或可靠力觉依据，不宜把该方向作为主贡献。

<a id="src-literature-review-top10--5-快速实现的取舍"></a>

#### 5. 快速实现的取舍

以下为工程判断，工作量不包含完整训练、系统性真机实验和论文写作。

| 建议动作 | 工作量 | 最直接收益 | 论文角色 |
|---|---|---|---|
| 标准化每轮抓取、预检和失败日志 | 低 | 找到真正瓶颈、支撑消融 | 必需实验基础 |
| 抓取簇历史与新视角支持、提前停止 | 中 | 减少固定采图的浪费 | 主动感知方法组成 |
| 规划失败分类及预算分配 | 中 | 减少无效采图/重复规划 | 潜在主贡献，需近期对照 |
| 对路径附近未知区域进行视角评分 | 中高 | 将观察直接关联可执行性 | 潜在主贡献，需要占用表示 |
| 预检 FK/碰撞批量化 | 低中 | 使上述闭环能及时运行 | 支持组件 |
| 几何人体接触区重排序 | 低中 | 连接抓取与递送 | 辅助贡献，需接收效果实验 |
| 受约束的视觉局部修正 | 中高 | 处理小位姿误差和动态目标 | 可独立研究，验证成本高 |
| 完整迁移 PRESTO/cuTAMP/3DGS | 高 | 引入更强规划/感知模块 | 时间紧时排后 |

阅读顺序建议：**ActiveNGF → BoundMPC → ContactHandover → TARGO → cuTAMP**。它们分别帮助判断“看哪里”“如何改轨迹”“抓哪里给人接”“如何评测遮挡”“如何考虑后续任务”。

<a id="src-literature-review-top10--6-基线与实验应如何更新"></a>

#### 6. 基线与实验应如何更新

<a id="src-literature-review-top10--主动感知"></a>

##### 主动感知

保留 single-view、fixed multi-view、random reachable、surface gain 等可控基线；增加抓取任务信息驱动的方法。ActiveNGF 若能复现，应作为近期方法对照；如果只实现其思想近似，必须单独命名并报告差异。Next Best Sense 是重建型策略对照，需要统一视角集、运动成本和总时间预算。

至少比较：固定视图数、仅抓取一致性早停、加入工作流条件早停、再加入失败感知动作选择。用相同抓取网络和规划后端隔离策略差异，再补一个不同网络/规划器验证通用性。

<a id="src-literature-review-top10--抓取与任务规划"></a>

##### 抓取与任务规划

TARGO-Net 可作为强单视图目标抓取对照；对比要同时注明感知输入和网络差异。候选选择应比较逐个贪心预检与有限跨阶段联合搜索。cuTAMP 是联合规划的近期参考，不强行与不同任务的原论文成功率比较。

<a id="src-literature-review-top10--轨迹与人机交互"></a>

##### 轨迹与人机交互

当前 quintic + MIT 可以作为执行层基线。增加视觉局部修正后，比较跟踪误差、规划耗时、执行时间、最小间隙和停止次数；预测接收位置则比较静态跟随与短时运动预测。接触友好抓取与释放策略应分开消融。

<a id="src-literature-review-top10--结果可信度"></a>

##### 结果可信度

报告完整任务成功、观察次数、总耗时、规划超时、碰撞拒绝和执行失败；规划失败也计入任务分母。分遮挡程度和物体类别报告，并给试验数与置信区间。阈值和权重在独立调参场景确定，测试场景避免继续调参。

<a id="src-literature-review-top10--7-论文潜力的实际判断"></a>

#### 7. 论文潜力的实际判断

这批文献覆盖了近三年的相关方法，但十篇不能替代系统性的新颖性检索。当前最有希望形成清楚问题的是“有限预算下，观察、重选抓取与重新规划该如何切换”；现有完整工作流检查能够为它提供有价值的反馈。

是否足以支撑高水平期刊，取决于你能否证明：决策机制区别于近期任务主动感知和联合规划方法；收益在控制好网络、规划器与预算后仍存在；并且能解释哪些场景有效、哪些场景无效。仅更换 IK、增加若干几何阈值或把多个开源模块串起来，证据仍不足。

旧的 Active Grasp、Ruckig、cuRobo 可以继续用作工具或经典对照，但本文献主名单和研究定位已更新为 2024–2026 年工作。



<details>
<summary>点云分层与抓取质量：专项研读及改进路线（2024–2026）（原记录）</summary>

<a id="src-fusion-and-grasp-review-2026"></a>

### 点云分层与抓取质量：专项研读及改进路线（2024–2026）

原文件：`FUSION_AND_GRASP_REVIEW_2026.md`。记录日期、结论和证据范围按原文保留。

<a id="src-fusion-and-grasp-review-2026--点云分层与抓取质量专项研读及改进路线20242026"></a>


> 核对日期：2026-10-20。只采用作者论文、正式出版信息和官方仓库作为方法依据。  
> 本报告检查了本项目代码和一份历史配准日志，但没有安装外部方法、下载权重或执行机械臂。仓库“有代码/权重”不等于已在本机验证。工作量、优先级及研究建议是结合项目的判断，不是论文结论。

<a id="src-fusion-and-grasp-review-2026--1-先给判断"></a>

#### 1. 先给判断

当前优先级应是：**确认坐标与观测一致性 → 量化配准误差 → 检查候选生成和排序各自的问题 → 再替换模型。**

分层会改变物体厚度、法向、双侧接触支持和宽度估计，因此这两处故障可能串联。给重影点云换一个更强的抓取器，不保证得到正确结果。

“人认为最优”也不是单一指标。抓得稳、手臂容易执行、便于后续使用、为人保留接取区域，可能偏好不同姿态。需要先说明任务，否则不能把主观不满意直接归因于网络太简单。

<a id="src-fusion-and-grasp-review-2026--2-本项目中已经核实的事实"></a>

#### 2. 本项目中已经核实的事实

<a id="src-fusion-and-grasp-review-2026--21-不是没有配准而是配准的启用条件约束和证据需要检查"></a>

##### 2.1 不是没有配准，而是配准的启用条件、约束和证据需要检查

- [pointcloud_fusion.py](../real_nero_grasp/pointcloud_fusion.py) 已有小平移校正、保守刚体 ICP、桌面 Z/roll/pitch 校正，以及特定圆形目标模式的静态结构 XY/yaw 校正。
- [cli.py](../real_nero_grasp/cli.py) 的 `--active-fusion-rigid-icp` 是 `store_true`，默认不启用。当前默认估计器为 `point_to_point`，不能笼统描述为系统已默认运行 point-to-plane ICP。
- 抽查 [2026-10-15 的历史配准日志](../logs/2026-10-15_23-10-29_254869_p656994/2026-10-15_23-10-47_490076/active_fusion_registration.json)，`side1.icp.applied=false`、`reason=disabled`。**这不是截图对应运行已被确认的证据。**
- `register_active_fusion_views` 以首视图为参考，不是所有视图的联合位姿优化。首视图覆盖不足或本身存在误差，会影响后续视图校正。
- 圆形目标模式刻意不做目标局部平移/ICP，以免把物体相对两侧的真实表面错误拉到一起；这项保护不能未经对照直接删除。
- [active_view.py](../real_nero_grasp/active_view.py) 已有 voxel/surfel 目标融合分支，也已有采图前等待静止。不能把“加 surfel”或“加等待”当成当前缺失模块。

截图中有疑似多视图轮廓重影，但缺少尺度、各视图独立颜色和剖面，不能仅凭图确定是手眼、同步、深度还是配准问题。尤其要区别“同一表面出现重复层”和“物体相对两侧本来就不同”。

<a id="src-fusion-and-grasp-review-2026--22-最终推荐不是直接取-graspnet-最高分"></a>

##### 2.2 最终推荐不是直接取 GraspNet 最高分

[grasp_candidates.py](../real_nero_grasp/grasp_candidates.py) 的当前 `recommendation_score` 为：

```text
0.10 × 网络分数归一化 + 0.25 × 双侧接触分数
+ 0.25 × 方向分数 + 0.10 × 宽度适配分数
+ 0.10 × 路径分数 + 0.15 × 朝向分数
+ 0.025 × 中心分数 + 0.025 × 桌面余量分数
```

这里的权重不代表经过消融确定的物理最优比例。若接触点统计被重影放大，或方向偏好设置不合任务，换网络后仍可能选错。

[grasp_workflow.py](../real_nero_grasp/grasp_workflow.py) 还会按条件裁剪输入，例如上部关注和细长目标纵向范围；其他方向、宽度、碰撞和可达性检查也可能删掉理想姿态。必须保存：原始候选、每步删除原因、最终排序，才能区分：

| 现象 | 应优先改什么 |
|---|---|
| 原始 Top-K 中已经有理想候选，最后没有选中 | 排序、过滤规则、任务偏好 |
| 原始候选有，但在某一步被错误删除 | 对应输入裁剪或过滤条件 |
| 几何正确，但候选池里根本没有所需姿态 | 候选生成器、采样预算、夹爪适配 |
| 抓得稳，但抓住了使用/递送需要留出的部位 | 任务语义或接取偏好，而不是单纯提高抓取 AP |

<a id="src-fusion-and-grasp-review-2026--3-配准与融合建议看的四条路线"></a>

#### 3. 配准与融合：建议看的四条路线

<a id="src-fusion-and-grasp-review-2026--a1-buffer-xiccv-2025以及-tpami-2026-扩展版"></a>

##### A1. BUFFER-X：ICCV 2025，以及 TPAMI 2026 扩展版

会议论文：*BUFFER-X: Towards Zero-Shot Point Cloud Registration in Diverse Scenes*，ICCV 2025 Highlight。  
期刊扩展：*Toward Zero-Shot Point Cloud Registration Across Diverse Scales, Scenes, and Sensor Setups*，IEEE TPAMI 2026。

资源：[期刊 DOI](https://doi.org/10.1109/TPAMI.2026.3722524) · [期刊作者稿与出版信息](https://arxiv.org/abs/2601.02759) · [官方代码](https://github.com/MIT-SPARK/BUFFER-X)。作者稿列入 2026 年 11 月卷期；当前日期早于卷期月份，不将其误写为 11 月才接受。作者主页记录 8 月已接受。

**方法。** 自动估计体素/搜索尺度、分布感知采样及局部归一化，配合多尺度描述子和鲁棒匹配，减少跨场景使用时对固定尺度的依赖。期刊版加入 BUFFER-X-Lite 和扩展评测。[作者稿](https://arxiv.org/abs/2601.02759)

**如何用于你。** 若机器人位姿初值仍使两帧明显错位，且存在真实重叠，用它产生粗对应和相对位姿，再做精配准。保留机器人位姿先验，拒绝不合理大修正；不要每次允许目标自由地匹配到形状相似但错误的位置。

**公开程度与成本。** 有算法代码、预训练模型入口和测试入口；需要独立环境和算子编译。先处理自己的少量点云对，不必下载整个大规模基准。注意当前仓库含期刊扩展，复现 ICCV 原版应固定对应版本。[仓库](https://github.com/MIT-SPARK/BUFFER-X)

**限制。** 跨域基准表现不能证明本项目小物体达到毫米精度；无重叠、强对称和错误深度仍可能失败。适合“粗匹配难”，不是所有重影的默认答案。接入判断：中。

<a id="src-fusion-and-grasp-review-2026--a2-generalized-cvocvpr-2026"></a>

##### A2. Generalized-CVO：CVPR 2026

完整题名：*Generalized-CVO: Fast and Correspondence-Free Local Point Cloud Registration with Second Order Riemannian Optimization*。  
资源：[论文](https://arxiv.org/abs/2606.10019) · [官方代码](https://github.com/ToyotaResearchInstitute/gcvo)。仓库名称含 Generalized-GCVO，与论文题名略有差异。

**方法。** 把点云表示成带局部几何各向异性核的连续函数，在 SE(3) 上作二阶优化，不依赖一组固定的显式点对应。论文包含 RGB-D 跟踪和物体配准，适合已有初值后的局部修正。[论文](https://arxiv.org/abs/2606.10019)

**如何用于你。** 放在机器人外参初值之后，比较它与当前平移校正、保守 ICP 在共同可见表面的误差与错误接受率。代码也允许颜色等特征，适合检验“只看几何”是否不足。

**公开程度与成本。** 有 C++/CUDA 实现和点云对示例；不是可直接替换现有 Python 函数的同接口库。仓库说明重构版超过原论文实现，做论文对比需固定版本。它声明的 `T_s2t` 方向与直觉命名容易混淆，适配前必须做已知变换测试。[仓库](https://github.com/ToyotaResearchInstitute/gcvo)

**限制。** 是局部优化，不是免初始化全局配准，更不能补出没有观测过的表面。接入判断：中高；研究相关性高，但不是最快首试。

<a id="src-fusion-and-grasp-review-2026--a3-small_gicpjoss-2024实用基准而非顶刊创新"></a>

##### A3. small_gicp：JOSS 2024，实用基准而非顶刊创新

题名：*small_gicp: Efficient and parallel algorithms for point cloud registration*。  
资源：[软件论文](https://joss.theoj.org/papers/10.21105/joss.06948) · [官方代码](https://github.com/koide3/small_gicp)。

**方法与公开状态。** 提供 ICP、point-to-plane、GICP、VGICP 等 CPU 配准实现及 Python 接口，无需先训练网络。[仓库](https://github.com/koide3/small_gicp)

**如何用于你。** 最适合第一个离线对照：同一份原始点云、同一机器人初值、相同重叠区域，比较当前方法和 GICP。必须按物体实际尺度重新设距离和体素参数，不能照抄米级示例。

**限制。** “快”不等于一定更准；局部极小值和低重叠仍存在。推荐它是因为验证代价低，不是把普通算法库包装成论文贡献。接入判断：低中。

<a id="src-fusion-and-grasp-review-2026--a4-romacvpr-2024roma-v22025-预印本及新代码"></a>

##### A4. RoMa：CVPR 2024；RoMa v2：2025 预印本及新代码

资源：[RoMa 官方代码与论文入口](https://github.com/Parskatt/RoMa) · [RoMa v2 官方代码](https://github.com/Parskatt/RoMaV2)。v2 仓库当前引用为 arXiv:2511.15706，不能据此自动标为某个正式顶会版本。

**方法。** 图像稠密匹配及置信度估计，本身不是完整 RGB-D 点云融合系统。[RoMa](https://github.com/Parskatt/RoMa)

**如何用于你。** 若桌面几何近似平面、目标局部形状重复，但 RGB 有纹理，可以匹配两帧 RGB，利用各自真实深度反投影成 3D–3D 对应，再做鲁棒刚体估计和局部精配准。建议优先用静态背景特征，并避开深度不可靠的轮廓。

**限制。** 无纹理、反光或无效深度依然困难；不能把二维匹配结果直接当精确相机位姿。对纯色桌面不一定优于几何方法。接入判断：中；是条件性备用，不应一次全装。

<a id="src-fusion-and-grasp-review-2026--4-抓取三个能试的方法加一篇必须了解但暂不能直接跑的工作"></a>

#### 4. 抓取：三个能试的方法，加一篇必须了解但暂不能直接跑的工作

<a id="src-fusion-and-grasp-review-2026--b1-economicgraspeccv-2024"></a>

##### B1. EconomicGrasp：ECCV 2024

题名：*An Economic Framework for 6-DoF Grasp Detection*。会议为 ECCV 2024，Springer 论文集可显示 2025 年，二者不要混淆。  
资源：[论文](https://arxiv.org/abs/2407.08366) · [官方代码](https://github.com/iSEE-Laboratory/EconomicGrasp)。

**方法。** 用经济监督选择、交互式抓取头与复合评分改善抓取学习的效率与质量，属于与现有 GraspNet 风格任务接近的检测框架。[论文](https://arxiv.org/abs/2407.08366)

**如何用于你。** 当作较低迁移成本的近期生成器对照：导入已有点云，只替换候选生成，先保持接触、碰撞和完整工作流检查不变。另做网络原始排序与项目重排对照，以免生成器提升被旧规则掩盖。

**公开程度与成本。** 有算法、测试代码和 RealSense/Kinect 权重入口；不是一条 pip 命令完成，仍涉及 MinkowskiEngine、PointNet2、KNN 等依赖。[仓库](https://github.com/iSEE-Laboratory/EconomicGrasp)

**限制。** 训练节省资源不等于本项目推理必然更快；AP 改善不等于抓法符合人的任务习惯。接入判断：中。建议作为首个新抓取基线，而非默认最后方案。

<a id="src-fusion-and-grasp-review-2026--b2-graspgen-xcvpr-2026"></a>

##### B2. GraspGen-X：CVPR 2026

题名：*GraspGen-X: Cross-Embodiment 6-DOF Diffusion-based Grasping*。  
资源：[作者项目页与论文入口](https://graspgenx.github.io/) · [NVIDIA 正式发表记录](https://research.nvidia.com/labs/lpr/publication/han2025graspgenx/) · [官方代码](https://github.com/NVlabs/GraspGenX)。

**方法。** 在扩散式抓取生成中加入夹爪扫掠体表示，让同一个模型适应不同夹爪，包括训练时未见夹爪。它不只是改 GraspNet 排序权重，而是改变候选生成与硬件条件化方式。[项目页](https://graspgenx.github.io/)

**如何用于你。** 如果实际 Nero 夹爪的指长、开合方式或接触几何与训练夹爪不同，这条路线比单纯追更新网络更有针对性。先用实际夹爪 URDF/mesh 和开合配置生成条件，在录制的目标点云上检验候选覆盖与接触适配。

**公开程度与成本。** 有模型、局部点云推理示例及新增夹爪配置工具；推理开放不等于完整训练数据和仿真生成流程已全部发布。当前仓库还包含扩展的生成/评分选项，复现实验需报告具体配置，不应混用论文和后续代码数字。[仓库](https://github.com/NVlabs/GraspGenX)

**限制。** 必须验证 TCP、坐标轴、开合宽度和接触面的实际对应；模型输出仍需原有全身碰撞与工作流预检。不是语言任务偏好模型，也不保证适应重影点云。接入判断：中高，但比自训新检测器现实。

<a id="src-fusion-and-grasp-review-2026--b3-graspmolmocorl-2025"></a>

##### B3. GraspMolmo：CoRL 2025

题名：*GraspMolmo: Generalizable Task-Oriented Grasping via Large-Scale Synthetic Data Generation*。  
资源：[正式会议论文](https://proceedings.mlr.press/v305/deshpande25a.html) · [官方代码、模型和数据入口](https://github.com/abhaybd/GraspMolmo)。

**方法。** 根据 RGB-D 和自然语言任务，选择语义适当的抓取；同一物体用于倒水或其他任务，可需要不同接触部位。[正式论文](https://proceedings.mlr.press/v305/deshpande25a.html)

**最适合你的用法。** 官方推理接口接收外部预测的候选，再返回所选候选索引。因此可以保留自己的生成器，检验“拿去递给人”“抓起来放置”等明确任务下的排序，不必把几何系统整个推倒重来。[代码示例](https://github.com/abhaybd/GraspMolmo)

**限制。** 候选中没有好抓取时，语义选择不能凭空补出来；VLM 的显存、延迟和领域适配需实测。安全约束不能交给语言模型，语义评分不能越过碰撞、可达性和实际双侧接触门槛。接入判断：中高。

**取舍。** 如果“人认为更优”只是夹持稳定，而不涉及用途，这篇优先级低于生成器与接触检查；如果是人机递送，它比另一个普通 AP 更高的检测器更贴题。

<a id="src-fusion-and-grasp-review-2026--b4-cross-view-graspcvpr-2026方向非常贴合但实现尚未公开"></a>

##### B4. Cross-view Grasp：CVPR 2026，方向非常贴合，但实现尚未公开

题名：*A Cross-view Fusion Framework for Robust 6-DoF Grasp Pose Estimation*。  
资源：[论文](https://arxiv.org/abs/2606.06878) · [作者项目页](https://kjzhuautomatic.github.io/Cross-view-Grasp/) · [官方仓库](https://github.com/KJZhuAutomatic/Cross-view-Grasp)。

**方法。** 主、辅视图分别提取特征，利用跨视图关联和抓取局部的柱状整合/注意力作后融合，不要求先完成耗时的全场景重建。[项目页](https://kjzhuautomatic.github.io/Cross-view-Grasp/)

**对你的意义。** 它直接挑战“必须先融合成完整物体才能抓”的前提。可以保留各视图，研究抓取局部证据是否比直接拼接所有点更可靠；这也是新论文需要正面比较的相关工作，而不是把多视图当空白方向。

**关键公开状态。** 核对时仓库只有 `docs/`、README 等项目页面资源，并写明实现将发布；尚不能把它当作有现成模型可迅速跑通的基线。[仓库](https://github.com/KJZhuAutomatic/Cross-view-Grasp)

**可借鉴的轻量原型。** 各视图分别生成抓取 → 用相机位姿变换到基坐标 → 按夹爪对称性聚类 → 回到各原始观测检验接触支持及遮挡。这是决策级融合，不是原论文的特征级后融合，不能称为复现。它仍依赖相对位姿准确；多个视图共同受系统偏差影响时，投票也可能一致地错误。

<a id="src-fusion-and-grasp-review-2026--5-分层诊断比立刻装新网络更值得先做的检查"></a>

#### 5. 分层诊断：比立刻装新网络更值得先做的检查

<a id="src-fusion-and-grasp-review-2026--51-检查完整坐标链而非仅调融合体素"></a>

##### 5.1 检查完整坐标链，而非仅调融合体素

理想的眼在手上链路为：

\[
p_B = T_{BF}(q(t_d))\,T_{FC}\,\pi^{-1}(u,v,d;K)
\]

其中关节状态应对应深度观测时刻，`K`、深度尺度及光学坐标系必须与所用图像对齐方式一致。排查顺序：

1. 实际反馈关节/FK，是否误用了指令目标；法兰与 TCP 是否混淆。
2. 手眼矩阵方向、相机 optical frame、深度对齐后的内参是否一致。
3. 机械臂静止后取帧，检查相机缓存/时间戳；当前代码有 settle，但“先读位姿、后采图”不等于已经做时间同步，也不证明一定有同步误差。
4. 不同距离、入射角下的深度偏差；反光、边缘飞点、mask 泄漏和目标是否移动。
5. 日志中配准到底未启用、低重叠拒绝、形状退化拒绝，还是错误接受。

量级示例：距离旋转误差作用中心约 0.4 m 的点，1° 误差可产生约 7 mm 横向偏差。这里只说明旋转误差可能很重要，不是对当前设备的测量结论。

<a id="src-fusion-and-grasp-review-2026--52-区分背景约束与目标约束"></a>

##### 5.2 区分背景约束与目标约束

- 桌面高度和倾斜对齐，不代表平面内 XY/yaw 都对齐；近似无限平面的 point-to-plane 残差缺少相应约束。
- 有纹理时用 RGB 对应；有桌边、固定标记或非平面结构时，用这些静态锚点帮助约束。
- 目标相对两侧的不同表面不应被强行吸到一起。只在有证据的重叠区精配准，修正量受机器人先验限制，并验证未参与优化的区域。
- 多视图较多时，可在可信重叠边上做位姿图联合优化；不是把所有视图都强制直接对到首帧，也不是无条件加入低质量配准边。
- 本项目保守障碍物联合观测与目标精配准是不同用途。不能因为目标修正成功，就顺便移动或删除碰撞地图中的障碍物。

<a id="src-fusion-and-grasp-review-2026--53-不要把视觉上消层当作正确重建"></a>

##### 5.3 不要把视觉上消层当作正确重建

大体素、强平均、TSDF/surfel 或神经场都可能让重影看起来平滑。正确输入位姿是可靠融合的前提，除非方法明确联合优化位姿且通过验证。反面未观测，不能仅靠拼点自动成为完整物体；补全表面也不能当作实际测量或据此清除未知碰撞空间。

<a id="src-fusion-and-grasp-review-2026--6-时间紧时的最小实验路线"></a>

#### 6. 时间紧时的最小实验路线

<a id="src-fusion-and-grasp-review-2026--第一阶段离线定位不更换线上运行环境"></a>

##### 第一阶段：离线定位，不更换线上运行环境

- 选少量可重复的静态场景，包含纹理/无纹理、细长/近对称目标，保存逐视图 RGB、深度、mask、相机内参、实际关节、相机位姿及时间戳。
- 每个视图用独立纯色，画物体及桌面的剖面，区分真实厚度、背景误差和目标误差；使用同一批保存数据重放。
- 先比较原始外参、现有校正、保守刚体 ICP、small_gicp。若初值捕获范围不足，再选 BUFFER-X；若主要是局部精配准差，再选 Generalized-CVO。不是四种方法同时集成。
- 看共同可见区域的重投影/表面残差、已知物体尺寸误差和错误接受率。不能只最小化所有点到首帧的最近邻距离，因为这样可能奖励表面塌缩。

<a id="src-fusion-and-grasp-review-2026--第二阶段抓取生成与重排拆开比较"></a>

##### 第二阶段：抓取生成与重排拆开比较

| 几何输入 | 生成器 | 排序 | 目的 |
|---|---|---|---|
| 最佳单视图 | 当前生成器 | 原始排序与现有重排分别测试 | 检查融合是否反而损害抓取 |
| 当前融合 | 当前生成器 | 同上 | 复现现状 |
| 改进配准后融合 | 当前生成器 | 同上 | 单独量化几何收益 |
| 同一份改进点云 | EconomicGrasp | 原始排序及共同重排协议 | 单独量化生成器收益 |
| 同一份改进点云 | GraspGen-X | 同上，使用真实夹爪配置 | 量化生成和夹爪适配收益 |
| 同一份安全候选池 | 固定生成器 | 当前重排 vs GraspMolmo | 仅在明确任务偏好时测试语义选择 |

上述各组保留一致的物理安全检查。候选数量、采样时间和完整工作流预检预算应报告；不同模型原始分数并不天然同尺度，旧网络专用阈值应独立校准，不能照搬后宣称公平。

最少报告：候选中有无可行好抓取、被过滤原因、Top-1 真实成功率、滑落/空抓、完整工作流成功率和端到端耗时。语义方法另报告任务部位正确率及任务完成率，不把语言选择正确率冒充物理抓取成功率。真机试验先离线和预检，执行仍需按现有安全流程确认。

<a id="src-fusion-and-grasp-review-2026--7-什么有论文价值什么主要是修系统"></a>

#### 7. 什么有论文价值，什么主要是修系统

校准准确、开启正确的配准、换一个公开抓取器，主要是建立可信系统和强基线，不自动形成独立方法贡献。现阶段最不建议的是同时加入多个新模块，然后只比较最终成功率，无法解释收益来自哪里。

可以进一步研究的问题是：**当不同视图对几何和接触证据不一致时，如何判断哪些观测可信、何时保留独立视图、何时局部融合，以及何时值得再观察，从而提升完整任务成功率？**

需要验证的区别可以是“配准质量约束下的跨视图抓取证据选择”，并与直接点拼接、单视图强生成器、简单跨视图投票和固定观察预算比较。若主张鲁棒性，应在受控外参/深度扰动及真实误差上分别评测，不能只展示一个更平滑的点云。

这是值得探索的研究假设，不是已经证实的新颖性，更不保证一区录用。Cross-view Grasp、BUFFER-X 和主动抓取近期文献已经覆盖部分相关问题，正式立题还需逐项核对区别。

<a id="src-fusion-and-grasp-review-2026--8-建议的阅读与试用顺序"></a>

#### 8. 建议的阅读与试用顺序

1. **先检查自己的数据和排序。** 排除系统偏差，确认好候选在哪一步消失。
2. **先试 small_gicp 做低成本配准对照。** 不够时按误差类型选 BUFFER-X 或 Generalized-CVO。
3. **先读/试 EconomicGrasp 作为近期检测基线；重点读 GraspGen-X。** 若夹爪形态不匹配明显，可提高后者试用优先级。
4. **只有明确用途/递送偏好时，优先试 GraspMolmo。** 不要为普通稳定夹持额外加入大型语义模型。
5. **Cross-view Grasp 先读不等代码。** 用来界定相关工作和设计轻量对照，不把未发布实现排进短期交付依赖。

不建议当前优先完整复现 ActiveNGF、另训一个大网络或重建整套神经场。这些不是眼下“分层 + 候选不合适”最短的验证路径。


</details>

<details>
<summary>whole-grasp：抓取网络文献与期刊创新路线（原记录）</summary>

<a id="src-network-innovation-review-20261101"></a>

### whole-grasp：抓取网络文献与期刊创新路线

原文件：`NETWORK_INNOVATION_REVIEW_20261101.md`。记录日期、结论和证据范围按原文保留。

<a id="src-network-innovation-review-20261101--whole-grasp抓取网络文献与期刊创新路线"></a>


核对日期：2026-11-01。依据本地实现、当前八组实验表，以及作者论文、会议页面和官方代码仓库。本次完成文献和方案核对；下文的新网络是研究设计，尚无训练或效果验证。公开资源状态以本次查询为准。

2026-11-04 补充：原版网络、当前工程与拟改方案的逐层说明见 [讨论说明](../research/GENX_EXECUTION.md#src-genx-nbv-discussion-20261104)。重新核对确认当前 `active_restore_center` 默认启用，因此下文“观察结束后的关节状态影响抓取”的联合优化应理解为未来改变执行协议后的研究设想；默认回中心时，应使用恢复后的实际 q，不能把最后侧视角 q 直接当作抓取初值。

2026-11-05 补充：根据工期限制，实施优先级改为“冻结 GenX + 小型执行评价网络 + NBV/融合闭环”，推理侧采样引导作为第二阶段。本次新增核对 GraRe、Steer2Grasp、V-GPS 等相近工作；不能把普通候选重排或奖励引导视为尚无先例。详见 [短期路线与文献](#src-genx-practical-literature-20261105)。下文全条件生成器训练方案暂作为长期备选。

**判断**

目前值得推进有针对性的网络改进，但不能把“改过网络”当作期刊创新的充分条件。使用现有骨干是正常研究方式；论文需要一个明确问题、针对该问题的新增机制，以及能排除其他解释的实验。单纯把 GraspNet 换成另一个公开模型，或给现有模型增加通用 attention，贡献仍可能不足。

本项目的研究主线确定为：**NBV、跨视角点云融合，以及加入机械臂状态和场景条件的 GraspGen-X 网络改进。** 三者共同服务于有限观察预算下的可执行抓取。网络主方案明确修改 GenX 生成器的条件输入与去噪过程，并让判别器读取相应条件；跨视角模块和 NBV 与它构成闭环。使用预训练 GenX 初始化，新增条件训练与后续微调不等于把 GenX 仅作为固定黑盒。

接触证据、观测可靠性与补全先验可以用于构建这一共享状态。下文的判别器与修正方案保留为可选扩展。MGPC 先作为形状先验和消融因素，其去留由实验决定。

**本地实现揭示的问题**

| 已核对实现 | 对选题的意义 |
| --- | --- |
| `graspnet-baseline/models/graspnet.py`：PointNet++、ApproachNet、CloudCrop、OperationNet、ToleranceNet；主脚本初始化 `input_feature_dim=0` | 当前这一入口向 GraspNet 提供 XYZ，没有给网络明确的视图来源、实测/补全标记或观测可靠性通道 |
| `real_nero_grasp/pointcloud_fusion.py`：voxel/surfel 融合、跨视图支持统计、几何置信度，surfel 分支可返回 confidence | 不能把“增加置信度融合”写成项目原本没有的模块；可研究如何把已有观测信息保留到学习网络中 |
| `real_nero_grasp/active_view_scoring.py`：surface/contact/sweep/occlusion/motion 评分；信息代理注明选视角发生在抓取检测前，接触区使用 PCA 代理 | 可以研究候选抓姿条件的选视角与融合闭环，但“加入接触覆盖”本身已不是本项目缺失能力 |
| `real_nero_grasp/mgpc_completion.py`：以 MGPC 输出替换候选输入；接触、开口、环境和路径检查继续用实测数据 | 系统已经区分候选先验和执行证据；但抓取网络自身还没有显式学习两者的区别 |
| MGPC 配对一张参考 RGB/mask 和参考相机位姿，多视角点云先变换到该参考系 | 当前不能称为“多视角 RGB/点云联合学习网络” |
| `tools/run_graspgenx_worker.py`：向 GenX 传入居中的目标 Nx3，明确指定 `planner="diffusion"` | 当前是目标点云条件候选生成；附近障碍和机器人状态由后续流程检查，而非该调用的显式网络输入 |
| `third_party/GraspGenX/graspgenx/models/discriminator.py`：融合抓姿、物体与夹爪 embedding 后预测分数 | 可在此扩展候选相关的局部接触证据与场景编码分支 |
| `real_nero_grasp/nero_refinement.py`：姿态族、闭合方向等价变换、推进搜索，再做完整路线检查 | 已有修正教师与耗时记录；可研究学习修正，但单纯模仿既有搜索仍需证明方法贡献 |
| `real_nero_grasp/grasp_candidates.py`：手工加权的最终推荐分数 | 新评分网络的收益可能被旧评分掩盖；比较时需要固定或单独消融最终选择策略 |

当前 [group_summary.csv](../artifacts/ablation_20261101/group_summary.csv) 每组只有 2 次。E/F 的保持成功为各 2/2，C/D 为各 0/2；这些只是探索性结果。比如 2/2 的 Wilson 95% 区间下界约为 34%，还不能据此宣布哪条路线更优。

[trials.csv](../artifacts/ablation_20261101/trials.csv) 也记录了软件成功与实际保持不同、规划失败、途中掉落和大幅重定向。它们要求不同监督：接触质量、规划可行性、执行跟踪、持物稳定不能统一当成一个网络分数。闭合区有点、收到夹持反馈，也不等于实物已经提起并保持成功。

**值得优先读的 GraspNet 相关改进**

这些方法属于相近任务的技术路线，不应全部称为当前 GraspNet-baseline 的直接代码分支。

| 工作 | 已有贡献 | 对本项目的用法与资源状态 |
| --- | --- | --- |
| [Graspness / GSNet，ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Wang_Graspness_Discovery_in_Clutters_for_Fast_and_Accurate_Grasp_Detection_ICCV_2021_paper.html) | 学习点级可抓取程度，把候选资源集中到可抓区域 | 作为比旧 GraspNet 更强的经典对照；“预测哪里好抓”本身已有充分先例 |
| [EconomicGrasp，ECCV 2024](https://arxiv.org/abs/2407.08366) | 经济监督选择、交互抓取头和复合评分 | 优先考虑的检测网络底座。[官方仓库](https://github.com/iSEE-Laboratory/EconomicGrasp) 有训练、测试和权重入口；仍需安装稀疏卷积和点云算子 |
| [Generalizing-Grasp，CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Ma_Generalizing_6-DoF_Grasp_Detection_via_Domain_Prior_Knowledge_CVPR_2024_paper.html) | 训练阶段物理约束正则，以及基于接触图的抓姿优化 | 与本项目接触/修正最相关的对照。[代码](https://github.com/mahaoxiang822/Generalizing-Grasp) 基于 GraspNet-baseline；公开接触优化版本注明使用 GT mask。仅加入接触损失不能自动算新贡献 |
| [Cross-view Grasp，CVPR 2026](https://arxiv.org/abs/2606.06878) | 辅助视角、跨视角对比学习、抓取局部圆柱区域中的特征融合 | 对“把多视角融合做到网络里”的直接相关工作。[官方仓库](https://github.com/KJZhuAutomatic/Cross-view-Grasp) 本次仅见项目页面和说明，README 写明实现及资源待发布，不能承诺直接复现 |
| [TARGO / TARGO-Net，IJCV 2026](https://targo-benchmark.github.io/) | 目标补全、目标与场景特征交互，按遮挡程度评测目标抓取 | 对“MGPC + 抓取网络”最关键的相近方法。[代码](https://github.com/TARGO-benchmark/TARGO) 有训练/评测入口及模型资源；它使用 AdaPoinTr，完整迁移需适配场景表示和夹爪 |
| [ZeroGrasp，CVPR 2025](https://arxiv.org/abs/2504.10857) | 联合场景重建与抓姿预测，利用遮挡及物体间空间关系 | 说明“重建与抓取联合学习”已有先例；本次未进一步核实完整训练发布状态 |

首读建议是 EconomicGrasp、Generalizing-Grasp、Cross-view Grasp 和 TARGO-Net：分别解决可训练底座、接触物理先验、跨视角特征融合、补全与场景交互四个问题。

**GraspGen / GraspGen-X 的可改位置**

[GraspGen](https://arxiv.org/abs/2507.13097) 使用扩散生成器和判别器，并提出 on-generator 判别器训练；[官方仓库](https://github.com/NVlabs/GraspGen) 记录为 ICRA 2026。判别器应该面对生成器实际产生的候选分布，这一点对本项目的新评分器也适用。

[GraspGen-X，CVPR 2026](https://graspgenx.github.io/) 进一步把夹爪扫掠体表示加入生成与判别条件，重点研究跨夹爪泛化。[论文](https://arxiv.org/abs/2606.00998) 已评估向新夹爪微调。因此，添加 Nero 配置或普通微调属于适配，不能独立作为主要方法创新。

本地代码和[官方生成器](https://github.com/NVlabs/GraspGenX/blob/main/graspgenx/models/generator.py)、[判别器](https://github.com/NVlabs/GraspGenX/blob/main/graspgenx/models/discriminator.py) 都有 PointNet++ / PointTransformerV3 的相关实现选项。把 PointNet++ 换成 PointTransformer，不宜直接称为新的 GenX 结构贡献。

目前[官方仓库](https://github.com/NVlabs/GraspGenX) 还提供 GraspMoE，即扩散候选与 OBB 启发式候选组合并统一评分；本工程 worker 明确使用 diffusion。两者可以比较，但 GraspMoE 属于已有实现。官方完整训练数据仍列在待发布事项中，不应把从头训练 GenX 当作低成本路线。论文、更新后 checkpoint 和仓库默认 planner 也要区分，实验应固定版本。

本次未核实到一套可直接替换本工程、且专门解决“实测/补全证据区分”的成熟 GenX 衍生模型。这个查询结果不能作为不存在相关工作的证明。

**必须避开的已有贡献**

| 想做的改动 | 已有相近工作 | 需要进一步证明的区别 |
| --- | --- | --- |
| 用补全不确定性给抓姿重新排序 | [Measuring Uncertainty in Shape Completion to Improve Grasp Quality，2025 预印本](https://arxiv.org/abs/2504.16183) | 不能只用整体方差乘一个分数；需检验接触区域证据、实测/推测来源及局部修正的必要性 |
| 在可能形状上规划鲁棒抓取 | [Robust Grasp Planning Over Uncertain Shape Completions，2019](https://arxiv.org/abs/1903.00645) | “补全具有不确定性”不是新发现，应明确改变了哪种表示、学习目标或决策 |
| 基于抓取信息选择下一视角 | [ActiveNGF，NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/4364fef031fdf7bfd9d1c9c56b287084-Abstract-Conference.html) | 抓取相关 NBV 已有先例，不能只改名为接触 NBV |
| 校准抓取分布并用信息增益选视角 | [ActiveGrasp，CVPR 2026](https://arxiv.org/abs/2511.12795) | 校准置信度、SE(3) 多模态分布和信息增益也已有研究；如做主动扩展，必须针对相近任务比较 |

以下方案只是一条需要验证的研究假设。上述工作仍需在定题时逐节对照，不能据本报告声称“首次”。

**优先方案：状态和场景条件 GenX，与 NBV、跨视角融合构成闭环**

目标是用更少的有效观察，使融合表示获得抓取所需的接触和接近区域证据。应分别回答“接下来应该观察哪里”“不同视角的信息怎样保留与交互”“什么时候已有足够信息执行抓取”。

建议研究结构：每个视角单独编码点云和相机位姿，再用带观测来源与可靠性信息的融合网络产生共享表示。将融合表示、附近障碍编码及机械臂状态编码引入 GenX 的扩散去噪网络和判别器。共享表示与当前候选抓姿还用于估计下一视角的价值及停止条件。初期固定部分预训练编码器用于稳定训练，随后按消融结果微调去噪器和判别器。

当前工程的 GenX 调用以居中的目标点云生成候选，桌面和后续规划在网络外检查。不能因此笼统声称官方 GenX 系统完全不处理场景：官方 scene demo 已有场景碰撞过滤，end2end 也有运动规划。需要比较的是“生成后过滤/规划”与“生成时显式条件化”。夹爪扫掠体描述手指闭合运动，不等于输入整条机械臂的实时关节配置。

拟建模的条件分布为：

```text
p(grasp | fused_target, observed_scene, view_evidence,
          current_arm_configuration, target_pose_in_base, gripper)
```

状态编码建议包括当前关节角的周期表示、关节限位余量，以及 FK 得到的末端/连杆几何；初版面向静止采集，不必为了增加输入而加入无用状态量。场景编码应保留局部空间信息并区分目标、桌面与障碍。各条件通过条件适配层或候选抓姿相关的 attention 进入去噪步骤，改变生成分布；简单向量拼接是需要比较的基础版本。判别器可分别学习抓取质量、局部碰撞与条件可执行性。

所有空间条件必须可相互定位：若目标点云被去中心化，还需保留其相对机器人基座的位姿，或者把机器人连杆与场景统一变换到目标坐标系。否则相同居中形状与相同关节角可能对应不同的实际可达性，网络缺少确定答案所需的信息。

训练的关键不是多加几个输入，而是提供会随输入变化的监督。同一场景应从多个可行起始关节状态测试候选；同一物体应改变附近障碍分布。由实际机器人模型与规划器生成接近、闭合和任务所需抬升/搬运阶段的结果与代价。规划超时、预算用尽与确认的几何冲突应分开记录，不能把搜索失败当成不可达真值。

已有物体抓取数据可提供形状与夹持质量先验，GraspNet-1Billion 的标注本身不提供 Nero 从任意起始关节状态到候选抓姿的完整路线结果；这一部分需要另外构造。若所有训练样本都保持同一关节初值，模型可能忽略状态条件。判别器还应覆盖新生成器实际产生的候选，避免只在教师候选上训练后遇到分布偏移。

三个模块的关键联系是：腕部相机 NBV 会同时改变观测和机械臂关节状态。下一视角应权衡信息收益、观察运动代价，以及观察结束时新状态下的后续抓取可执行性。对未来观察的判断只能使用当前信息及预测，不能在测试时读取尚未获取的真实深度。这个联系提供了统一研究假设，但并不直接证明新颖性或效果。

相关工作还应增加 [SE(3)-DiffusionFields](https://arxiv.org/abs/2209.03855)、[SceneDiffuser](https://arxiv.org/abs/2301.06015) 及 [Grounding Generative Policies in Physics，2026 预印本](https://arxiv.org/abs/2606.24208)：它们分别涉及抓取与运动联合优化、场景条件扩散、可达性与碰撞约束下的扩散引导。需明确本方案相对“已生成候选的规划筛选”和“推理时优化引导”的区别，不能以“首次考虑机器人状态或场景”表述贡献。

这不是把一个新特征张量直接传给已有权重就能完成。适配接口要匹配原模型维度与特征分布，并有相应监督；扩散采样、候选选择及官方 AP 也不能假定全部可微。NBV 可先使用可解释的目标函数，再考虑通过额外视角带来的质量改善构造学习监督。

本地已有 PCA 接触覆盖和 surfel 可靠性，因此具体研究假设应放在：候选相关的观测证据怎样影响跨视角信息融合，以及同一表示怎样反馈下一次观察。其有效性和新颖性仍需与 ActiveNGF、ActiveGrasp、Cross-view Grasp 等明确比较；“NBV + 融合 + GenX”这个模块组合本身不足以证明贡献。

先固定原版 GenX，验证 NBV 与融合的四组消融：

| 组别 | 视角选择 | 跨视角处理 |
| --- | --- | --- |
| A | 固定策略 | 当前几何融合 |
| B | 新 NBV | 当前几何融合 |
| C | 固定策略 | 新融合网络 |
| D | 新 NBV | 新融合网络 |

比较 B/A 观察 NBV 的作用，C/A 观察融合的作用，D 与其余三组比较整体收益及交互作用。再把 GenX 原版/条件版作为第三个因素，形成八组实验，验证网络改变与感知模块的交互。这与现有“生成器 × 多视角 × MGPC”的八组实验是不同的设计。运行时间包括相机移动、采集、融合、网络和规划；不能只比较网络前向耗时。

网络比较至少包括：原 GenX 加场景碰撞和关节状态驱动的规划筛选、相同数据普通微调、简单拼接状态/场景条件、所提条件化结构。基线应同样有机会在后处理中使用场景和状态，防止把额外信息优势误写成结构优势。普通 AP 不能评价起始关节配置带来的路径差异，应另报等预算规划通过率、路径/时间代价、观察次数及实际保持成功。

**GraspNet-1Billion、训练、AP 与强基线的含义**

GraspNet-1Billion 是公开数据集与评价基准，GraspNet-baseline 是一种抓取网络，GraspGen-X、GSNet、EconomicGrasp 是其他抓取方法。选择同一数据集不要求选择同名网络。[数据集官方说明](https://graspnet.net/)

“在数据集上训练”指用训练划分中的观测、相机位姿和相应监督学习参数。对本方案，可以训练新增跨视角模块与适配接口，不必把整个 GenX 从头训练。NBV 的动作价值监督需要额外设计，不能只凭有多视角数据就认为策略训练已解决。

“AP 评测”指模型输出带排序的抓姿，官方评价器在物体模型上检查几何碰撞与力闭合条件，对不同 Top-k 和摩擦条件下的精度汇总。它是离线抓姿质量评价，并非 Nero 实物保持成功率。[官方评测定义](https://graspnet.net/evaluation.html)

官方划分包括训练集和 Seen / Similar / Novel 测试集，用于区分对已见、相似未见及新物体的泛化。多视角方法需要另行明确可用视图数、初始观察和选择规则；不能把获取额外测试视角后的 AP 直接混同于标准单视角结果。采用官方 AP 的质量判定也不等于已经采用相同输入协议。

NBV 在录制数据上可以比较选择已有视角后的结果，但不能证明 Nero 能以同样代价到达这些位置。训练、标签构建可用额外视角；测试策略只能看到已经获得的观测。真实的可达性、观察移动时间与完整任务收益仍需仿真或真机补充。

GSNet、EconomicGrasp 是额外对比方法，用来检查效果是否只超过早期 GraspNet。可以先使用公开权重评测，不意味着必须全部从头训练或全部接入真机。对 NBV 和融合的主要消融应优先固定抓取骨干，而非同时更换多个模块。标准夹爪 AP 与 Nero 特定夹爪实验也应分别报告。

**可选扩展：改 GenX 判别器和局部修正头**

核心问题：同一抓姿在补全几何上看起来合理，但左右夹指实际接触、附近障碍和当前观测的证据强度可能不同。全局物体 embedding 加一个质量分数，是否足以表达这些差异？

建议先冻结扩散生成器，搭建候选相关的可训练分支：

```mermaid
flowchart LR
    G[GenX 候选抓姿] --> C[在候选夹爪坐标系裁剪局部区域]
    M[实测目标与视图来源] --> C
    P[MGPC 补全几何] --> C
    S[实测桌面与附近障碍] --> C
    C --> E[分别编码实测接触、补全形状、环境]
    E --> F[候选相关的证据融合]
    F --> Q[左右接触支持与候选评分]
    F --> R[有界位姿及推进修正]
    Q --> V[现有完整几何与路线检查]
    R --> V
```

输入需要保留：实测/补全来源、多视角支持、观测残差或可靠性、相对夹指/接近扫掠体的位置。来源标记不是几何真假标签：单视角实测也可能有噪声，补全也可能正确。

结构上的重点是**候选坐标系下的左右接触证据**，以及它与补全先验的交互。补全分支提供形状假设，实测分支提供接触支持；环境分支估计局部冲突。可使用小型 PointNet 或局部 attention 编码，模块选择服从消融结果，不预设越复杂越好。

第一阶段只训练接触支持和评分，第二阶段才加入残差修正。修正可以先限制在现有搜索验证过的推进、横向居中和姿态族范围，输出多个小修正候选，以现有完整检查筛选。单个确定性回归容易把多种有效抓法平均成无效姿态，宜与离散修正族或多假设预测比较。

若需要预测完整路线可行性，还必须提供当前关节状态、持物目标和相关障碍信息；仅靠目标局部点云无法确定全臂 IK 与后续搬运路线。建议第一版先学习局部接触与修正，完整规划仍调用既有流程。

拟训练目标可分为接触支持损失、候选排序损失和有界修正损失。实际保持成功只能由相应实物结果监督，不能由几何门限“通过”替代。训练时直接调用现有过滤器不会自动得到可微物理损失；若使用 SDF/占据场代理，需要单独实现并检验其误差。

这条路线的贡献需要通过实验落在：在相同生成和规划预算下，更有效地利用观测证据，改善未见物体上的可执行候选选择或修正，并减少无效几何搜索。普通 MLP 重排、蒸馏手工规则或微调 GenX 都应作为对照，而非默认算作方法创新。

评分无法补救候选池中根本不存在的抓法。应先测候选池的可行抓姿覆盖：如果原始候选已有可行抓法却没选中，优先改评分；如果只有局部修正后可行，研究修正；如果两者都没有，再考虑改生成器条件、采样或候选表示。

**可选抓取底座：在 EconomicGrasp 上改观测与补全特征交互**

如果希望论文的核心是抓取感知网络，可使用两条分支：实测点云及观测信息分支、补全几何分支，在抓取局部邻域进行融合，联合预测 graspness、方向/宽度/深度及接触支持。

与当前工程相比，这会让观测来源进入网络，并让监督直接作用于抓姿预测。应在 GraspNet-1Billion 的标准划分上建立强基线，再补充目标遮挡和 Nero 真机实验。

这条路线与 Cross-view Grasp、TARGO-Net 更接近，创新边界也更窄。必须比较直接拼点、直接拼特征、通用 cross-attention 和显式证据融合。仅有两分支加 attention 的结构图还不够。其训练标签、数据加载、点特征传播和 checkpoint 兼容都需要实际工作，不能只修改 `input_feature_dim` 就沿用原权重获得新增能力。

**MGPC 暂不作为第一处大改的原因**

[MGPC 论文](https://arxiv.org/abs/2601.03660) 的目标是多模态几何补全；本地 `models/MGPC.py` 的训练损失对多个分辨率使用几何距离。[官方仓库](https://github.com/L-J-Yuan/MGPC) 本次仍注明先公开测试代码和数据，训练代码与训练数据待发布。模型源码内有 `get_loss`，并不等于完整训练配方已公开。

如果后续主攻补全，应考虑可见表面保持、与深度射线一致性、接触区域几何监督及可靠性估计，并验证这些目标确实改善抓取。仅降低整体 Chamfer Distance，无法直接证明左右接触和持物稳定改善。初版更适合冻结 MGPC，使网络贡献和数据需求可控；MGPC 也应允许通过实验被移除，不必强行成为最终方法的必选模块。

**数据与评测应先解决什么**

1. 导出已有候选、修正前后位姿、原始分数、实测点云、逐项拒绝原因和耗时，先测生成、选择、修正各自的瓶颈。当前 16 次实机记录适合做失败分类，不能承担具有泛化能力的几何网络训练。
2. 用多物体 CAD/仿真生成部分观测、遮挡、传感噪声和轻微外参扰动，并使用实际 Nero 夹爪生成相应接触/碰撞监督。GraspNet 自带夹爪标注不能未经适配直接视为 Nero 真值。
3. 保留独立视图检查补全表面，保留几何教师和规划器用于弱监督。教师通过只说明满足该教师条件；规划超时或预算用尽应单列，不能直接标成物理不可达。未执行候选没有真实抓取成败标签。
4. 按物体实例、场景及采集会话划分训练/验证/测试；同一物体或同一帧的不同视图、不同采样不能泄漏到不同集合。
5. 最小消融包括：原 GenX+现有流程、普通微调、仅几何统计的 MLP、仅实测分支、无来源标记、无接触辅助监督、无修正头、完整方法，以及无 MGPC 的完整方法。检测路线另加 EconomicGrasp，并视复现可用性加入 TARGO-Net 和跨视角方法。
6. 离线比较使用相同实测输入、相同可用视图、多个种子及相同候选/规划预算。方法间除等候选数外，还要报告等总时间预算结果。真机采用成对布置、随机化方法顺序；单/多视角比较计入观察运动和融合时间。
7. 指标包括实物提起及预先约定时长的保持成功、掉落率、可执行候选比例、修正救回率、搜索耗时和总周期。标准检测网络另报 AP；评分器报排序效果及校准误差。AP、规划通过和保持成功应分开解释。
8. 180° 变化要结合夹爪对称性与真实运动检查：对称抓姿不一定代表接触错误；机器人关节绕行、线缆和完整 CAD 又可能不对称。不要仅用旋转矩阵角差作为“不合理抓法”的标签。

实验样本量需要根据探索阶段的差异和方差确定，不能给所有方法规定一个任意次数就保证统计充分。真机应覆盖未参与训练的多个物体实例、形状与遮挡条件，并给出置信区间。

**建议的实施顺序**

先建立当前 NBV、融合与原 GenX 的基准，构造包含不同关节初值和场景障碍的条件训练样本。由预训练权重初始化，增加场景和状态条件分支并训练，验证条件是否真正改变生成结果；再结合跨视角融合和 NBV 进行完整闭环消融。公共数据上的离线抓姿评测和真实观察运动实验分别提供质量与任务代价证据。

主线建议表述为“机器人状态与场景条件驱动的主动多视角抓取生成”。它是一项结合现有工程可以开展验证的选题；能否形成期刊贡献，取决于条件化结构、监督设计及感知闭环相对已有方法的明确差异，以及跨物体、跨起始配置的实验结果。


</details>

<details>
<summary>时间受限下的 GenX 改进：文献与可执行研究路线（原记录）</summary>

<a id="src-genx-practical-literature-20261105"></a>

### 时间受限下的 GenX 改进：文献与可执行研究路线

原文件：`GENX_PRACTICAL_LITERATURE_20261105.md`。记录日期、结论和证据范围按原文保留。

<a id="src-genx-practical-literature-20261105--时间受限下的-genx-改进文献与可执行研究路线"></a>


日期：2026-11-05。本次核对官方公开页面、论文全文及本地代码；没有下载新模型、复现外部方法、训练网络或执行机械臂。以下工作量为本工程适配判断，效果与新颖性仍需实验验证。

**建议先落在什么问题上**

在目前的时间限制下，优先做“冻结 GenX + 离线规划监督的小型执行评价网络 + 观测证据驱动的 NBV/跨视角融合”。先验证它能否在相同规划预算下减少无效搜索，再决定是否把评价网络用于扩散后段采样引导。

这会收缩之前“加入新条件后训练整个条件生成器”的方案。大模型预训练数据和新条件标签并不现成，不能把新增场景/状态编码器及生成器微调描述成短时间内的常规接入。该方案不要求放弃神经网络：可以扩展评分头或增加独立小网络，但论文需要准确称为执行评价网络或推理时采样方法。

**先纠正训练代码与数据的区别**

截至本次核对，[官方主分支的 train_xgrasp.py](https://github.com/NVlabs/GraspGenX/blob/main/scripts/train_xgrasp.py) 可见训练循环、生成器/判别器选择、优化器和数据加载；本地 `third_party/GraspGenX/scripts/train_xgrasp.py` 也存在。生成器有 `forward_train`，判别器有监督损失。

但[官方 README](https://github.com/NVlabs/GraspGenX) 仍把完整训练数据发布列为待办。源码中存在训练入口，不等于本机能直接复现完整训练，更不等于已经有“融合观测 + Nero 起始关节状态 + 障碍布局 + 完整抓取路线”的训练数据。本次未验证该训练脚本可以在现有环境运行。

**与本任务直接相关的论文**

| 论文与状态 | 方法与已核对的资源 | 对本工程的作用与限制 |
| --- | --- | --- |
| [V-GPS: Steering Your Generalists，CoRL 2024](https://arxiv.org/abs/2410.13816) | 冻结原策略，用独立离线 RL 价值函数重排动作；[代码](https://github.com/nakamotoo/V-GPS) 含 Cal-QL 训练与部署入口 | 证明不改大模型也能用价值评价改善部署。原任务是通用操作动作，公开权重不是 Nero 抓姿价值函数，不能直接移植即用；也不必照搬其整套多步 RL |
| [GraRe: Grasp Candidate Re-Ranking for Frozen 6-DoF Grasp Detectors，2026 预印本，v3 更新于 10-03](https://arxiv.org/abs/2608.00946) | 冻结抓取器，以候选属性、局部几何和物体上下文训练重排网络；[官方代码](https://github.com/Minakanmi-Yuki/grare) 有数据准备、训练、模型资源入口 | 最接近低成本新增评分网络。需与其比较，不能把“冻结抓取器 + 小网络重排”本身当作新贡献。当前发布支持的检测器列表未包含本工程 GenX/Nero，仍需适配与独立监督 |
| [Steer2Grasp，2026-09-27 预印本](https://arxiv.org/abs/2609.33546) | 冻结扩散先验，通过可达性与碰撞奖励做中间粒子重加权/重采样，并做末段局部修正，不要求奖励可微 | 与用户提出的部署侧条件生成非常接近。论文单臂验证使用 GraspGen，双臂使用 DAGDiff；不能当作 GenX 即插即用实现。本次未核实到可用官方算法仓库，项目页访问失败，复现成本仍不确定 |
| [Grounding Generative Policies in Physics，2026-06-23 预印本](https://arxiv.org/abs/2606.24208) | 推理时用约束优化引导冻结扩散；附录有离线 IK 标签训练的小型可微运动学代理 | 支持“离线求解器生成标签、小网络近似、推理侧使用”的设计。但原模型主要近似可达集合距离，不能等同于当前 q 和障碍下完整路线可行性。完整非线性优化、可微约束适配成本较高 |
| [Grasp Diffusion Network，2024 预印本](https://arxiv.org/abs/2412.08398) | 在抓姿扩散推理时使用碰撞代价引导 | 说明“加入碰撞梯度”已有先例。迁移需要正确的位姿参数化、几何代价与梯度，不是任意 Q 网络输出都能直接作为有效引导 |
| [First Plan Then Evaluate，2025 首发、2026 修订预印本](https://arxiv.org/abs/2509.07162) | 对一组抓取目标求规划，再对规划末端实际配置评价与选择 | 是“原生成器 + 较强完整规划/评价”的重要对照。原方法涉及多指抓取，不能直接照搬成功率；它说明应与强后处理流程比较，而非只比较原始网络最高分 |

本报告只采用作者论文、作者项目页及官方代码作为方法依据。预印本未据此认定正式会议接收。已有代码不等于已在本机复现，论文中的效果也不是本项目可承诺的效果。

**三条路线的取舍**

| 路线 | GenX 本身是否训练 | 工作量判断 | 当前建议 |
| --- | --- | --- | --- |
| 独立小网络预测执行可行性/代价，或扩展冻结判别器的条件评分头 | 原生成器不训练，新增网络训练 | 相对低，主要成本在离线标签和验证 | 第一阶段 |
| 小网络/解析代价在扩散过程中重加权、重采样 | 主干参数冻结，需修改采样代码 | 中，需验证中间抓姿分布和采样器语义 | 第一阶段有效后再做 |
| 新条件生成器微调、LoRA、离线 actor-critic 或多步 RL | 需要相应训练与数据适配 | 较高，低参数量也不能免除条件数据、损失与模型适配 | 暂不作为时间紧的主方案 |

普通候选评分不会改变候选池；扩散中引导会改变输出采样分布，但不是主干权重或网络结构重训。若使用新增评分头，可以准确表述为网络扩展。不要将三者统一写成“重训了 GenX”。

**第一阶段：小型执行评价网络**

输入状态 s 包括：融合实测目标与环境、目标相对基座的位置、当前关节配置 q、观测来源/支持/可靠性指标，以及固定任务配置；动作 g 是 GenX 的候选抓姿，可加现有有限修正集合里的变体。

先使用两类可解释输入：

1. 候选、机器人状态与空间关系：抓姿位置/方向、GenX 原分数、q 的周期编码、关节限位余量、目标基座位置。可以复用冻结物体编码特征，初期不必新训练大型点云骨干。
2. 候选相关几何与观测证据：夹指/接近区域的局部点云或统计、多视角支持、配准残差、实测与补全来源。局部点云分支可用小 PointNet；“只有统计量的 MLP”是必须保留的低成本对照。

先训练两个输出：

```text
C_phi(s, g) -> p_plan, estimated_motion_cost
```

`p_plan` 表示指定求解器、超时和任务配置下通过完整规划的概率；代价可选择关节行程或成功路线的执行时间。路线通过不代表真实夹持成功，因此保留 GenX 原质量分数、实测接触证据，真实保持成功另外验证。代价回归只在有效标签上使用，失败/超时不应伪装成一条有准确路径代价的成功路线。

新增评分头可以读取冻结判别器的物体/候选特征，再融合场景与状态；初版独立网络更容易调试。以上是本项目的设计建议，不是某篇论文现成的 Nero 实现。

**离线 rollout 与 Q 学习的区别**

若动作是“选定抓姿，调用固定的接近—闭合—抬升流程”，该动作可视为一个完整宏动作。离线执行规划/仿真后得到完整结果，直接回归经验收益或分类规划通过即可，不强制需要 Bellman 自举、多步 actor-critic 或训练新的扩散策略。

如果数据只有规划器回放，可以训练规划可行性/代价代理；不能把它叫真实物理成功率。若有接触仿真及保持结果，可以增加相应标签，但仿真到实物的偏差仍需独立评测。若要学习“先看哪一眼、再选哪次抓取”的长期 Q，则需要带观察转移的序列数据，工作量明显增加。

关节状态 q 与价值函数 Q 是不同概念。用 C_phi 命名第一版评价器，可避免将监督分类、回归与多步强化学习混淆。用户提出的离线 rollout 是可行的数据来源；紧张时间下优先改变训练方式，而非直接上复杂 Q-learning。

**离线数据怎样得到**

复用本地候选生成、CAD/接触检查和完整规划入口。多物体、多布局存一批场景；每个场景缓存 GenX 候选，对若干有效起始 q 离线检查。标签保存规划配置、通过阶段、失败原因、是否超时、代价和计算耗时。

不要仅训练“最终被选中”的候选；需要包含成功、明确几何冲突、规划预算耗尽及被修正救回的候选。当前少量香蕉试验可以做管线调试，不能据此证明跨物体泛化。训练与测试按物体实例/场景分组，不能把同场景的不同候选随机拆到两边。

起始 q 既要变化也要在相应场景下有效。场景只含局部环境时，模型只能声称在现有几何建模范围内近似规划器结果。完整路线标签需要固定抬升/持物目标；若这些目标变化，则相应目标必须成为输入。

第一批先抽约 100 个候选检查标注时间、成功比例和失败分布；这个数量只用于估算，不是训练充分性的要求。再根据实测耗时决定数据规模，例如 30 个场景 × 3 个起始配置 × 64 个候选为 5,760 个候选标签。这个规模是试点预算示例，不保证充分，也不保证在某台机器上几小时完成。

部署时评价器先安排候选的完整检查顺序，避免错误低分直接永久删除可能唯一可行的候选；保留回退候选或少量探索名额。比较关键指标是“有限时间内找到可行方案的比例及耗时”，而不是只报告评价器训练准确率。

**第二阶段：如果仍希望改变生成过程**

仅在第一阶段的小评价器具备跨场景有效性、并发现原候选覆盖不足或搜索预算分配不佳时，考虑修改本地 `generator.py` 的采样循环。它已有独立去噪步骤和 scheduler 返回的 `pred_original_sample`。

一种可测试的实现是：在后半段少数时刻，将中间状态解码为预计的干净抓姿 g_hat0，用评价器/解析几何奖励重加权或重采样候选，再继续原去噪。早期噪声大的 g_t 不能直接当作物理抓姿评估。位置和旋转使用不同 scheduler 时应一致重采样整组状态、条件及所需历史，不应只改输出分数。

这属于受 Steer2Grasp 启发的本地适配，不能直接写成新颖算法或完整复现。评价器训练于最终候选，应用到中间 g_hat0 可能存在分布偏移；需保存中间预测并检查或补充标签。无梯度重采样可避免把非可微 CAD/IK/规划器强行改成可微模型，但仍会增加评估成本，并可能损失候选多样性。

当前 `forward_inference` 有 `torch.no_grad()`，服务器还有 `torch.inference_mode()`。冻结参数与禁止输入梯度不是同一回事。如果改走梯度引导，要显式处理这些边界、位姿旋转梯度和代理误差；不能简单在现有接口之后调用 backward。因此时间紧时更适合先做终端评价/无梯度原型。

**NBV、融合与论文区别怎样保留**

普通重排、执行奖励引导和多视角拼接都已有工作，尤其 Steer2Grasp 真机使用两视角融合环境几何；因此“多视角 + 奖励引导”也不能直接称为区别。

值得试验的更具体问题是：区分“观测证据不足”和“现有证据下运动代价高”，分别决定再观察还是换候选。低执行分并不自动说明值得 NBV；一个明确不可达抓姿，多拍一次未必会改善。融合模块保留来源、跨视图支持与配准可靠性，NBV 重点补充可能改变候选判断的接触/接近区域证据，并计入观察运动代价。

这是一项需通过实验支撑的主动决策假设，不能自动认定为三个创新点。观测支持指标也不是校准后的几何真值，点云中没点不等于自由空间。已有 PCA 接触覆盖与 surfel 融合需要作为当前基线，不能换名字当新增模块。

本工程默认观察后回中心，第一阶段继续使用实际抓取前 q，不加入“从最后视角直接抓取”的协议变更。训练标签可以在离线合法 q 上扩充，真机不同初始中心 q 的验证则需独立设计。

**用最小实验决定是否继续**

1. 固定同一批候选和同一完整检查器，比较 GenX 原排序、当前手工排序、简单几何/关节代价排序、小评价网络。报告同样 Top-K/同样时间预算下的规划覆盖，明确监督学习相对直接调用已有检查器节省了什么。
2. 若排序没有可测收益，先保留强解析方法，把研究重心放在 NBV 与融合；不能因为做了网络就继续堆复杂度。若收益仅来自训练过的物体或场景，先处理数据划分与泛化问题。
3. 第一阶段有效后，才比较“终端重排”“多采样后筛选”“扩散中引导”。相同候选数之外，还要等总时间预算比较；计入评分、特征构建、引导和规划成本。
4. NBV 比较固定/现有代理/新策略，融合比较当前 voxel/surfel 与新增机制。公共 AP 补充抓姿质量，真机验证提起与保持；规划通过、仿真保持和实物成功分别报告。

工程顺序建议为：已有数据盘点与约 100 候选标注计时 → 缓存数据与轻量基线 → 小评价网络的分组验证 → NBV/融合闭环 → 有必要时才改采样器。若用 2–4 周作为原型预算，前两周优先拿到可归因的离线比较，后续用于闭环与真机；这是排期建议，数据质量和现有管线故障会改变工期，不是完成论文的保证。

**与老师讨论可用的表述**

> 考虑公开训练数据和工期，我准备冻结 GenX 的抓取先验，用现有规划器离线构造监督，只训练一个较小的状态、场景条件执行评价网络。先检验其能否减少完整规划搜索；再根据结果选择是否用于扩散后段采样。NBV 和跨视角融合保留，重点利用观测证据区分“值得再看”的候选和“应换抓法”的候选。研究会与冻结抓取器重排、推理奖励引导及强规划后处理比较，先验证实际增益再确定创新贡献。


</details>
