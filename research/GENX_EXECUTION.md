# GraspGenX 生成、候选适配与网络改进

整理日期：2026-11-21。[文档导航](../docs/README.md)。

统一说明原网络、auto接触推进、Nero姿态修正、候选选择、耗时与网络改进讨论。训练数据字段单独在[GenX训练数据协议](GENX_TRAINING_DATA.md)。11月21日table-only原生抓姿对照与普通修正/训练采集是不同协议，不能混用结果。旧改网和推理建议保留原日期，不表示Adapter已经训练。

**目标点云位置修正：** 新采集 schema 3 的 `object_points.npy` 保留物体中心位置，直接保存于 base_link，与环境及抓姿同系。模型实际消耗的点集先恢复中心再变换保存；GenX 内部中心化推理保持原流程，仍为五文件，旧数据按旧版本解释。见[当前点云坐标约定](GENX_TRAINING_DATA.md#当前目标点云保留场景中心位置schema-3)。

## 阅读顺序与原记录

| 内容 | 原文件 |
| --- | --- |
| [T04：GenX 结构、执行适配与改进研究](#src-genx-execution) | `research/GENX_EXECUTION.md` |
| [当前GraspGenX生成、接触推进与Nero姿态修正](#src-genx-current-pipeline-20261117) | `research/GENX_CURRENT_PIPELINE_20261117.md` |
| [GenX 跨电脑分析资料：现象、基础概念、代码与数据原路径](#src-genx-analysis-handoff-20261111) | `GENX_ANALYSIS_HANDOFF_20261111.md` |
| [候选修正耗时与“先训练修正网络”建议核查](#src-grasp-refinement-latency-review-20261109) | `research/GRASP_REFINEMENT_LATENCY_REVIEW_20261109.md` |
| [GenX 推理侧到底改哪里，以及 AnyGrasp 是否适合作为底座](#src-genx-inference-anygrasp-20261108) | `research/GENX_INFERENCE_ANYGRASP_20261108.md` |
| [和老师讨论用：GenX 改网、NBV 与跨视角点云融合的逻辑](#src-genx-nbv-discussion-20261104) | `GENX_NBV_DISCUSSION_20261104.md` |

## 主要记录

<a id="src-genx-execution"></a>

### T04：GenX 结构、执行适配与改进研究

原文件：`research/GENX_EXECUTION.md`。记录日期、结论和证据范围按原文保留。

<a id="src-genx-execution--t04genx-结构执行适配与改进研究"></a>


更新时间：2026-11-21。[返回总入口](../RESEARCH_STATUS.md)。

**2026-11-21 训练数据字段补充：** 核对后复用既有模型/位姿表示/Scheduler 配置，补充接触几何数值、实际预抓 TCP/IK 法兰矩阵、教师求解实际 q_start 引用和明确失败分类。保存所有实际通过的修正记录，按冻结方案绑定上下文；五文件、点云/桌高/变换和原规划控制保持原方案。234 项测试及 49 subtests 通过，旧 4 组场景只读兼容；未执行真机。普通 GenX 自动采集，table-only 继续排除。见[字段及状态对应说明](GENX_TRAINING_DATA.md#src-genx-compact-collection-20261118--四项字段核对与补充2026-11-21)。

**2026-11-21 原生抓姿对照：** 新增 `--graspgenx-table-only`，在原始候选上只做桌面筛选、按 GenX 原分数检查固定抓姿路线，找到第一条即停止。跳过接触质量/width filter、自动推进、居中、姿态族与预抓/抬升回退，不以人工推荐分排序；执行前核对与原始 GenX 接触矩阵一致。完整 IK/限位/碰撞和运行时保护保留。普通日志标记 `adapter_training_eligible=false`，该模式排除自动 Adapter 场景与标签采集；普通 GenX 采集流程保持默认行为。真实抓取效果待实测，启动命令见 [测试命令](../HRI_TEST_COMMANDS.md#genx-原始抓姿仅桌面筛选对照2026-11-21)。

离线验收：226 项测试及 49 subtests 通过（其中新增模式 17 项），覆盖完整编排中的接触筛选跳过、碰撞拒绝、固定路线缓存要求、禁止后续修正及训练采集排除。文档命令通过参数解析验证。11 月 18 日四轮各 40 条返回候选，回放后桌面合格分别为 2/2/4/6，接触位姿矩阵一致；未回放 IK/完整路径、未运行真机。见[离线核验记录](../artifacts/genx_table_only_validation_20261121.json)。

<a id="src-genx-execution--当前生成与局部修正机制核对2026-11-17"></a>

#### 当前生成与局部修正机制核对（2026-11-17）

按用户先讨论再执行的要求，只读还原当前GraspGenX与两层后处理：auto保持原朝向做0～15mm实测接触/CAD推进搜索；原生候选均无所需完整路线时，Nero才枚举调平/30°/15°/竖直及翻转姿态族、重检几何/IK/路线。这不是新修正网络或梯度优化，修正版未重新经判别器评分；最终使用合格候选的手工推荐分。最新轮2853点输入、40网络候选、2原生桌面合格/38修正素材，修正7条路线得到1个通过（tilt15/14mm，15.501s），未在本轮验证实物成功。详见[完整机制与记录](#src-genx-current-pipeline-20261117)。未改算法/参数或操作硬件，后续研究路线仍待讨论。

**2026-11-18 实施更新：** 用户提出后续冻结预训练 GraspGenX、用 FiLM-ResMLP Adapter 分阶段学习噪声残差与执行约束，本轮明确授权仅修改数据保存。按后续要求，GenX 抓取默认自动附带保存五文件，无需增加命令参数；原有完整日志保留，compact 仅作为可选留存方式。保存全部筛选前原候选／修正来源、真实 q 时刻、状态区分，并提供离线核验／实物补标。桌面检查未取消，明确失败证据与通用规划失败的未知归因分开。230 项离线测试通过，合成示例 382,311 字节；未训练网络、未做 CUDA 全链路联测、未启动机械臂。详见[采集协议、修改文件及命令](GENX_TRAINING_DATA.md#src-genx-compact-collection-20261118)。下文较早的路线建议仍是历史讨论，不表示已经实现。

<a id="src-genx-execution--目标与当前阶段"></a>

#### 目标与当前阶段

在融合观测、场景和当前机械臂状态下，更高效地找到可执行抓姿。原 GenX 推理及 Nero 候选适配已有；新增执行评价器、采样引导与全条件生成器均未在本次研究会话实现或验证。

**当前工作范围（用户11月11日明确）：先整理现象、扩散/GenX基础、源码及数据位置，供换电脑继续分析，不预选修正网络、评分器、推理引导或训练路线。** 用户希望把执行要求更早融入GenX，改善输出并减少后处理搜索。新资料入口：[跨电脑分析说明](#src-genx-analysis-handoff-20261111)、[原数据绝对路径索引](../GENX_DATA_PATH_INDEX_20261111.csv)。没有搬运数据或新建资料文件夹。

此前“先试小型执行评价网络、必要时再改扩散采样”的内容作为历史建议保留，尚未经用户选定，不覆盖当前先理解结构和整理事实的要求。下面最小试点及旧开场模板也按这一边界阅读。

**2026-11-08 补充：** 用户进一步询问推理侧具体改法及 AnyGrasp 是否适合作为底座。见 [逐处代码入口、三类改法与 AnyGrasp 核查](#src-genx-inference-anygrasp-20261108)。GenX 训练入口存在、完整原数据尚未发布；生成后重排、扩散内引导、新条件生成器训练应分别表述。AnyGrasp 当前公开的是授权编译 SDK，适合评估为对照，不解决直接改核心网络的诉求；尚未安装或切换。

**2026-11-09 耗时审查：** [核查旧八组修正与网络建议](#src-grasp-refinement-latency-review-20261109)确认D/G/H平均修正41.5/52.2/48.2秒，以及G1/H1规划阶段885/890次IK。D2/G2最早通过者不同于最终选择，不能默认提前停不影响质量。建议先核当前协议并比较停止/预算策略，再试有限修正版排序网络；不将“轻量位姿修正最适合”预定为结论。当前新反馈还需同一候选同时满足路径与接触证据。未改运行参数/代码或训练网络。

<a id="src-genx-execution--已核对的基础"></a>

#### 已核对的基础

- [run_graspgenx_worker.py](../tools/run_graspgenx_worker.py)：目标点云去中心化、diffusion 候选生成、输出和桌面检查。
- [graspgenx_integration.py](../real_nero_grasp/graspgenx_integration.py)：原生夹爪/TCP 映射、候选适配、接触推进等。
- [nero_refinement.py](../real_nero_grasp/nero_refinement.py)：共享候选姿态族和推进搜索、完整路线检查衔接。
- [grasp_candidates.py](../real_nero_grasp/grasp_candidates.py)、[grasp_workflow.py](../real_nero_grasp/grasp_workflow.py)：手工推荐分数、候选过滤与流程。
- [生成器](../third_party/GraspGenX/graspgenx/models/generator.py)、[判别器](../third_party/GraspGenX/graspgenx/models/discriminator.py)、[训练入口](../third_party/GraspGenX/scripts/train_xgrasp.py)：本地训练代码存在，但完整原训练数据及新条件数据不现成，本次未验证训练管线可运行。
- 原网络输入的夹爪表示不同于整臂实时关节配置；网络返回抓姿，不直接返回全臂执行轨迹。

<a id="src-genx-execution--首轮需要回答的问题"></a>

#### 首轮需要回答的问题

1. 原候选池已经有可行抓姿但顺序不好，还是必须经过局部修正、增加候选或新观察才能得到？
2. 完整规划的主要耗时、拒绝阶段和超时比例是什么？小网络具体替代了哪段昂贵判断？
3. 标签能否由现有规划回放产生？先测标注时间与分布，不假定数千条标签可瞬间得到。
4. 当前 q 与候选/场景的坐标和时刻是否匹配？默认回中心后使用实际抓取前 q。
5. 首阶段是独立评价器还是冻结判别器的新增条件头？准确区分网络扩展和采样算法改动。

<a id="src-genx-execution--建议的最小试点"></a>

#### 建议的最小试点

```text
C_phi(融合实测观测、场景、q_current、候选 g)
    -> 指定预算下规划通过概率、有效路线的预计代价
```

- 缓存 GenX 候选，复用现有接触/CAD/完整路线检查；约 100 个候选只用于首次标注计时与故障盘点。
- 用候选属性、局部几何/观测支持、关节状态与目标基座位置建立简单 MLP 基线，按数据再决定是否加入小型点云分支。
- 固定候选与完整检查器，比较原网络分数、当前手工分数、简单几何/关节代价和学习评分；优先测等时间预算下找到可行方案的比例与耗时。
- 训练/测试按物体实例及场景分组；只在香蕉或同帧候选上拟合不代表泛化。
- 规划通过、规划超时、仿真持物与真实保持结果分开标注。路线代理不能直接声称预测真实抓取成功率。
- 若小评价器具有有效性，再检验用于扩散后段重采样是否值得；中间状态与最终候选的分布差异需要额外核对。

离线宏动作的完整结果可以先做监督分类/收益回归，不强制引入多步 Q-learning。关节状态 q 与价值函数 Q 不同。

<a id="src-genx-execution--依赖与已有相关工作"></a>

#### 依赖与已有相关工作

与合并后的 T01 共享 NBV 决策、融合观测支持及 MGPC 实测/预测来源，细节见 [主动感知](ACTIVE_PERCEPTION.md) 和 [MGPC 子模块](ACTIVE_PERCEPTION.md#src-mgpc)。当前最终手工排序可能覆盖新增分数，比较时明确最终选择规则。新增网络不能代替坐标转换，也不会自动修复手眼标定误差。

重点阅读 [近期文献与实施路线](../docs/LITERATURE_REVIEW.md#src-genx-practical-literature-20261105)：GraRe 已有冻结抓取器重排，V-GPS 已有离线价值引导，Steer2Grasp 已有推理时部署奖励采样，不能把这些通用组合本身直接作为新增贡献。文献代码可用性在开始复现前重查。

辅助阅读：[网络与流程说明](#src-genx-nbv-discussion-20261104)、[方案演变](../docs/LITERATURE_REVIEW.md#src-network-innovation-review-20261101)、[历史八组结果](../artifacts/ablation_20261101/report.html)。

<a id="src-genx-execution--新会话开场模板"></a>

#### 新会话开场模板

```text
这是 /home/yx/yx/panda_ws/src/whole-grasp 论文项目的 T04“GenX 执行评价与推理改进”专题。
请先阅读 RESEARCH_STATUS.md、research/GENX_EXECUTION.md 和 GENX_PRACTICAL_LITERATURE_20261105.md，再核对当前候选/修正/规划代码。
我的时间紧，希望有可验证的网络改进；近期先评估冻结 GenX、离线规划监督的小型执行评价网络，必要时再做扩散后段引导。
不要默认从头训练 GenX，也不要把建议写成已经实现。先定位候选覆盖、排序与规划耗时瓶颈，给出标注计时和轻量对照试点。
当前具体问题/日志：我接下来提供。
每阶段更新本专题；涉及公共主流程、NBV 或论文方向时同步 RESEARCH_STATUS.md。
```

<a id="src-genx-execution--接续记录"></a>

#### 接续记录

| 日期 | 事项 | 证据与结论 | 下一步 |
| --- | --- | --- | --- |
| 2026-11-05 | 专题建档 | 原网络已接入；新评价器/采样引导仍为方案 | 候选覆盖、失败分布和离线标注计时 |
| 2026-11-08 | 解释推理修改与比较 AnyGrasp | 核查 worker/候选排序/去噪循环；AnyGrasp 几何模块源于 GSNet，SDK 核心以授权二进制提供，现成已有区域/方向 steering。本轮仅文档核查 | 固定池覆盖分析，选择重排或采样试点；AnyGrasp 作为可选对照，未决定切换底座 |
| 2026-11-09 | 审查修正耗时与轻量修正网络建议 | 重算6份历史修正及IK阶段计数；发现首次可行与最终选择差别，确认当前启动与旧MGPC组协议不同；仅文档核查 | 当前分段计时、质量/证据约束下停止与预算对照，再选学习排序或修正生成 |
| 2026-11-11 | 按用户要求整理跨电脑分析资料 | 新建根目录说明与原路径CSV；核对实际模型/资产/配置、原始与修正字段、旧8次GenX和近期产物。61行索引不等于61次网络实验，45份近期配置记录仅8份有网络输出；未改算法/参数或运行硬件 | 换电脑后按说明理解结构、核对所需字段，再讨论如何把执行要求融入GenX，不预定方法结论 |


<details>
<summary>当前GraspGenX生成、接触推进与Nero姿态修正（原记录）</summary>

<a id="src-genx-current-pipeline-20261117"></a>

### 当前GraspGenX生成、接触推进与Nero姿态修正

原文件：`research/GENX_CURRENT_PIPELINE_20261117.md`。记录日期、结论和证据范围按原文保留。

<a id="src-genx-current-pipeline-20261117--当前graspgenx生成接触推进与nero姿态修正"></a>


2026-11-17核对当前入口、生成worker、集成、候选流程、局部修正及11月17日15:34保存产物。仅阅读和记录，无模型推理、训练、控制或运行代码修改；延续先讨论方案再执行的用户要求。

<a id="src-genx-current-pipeline-20261117--输入和网络输出"></a>

#### 输入和网络输出

当前move_j清障/多视角入口使用`graspgenx + nero-grasp-refine + contact-advance auto`，MGPC关闭。GenX接收目标点云和Nero夹爪资产条件；完整桌面、障碍地图及当前七轴状态不作为本次网络生成的显式输入，而用于后续检查。

融合目标并非全部原封不动进网：主流程可做最大连通分量清理和细长物体局部聚焦。最新轮4489融合目标点→4077主分量点→2853聚焦点，worker记录输入2853。几何接触/开口和安全路线仍依赖实测目标/环境，不把聚焦云等同完整安全场景。

worker去中心化目标；调用`planner="diffusion"`，不是GraspMoE规则分支。生成器从噪声采样抓姿，判别器给候选分数，再还原到相机坐标。输出6D抓姿＋网络分数，尚无完整机械臂轨迹或真实夹稳保证。

当前配置每次采样64，按网络分数每轮保留20；上游`run_inference`默认累计至少40、最多6轮，正常两轮可返回40。不能把NBV的64机位与GenX的64采样混淆，也不能说一次推理最终固定返回64。实际数量以`graspgenx/candidates.json`为准。

使用`nero_2f_100`资产，100mm是配置的夹爪开口，不是网络预测出的物体宽度。原生夹爪坐标映射到实际TCP。worker检查开夹CAD的预抓/抓取端点桌面净空；这不替代后续完整轨迹检查。原生桌面合格候选按manual_topk（当前默认24）保留；启用Nero修正后，桌面不合格候选另作修正素材，修好前不得直接进入执行。

<a id="src-genx-current-pipeline-20261117--两层不同的后处理"></a>

#### 两层不同的后处理

<a id="src-genx-current-pipeline-20261117--自动接触推进"></a>

##### 自动接触推进

`graspgenx_integration.generate_graspgenx_candidates`中的auto保持原生朝向/配置开口，枚举沿接近方向0～15mm、1mm间隔的推进。每步用实测目标检查夹指局部跨度、双侧点支持和接触深入程度，并检查实际居中后的CAD与桌面。相关开口检查可附带受限的闭合方向居中；不是只根据网络分数盲推。

取首个满足接触支持和CAD桌面条件的推进量；找不到则保留失败诊断，不直接放行。这里的“接触”是点云几何支持，非实测力接触/已验证稳定夹持。auto阶段本身不做完整IK搜索。

<a id="src-genx-current-pipeline-20261117--失败后的nero姿态族搜索"></a>

##### 失败后的Nero姿态族搜索

主流程先对auto后的原生候选做实际开口、可达性和所需任务路线预检。有原生完整合格路线时复用，不为所有候选强制做姿态族搜索。

没有原生完整合格路线才调用`nero_refinement.refine_failed_candidates`，在有限父候选上枚举：原姿态、夹指调平、倾角限制30°/15°/竖直，以及180°对称翻转。这里的倾角从基坐标竖直向下方向计，不是相对原姿态固定旋转15°；某些修正可能幅度较大，不能笼统称为微小局部扰动。

每种朝向仍枚举GenX总推进0～15mm（非在auto上再加15mm），先过实测开口/双侧支持/桌面。默认两侧接触深入各需至少10mm；若桌面还有5mm额外净空，可优先寻找更深入5mm的支持，同时保留首个合格方案为后备。按有限姿态族顺序送路线预检，并非对所有离散变体计算一个全局最优值。

默认父候选上限12、每父最多8个路线变体、时间预算60s；修正找到目标数量（默认3）或用完候选/变体/预算时停止。几何批量计算也计入计时，但当前时间检查在后续路线枚举处，不保证是严格可抢占的60秒墙钟上限。任一可行修正版仍重新检查实测几何、IK、完整场景路线及任务要求；清障须完成搬移，最终目标可按当前验证/持物任务配置规划。

这是一套规则与离散枚举搜索，不是新训练的修正网络、可微梯度优化或重新运行GenX扩散。修正版通常沿用父候选的generator/raw score，没有重新调用判别器给修正版评分；不能把这个分数说成修正版网络置信度。

<a id="src-genx-current-pipeline-20261117--最终选择"></a>

#### 最终选择

在开口/桌面/可达性/所需任务预检通过的候选中，当前默认还做手工推荐排序，综合双侧支持、方向、开口匹配、路线代价、姿态翻转、中心和桌面余量等。网络归一化分在当前推荐公式中系数0.10；方向指标对GenX未必适用，不是所有项都对其有区分度。最终结果不必是网络原分最高者；人工指定模式另有选择入口，但仍受已有约束。

<a id="src-genx-current-pipeline-20261117--最新保存实例"></a>

#### 最新保存实例

目录：`logs/position_clear_multiview_20261117_112527/workflow/2026-11-17_15-34-15_752092_p72109/2026-11-17_15-34-29_368606/`。

- worker返回40候选：2原生桌面合格、38仅供修正；2原生候选auto均未找到接触＋桌面解，原生完整路线0。
- `nero_refinement.json`记录1500次几何检查、7个修正路线尝试、1个通过，耗时15.501s；不是整轮网络/融合/执行总耗时。
- 通过者父候选idx2、原网络generator_index35，原属桌面拒绝池；`tilt15`、总推进14mm。更早的level_jaws和tilt30在预抓IK失败。
- 上述是规划与约束通过记录，不在本次阅读中重新认定实物抓稳/任务成功。

<a id="src-genx-current-pipeline-20261117--与待讨论的观察清障闭环的关系"></a>

#### 与待讨论的观察/清障闭环的关系

指导补看的“候选”应明确阶段：原网络姿态、auto接触适配后姿态、姿态族修正后的完整可执行方案各不相同。不能把网络分或任一次IK失败直接当预测错误/必须清障。后续方案需要分开记录缺观测、局部几何不适配、桌面/障碍受阻、IK/路线失败和预算不足；既有候选是否已覆盖可行抓法也须按预算声明。

入口：[生成worker](../tools/run_graspgenx_worker.py)、[集成和auto](../real_nero_grasp/graspgenx_integration.py)、[Nero修正](../real_nero_grasp/nero_refinement.py)、[执行串接](../real_nero_grasp/grasp_workflow.py)、[候选/推荐](../real_nero_grasp/grasp_candidates.py)。


</details>

<details>
<summary>GenX 跨电脑分析资料：现象、基础概念、代码与数据原路径（原记录）</summary>

<a id="src-genx-analysis-handoff-20261111"></a>

### GenX 跨电脑分析资料：现象、基础概念、代码与数据原路径

原文件：`GENX_ANALYSIS_HANDOFF_20261111.md`。记录日期、结论和证据范围按原文保留。

<a id="src-genx-analysis-handoff-20261111--genx-跨电脑分析资料现象基础概念代码与数据原路径"></a>


整理日期：2026-11-11。原工程根目录 `P=/home/yx/yx/panda_ws/src/whole-grasp`。

本文是独立可读的分析背景，不要求读者看过此前聊天。用途是让用户换电脑后理解现状、与他人讨论，并决定以后如何修改 GenX。**本轮不选择算法路线，不给“应先做某个网络”的结论。** 没有改算法、运行参数或训练网络，没有执行机械臂。没有新建资料文件夹，也没有复制模型或实验数据。

配套文件：[GENX_DATA_PATH_INDEX_20261111.csv](../GENX_DATA_PATH_INDEX_20261111.csv)。CSV 中是本机核实过的原始绝对路径；不存在的产物留空。以下代码链接相对于 P，数据仍在原目录。

<a id="src-genx-analysis-handoff-20261111--1-用户希望讨论的问题"></a>

#### 1. 用户希望讨论的问题

用户已经有目标识别、NBV/跨视角融合、可选 MGPC 补全、GenX 抓姿生成、Nero 机械臂抓取与递送工程。前面这些研究目标继续保留，本轮集中在 GenX。

用户目前观察到：**网络给出的原始候选往往还要经过姿态、接近深度等修正，并反复做 IK、碰撞和完整路线检查，等待时间很长。** 用户希望研究把相关执行要求更早融入 GenX，使生成结果更符合实际机械臂、夹爪、场景和任务，兼顾抓取效果与计算时间，并形成有依据的论文方法贡献。

这里“融入 GenX”究竟是条件网络、训练损失、采样过程、判别器还是其他位置，尚未确定。“少做后续搜索”是研究目标，不是已经实现的效果；也未把目标预先限定为外部排序器。以下将现象、已知实现、仍缺的数据分开记录。

<a id="src-genx-analysis-handoff-20261111--2-理解本文所需的基本概念"></a>

#### 2. 理解本文所需的基本概念

| 名词 | 在本项目中是什么意思 |
| --- | --- |
| 目标点云 P_obj | 被抓物体的 XYZ 表面点，可来自真实观测、MGPC 预测或二者构造的输入 |
| 场景/环境点云 | 桌面与其他物体等几何；目标形状和周围环境不是同一类输入 |
| 抓姿 g=(R,t) | 夹爪相对某个坐标系的三维旋转和位置，共六个自由度 |
| 关节状态 q | Nero 七轴关节角，描述整条机械臂的配置；不是夹爪形状，也不是抓姿的六个数 |
| 夹爪开口 | 两指间距；本工程 GenX 接口选择85/100 mm资产，候选还要经实测开口/接触检查 |
| IK/逆运动学 | 根据末端位姿求机械臂关节解；同一末端位姿可能有多个解，解还需检查限位/碰撞 |
| 完整路线 | 从当前q到预抓取、接触、脱离支撑、抬升或指定持物/放置目标等任务路径，具体取决于启动协议 |
| 模型参数 θ | 训练得到的网络权重；更改参数是训练/微调，更改采样代码不一定改变参数 |
| 条件 c | 生成抓姿时网络已知的信息；当前主要是目标点云与夹爪表示，不等于系统所有已知状态 |
| 扩散时间步 t | 生成算法内部的去噪进度编号，不是机械臂运行时间或关节运动轨迹 |
| 生成器 | 从随机初始样本逐步生成抓姿的网络 |
| 判别器 | 对抓姿结合物体/夹爪特征给分的另一个网络；高分不直接保证当前Nero完整路线可执行 |
| MGPC与GenX | MGPC预测物体形状点云；GenX预测抓姿。补全点云不是抓姿，去噪抓姿也不是补全点云 |

<a id="src-genx-analysis-handoff-20261111--3-扩散模型在-genx-中做什么"></a>

#### 3. 扩散模型在 GenX 中做什么

<a id="src-genx-analysis-handoff-20261111--31-训练和使用是两个方向"></a>

##### 3.1 训练和使用是两个方向

训练时，已有一个带监督的抓姿 x0，程序随机选时间步、添加噪声，构造含噪抓姿 xt。网络根据“xt、时间步、条件c”预测噪声，损失用于更新网络参数。基础扩散写法可以理解为：

```text
xt = sqrt(alpha_bar[t]) * x0 + sqrt(1 - alpha_bar[t]) * epsilon
epsilon_hat = noise_network(xt, t, condition)
```

这只是帮助理解的通用表达；本地 GenX 对位置和旋转分开设置噪声日程，并有自己的表示缩放，实际计算以源码为准。[DDPM 原论文](https://arxiv.org/abs/2006.11239)

推理时没有标准答案 x0。程序从随机样本开始，反复调用已经训练好的噪声预测网络，并用 scheduler 把样本更新到下一步，最后得到抓姿。**它是在去噪“抓姿参数”，不是生成RGB图像，也不是运行一次物理仿真。**

```mermaid
flowchart LR
  P[目标点云] --> O[物体编码器]
  V[夹爪扫掠体表示] --> G[夹爪编码器]
  O --> C[条件特征]
  G --> C
  X[当前含噪抓姿] --> N[噪声预测网络]
  T[当前时间步] --> N
  C --> N
  N --> S[位置/旋转scheduler更新]
  S -->|下一步| X
  S -->|去噪结束| R[生成抓姿]
  R --> D[独立判别器评分]
  C --> D
```

图中物体与夹爪条件表达生成流程；实现中判别器还有自己的编码器/权重，并非简单共享上图生成器的同一份特征。

<a id="src-genx-analysis-handoff-20261111--32-当前加载的配置而不是类的默认值"></a>

##### 3.2 当前加载的配置，而不是类的默认值

依据 [worker](../tools/run_graspgenx_worker.py)、[配置拼接器](../third_party/GraspGenX/graspgenx/utils/checkpoint_io.py) 和两个 release 配置：

| 项目 | 本地实际配置 |
| --- | --- |
| 生成器物体编码 | `ptv3vanilla`，输出512维 |
| 夹爪编码 | `sweep_volume_v2`，12维扫掠体参数输入MLP，输出512维；包含张开/中间状态的范围与偏移 |
| 生成器条件 | 物体512维与夹爪512维拼接；不包含当前七轴q的显式编码 |
| 去噪网络 | `DiffusionNoisePredictionNet`，`pose_repr=mlp`，`attention=cat_attn`；融合条件、时间与样本特征 |
| 抓姿内部表示 | `r3_so3`：位置3维＋旋转对数映射3维，不是三个任意欧拉角 |
| 缩放 | `kappa=3.27`；旋转对数映射除以π，恢复矩阵时对应乘回π |
| 去噪步数 | 训练配置20步、当前推理配置20步 |
| scheduler | `compositional_schedular=true`；位置用`scaled_linear`，旋转用`squaredcos_cap_v2`，都预测epsilon |
| 训练损失配置 | 位置/旋转的噪声预测损失开关启用；当前代码以对应噪声分量的向量范数均值构造损失，不是直接用Nero完整路线作为损失 |
| 判别器 | 另一个PTV3物体编码器＋夹爪MLP＋抓姿编码/评分头，输出sigmoid分数；其监督代码含BCE |

注意：`gen/config.yaml` 中也带有一个 discriminator 配置块，`dis/config.yaml` 中也带 diffusion 块。真正组合是 **gen目录的diffusion块＋dis目录的discriminator块**，不要误读另一个文件里的模板默认块，也不要把100步模板当当前20步。

<a id="src-genx-analysis-handoff-20261111--33-为什么请求64个却保存40个"></a>

##### 3.3 为什么请求64个却保存40个

历史请求通常为 `num_grasps=64`、`topk_per_pass=20`、`grasp_threshold=-1`。当前 `GraspGenXSampler.run_inference` 默认要求累计至少40个返回候选，单轮保留20个，因而在这些记录中会生成两轮后合并40个。**64、20、40分别表示不同层级的预算，不是同一个数量。** 实际轮数与结果以对应 `worker.log` 和 `candidates.json` 为准。

这部分在 [grasp_server.py::run_inference](../third_party/GraspGenX/graspgenx/grasp_server.py)，planner入口在 [samplers/planner.py](../third_party/GraspGenX/graspgenx/samplers/planner.py)。本项目 worker 显式选择 `planner="diffusion"`；官方demo默认的 GraspMoE 不等于本项目当前调用。

<a id="src-genx-analysis-handoff-20261111--4-当前-genx-输入输出与外部已知信息"></a>

#### 4. 当前 GenX 输入、输出与外部已知信息

网络调用的实际输入是有限、非空的 `N×3` 目标点云及夹爪资产。worker先减点云均值，内部sampler还会做自己的处理/中心化，输出时逐层还原平移。原始网络候选保存为 `K×4×4` 夹爪资产位姿与K个分数。**本项目接口不直接返回七轴轨迹，也没有等同于GraspNet的独立连续开口/插入深度预测接口。**

| 系统信息 | 当前用在哪里 | 是否进入原去噪条件 |
| --- | --- | --- |
| 目标点云 | 编码、生成、判别评分 | 是 |
| Nero夹爪形态/开口资产 | 扫掠体条件、CAD与TCP适配 | 是，表示的是夹爪，不是整臂q |
| 当前七轴q | IK分支、完整路线、执行 | 否 |
| 桌面高度、周围障碍 | 候选桌面筛选、实测碰撞/完整路线检查 | 当前调用中否 |
| 相机到基座变换 | 输出位姿解释、桌面/场景检查和执行映射 | 外层有使用，不等于条件编码 |
| 持物/递送目标 | 后续任务规划 | 否 |
| 实测/预测来源、多视角支持/冲突 | 新主动感知分支的外部证据与决策 | 原XYZ网络不会自动识别这些另存标签 |

worker请求里有 `T_base_camera`、`table_z` 等字段，不代表它们输入了噪声预测网络。官方库也有场景demo和碰撞过滤，本文描述的是**当前工程调用**，不将其扩大成“官方完全不处理场景”。

<a id="src-genx-analysis-handoff-20261111--5-从网络输出到机器人动作中间实际有哪些处理"></a>

#### 5. 从网络输出到机器人动作，中间实际有哪些处理

```text
真实RGB-D/分割 → 目标与环境 → 可选多视角融合/可选MGPC
→ 模型输入准备（原流程可有连通体清理、局部focus）
→ GenX原始资产抓姿＋原分数
→ 资产坐标转Nero TCP、可选接触推进、桌面筛选
→ 实测开口/接触检查、IK和完整工作流预检
→ 原生路线未通过时：Nero有限姿态族/深度修正＋完整路线再检查
→ 最终推荐/选择 → 预览与确认 → 实际执行
```

关键代码：[grasp_workflow.py](../real_nero_grasp/grasp_workflow.py)、[graspgenx_integration.py](../real_nero_grasp/graspgenx_integration.py)、[nero_refinement.py](../real_nero_grasp/nero_refinement.py)、[grasp_planner.py](../real_nero_grasp/grasp_planner.py)。可选 [active_grasp_feedback.py](../real_nero_grasp/active_grasp_feedback.py) 在外层关联观测证据与后续观察，不能与默认旧分支混用协议。

<a id="src-genx-analysis-handoff-20261111--51-姿态微调包含什么"></a>

##### 5.1 “姿态微调”包含什么

当前 `orientation_variants` 会构造原方向、夹指齐平、倾角约束族及翻转等有限版本；`geometry_variants` 对深度做几何筛选，Nero GenX资产在现有代码中搜索0—15 mm接近推进，GraspNet分支的范围不同。先挑几何上可用的少量版本，再检查IK/整条路线。不是每个1 mm样本都做整条路线。

修正计算过程中不发送机械臂运动。原生候选有合格完整路线时可直接复用；没有时才进入这轮修正搜索。每个修正版仍可能检查多个IK分支、路线段和持物目标，所以一次修正尝试不等于一次IK。

当前修正循环的停止目标来自 `grasp_target_valid_plans`；安全入口在未由环境变量覆盖时默认3。时间预算检查在尝试之间执行，不保证能硬中断正在进行的一次完整试算。最终选择还会受到其他接触/方向/路线评价影响。

<a id="src-genx-analysis-handoff-20261111--52-坐标与单位是分析的一部分"></a>

##### 5.2 坐标与单位是分析的一部分

- 长度文件通常用米；深度图需依据 `capture_meta.json` 的单位解释；模型内部旋转表示不要混作控制接口欧拉角。
- `graspgenx/candidates.json::pose_camera` 是还原到目标输入相机系的**资产抓姿**，不是最终硬件TCP命令。
- `canonical_to_tcp()` 根据夹爪资产URDF、`models/nero_with_gripper.urdf` 和 `tcp_offset` 计算映射；资产约定为+Z接近、+X夹指开合。
- 基座位姿关系可理解为 `T_base_asset = T_base_camera @ T_camera_asset`，随后通过资产到TCP映射及实际推进/居中修正得到命令。不能直接拿原始资产平移与最终TCP命令相减当“网络位置误差”。
- `table_reference/registered_scene.npz` 的 `scene_points/environment_points` 是与其 `T_base_camera` 配对的虚拟相机系；`map_*_base` 字段才明确为基座系。表面对齐后的变换应看同目录报告，不能机械套用原外参。
- 关节数据：`whole_workflow_motion_plan.json::start_joints_deg` 是度；旧 `mit_control_cycles.jsonl::q_actual` 是弧度。采集帧的 `capture_joints` 不自动等于规划起点。

<a id="src-genx-analysis-handoff-20261111--6-已记录的现象按批次展示不合并为一个结论"></a>

#### 6. 已记录的现象：按批次展示，不合并为一个结论

<a id="src-genx-analysis-handoff-20261111--61-2026-11-01八次genx记录"></a>

##### 6.1 2026-11-01：八次GenX记录

源数据 [trials.csv](../artifacts/ablation_20261101/trials.csv)、现场注释 [observer_annotations.json](../artifacts/ablation_20261101/observer_annotations.json)。E/F无MGPC，G/H有MGPC；E/G单视角，F/H保留中心＋侧视。均为当时旧相机/外参/控制配置，不等同当前奥比。

| 记录 | 原始返回/桌面通过 | 原生完整路线 | 修正尝试 | 修正秒数 | 修正后完整路线数 | 首次通过序号 | 现场结果 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| E1 | 40/3 | 0 | 9 | 18.751 | 3 | 1 | 保持 |
| E2 | 40/3 | 0 | 8 | 16.934 | 3 | 2 | 保持 |
| F1 | 40/6 | 0 | 5 | 19.486 | 3 | 2 | 保持 |
| F2 | 40/4 | 0 | 32 | 47.223 | 1 | 9 | 保持 |
| G1 | 40/8 | 0 | 40 | 59.740 | 0 | 无 | 规划失败 |
| G2 | 40/6 | 0 | 29 | 44.734 | 2 | 6 | 保持，现场记深度不足 |
| H1 | 40/4 | 0 | 44 | 52.249 | 1 | 14 | 保持 |
| H2 | 40/5 | 0 | 20 | 44.208 | 0 | 无 | 规划失败 |

这里 `native_full_routes=0` 是当时有限候选与预算下的记录，不是对所有原始抓姿可达性的穷尽证明。桌面通过数也不等于接触、IK或整条路线通过数。

另有共同适配层的GraspNet对照D1/D2：26/17次修正，44.518/38.540秒；D2在第1、6、17次通过，最终选第17次。D组不是GenX实验，保留它是为了展示同一适配/规划流程的现象。

此前聊天中的D/G/H平均修正41.5/52.2/48.2秒可由原记录核对；“排除预览后的规划总耗时52.4/73.7/64.2秒”是此前估计口径，本次不重新认证其精确值。G1/H1规划阶段885/890次IK请求可核对；不要与整轮会话的IK总数混淆。

G2通过的是第6、9次，最终选第9次；H1第14次通过后继续搜索到44次。首次合格与最终选择可以不同。每次尝试没有独立完整墙钟，不能按尝试数比例精确还原省时幅度。

这八次GenX记录中实际执行并保持的六次，记录的TCP姿态重定向约23.6—27.7°，接近推进量0—13 mm，另有横向居中调整。特别注意：汇总表的`tcp_reorientation_deg`来自`jaw_selected_orientation_delta_deg`，描述相对当前TCP的姿态重定向，**不是原GenX姿态到修正版的角度差**。后者要查看`nero_refinement_angle_change_deg`或从同一资产坐标系的矩阵重新比较。推进量也是总推进，不自动等于网络误差。这些记录需分别解释。

<a id="src-genx-analysis-handoff-20261111--62-2026-11-09实际模型推理的输入对照"></a>

##### 6.2 2026-11-09：实际模型推理的输入对照

原路径：`P/artifacts/active_grasp_feedback_live_20261109/`，说明 [README.md](../artifacts/active_grasp_feedback_live_20261109/README.md)，表格 [comparison.csv](../artifacts/active_grasp_feedback_live_20261109/comparison.csv)。包含本轮4次MGPC、28次GenX；不是复用历史抓姿。

两份历史中心观测，每份3个随机种子。纯实测、全预测、实测保留/限量预测混合三策略中，同一抓法“路线＋外部接触证据”同时满足的组数为1/6、3/6、1/6。另一个不裁剪/裁剪全预测诊断中，原生桌面通过候选合计14与27。

记录的协议限制：同一场景不同种子不是独立实物实验；这里路径目标1、最多6个候选、15秒修正预算，检查到存档的支撑释放协议，并非完整递送。输入策略还包含局部focus差异。反馈回放两例有路线，但没有同一抓法满足最后放行条件。它们记录了输入准备、候选与证据之间的关系，不能当成抓取成功率。

<a id="src-genx-analysis-handoff-20261111--63-2026-11-0911更新硬件运行记录"></a>

##### 6.3 2026-11-09—11：更新硬件/运行记录

路径索引还扫描到45份这几天“启动配置选择GenX”的运行记录，其中只有8份保存实际GenX原始候选、8份保存修正报告、5份有完整计划、10份有MIT控制日志。**45不是45次完成推理，更不是45次独立网络失败。** 其余可能停在初始化、采集或其他阶段，CSV分列状态与产物存在性。

这8份有模型输出的新记录可在CSV按 `dataset` 与非空 `genx_raw_candidates` 筛选。11月9日其中4份修正后有2—3条路线，但整轮软件最终为internal_error；不能把后续软件故障当原始网络必败，也不能由有路线认定实物成功。当前新批次的物理结果未在本次独立复核。

一个11月11日例子：

```text
RUN = P/logs/grasp_park_20261111_v111_move_j/banana/2026-11-11_17-23-32_701904_p143462
CAP = RUN/2026-11-11_17-24-01_056358
```

该记录为GenX、无MGPC、V111、`move_j`、11月10日PARK外参。原始返回40个、桌面通过3个；原生/修正完整路线均0；修正5次、78.739秒、`stopped_by_budget=true`。记录说明单次完整试算的代价可能很大；没有逐尝试独立计时，不能再细分每次的精确占比。

失败文本可见预抓取/接触阶段、关节余量与路径检查等原因。当前资料尚不能仅据这些文本确定模型碰撞与实物是否一致、有限规划是否遗漏解或生成网络应如何修改。

<a id="src-genx-analysis-handoff-20261111--7-换电脑时需要哪些现成资料及原路径"></a>

#### 7. 换电脑时，需要哪些现成资料及原路径

<a id="src-genx-analysis-handoff-20261111--71-代码模型与机器人几何"></a>

##### 7.1 代码、模型与机器人几何

| 用途 | 原路径（P为本工程根目录） | 内容/范围 |
| --- | --- | --- |
| 本项目生成接口与后处理 | `P/real_nero_grasp/`、`P/tools/` | 需要连同被引用模块保留，不能只取worker与生成器两个文件 |
| 原GenX源码 | `P/third_party/GraspGenX/` | 源码、配置、训练入口及当前本地修改；不要求复制整个虚拟环境 |
| 生成器权重 | `P/third_party/GraspGenX/ext/graspgenx_checkpoints/release/gen/epoch_736.pth` | 1,210,918,342字节，约1.21GB；同时保留同目录`config.yaml` |
| 判别器权重 | `P/third_party/GraspGenX/ext/graspgenx_checkpoints/release/dis/epoch_1056.pth` | 483,889,478字节，约0.484GB；同时保留同目录`config.yaml` |
| 100mm自定义夹爪 | `P/third_party/GraspGenX/assets/x_grippers/nero_2f_100/` | 整个目录：config、URDF、碰撞/可视网格、points、资产来源说明 |
| 85mm自定义夹爪 | `P/third_party/GraspGenX/assets/x_grippers/nero_2f_85/` | 如分析历史85mm配置也需保留；不能互换开口后仍假定条件相同 |
| 官方夹爪依赖资产 | `P/third_party/GraspGenX/ext/gripper_descriptions/` | 库有自动依赖检查；Nero的自定义目录仍需单独保留 |
| 硬件TCP/夹爪来源 | `P/models/nero_with_gripper.urdf`、`P/models/meshes/` | 映射、碰撞几何及夹爪资产的来源 |
| 默认IK模型 | `P/manipulator_grasp/nero_urdf/agx_arm_urdf/nero/` | 包括`urdf/nero_description.urdf`及其网格，不只单个URDF；具体运行可能覆盖ik_urdf |
| IK实现与项目状态类型 | `P/kinematic_trac_ik.py`、`P/real_nero_grasp/ik_solver.py`、`P/real_nero_grasp/types.py` | TRAC-IK包装、关节/模型约定、场景与计划结构 |
| API依赖源码 | `P/graspnet-baseline/graspnetAPI/` | 本项目用到GraspGroup/几何表示；仅GenX分析不自动要求重训GraspNet |
| 当前配置及被引用外参/遮罩 | `P/config/` | 以每份实验保存的命令/记录为准，不能只取当前YAML覆盖历史实验 |
| 可选重跑MGPC | `P/third_party/MGPC/`及`pretrained/ckpt_8192.pt` | 仅研究GenX已存输入时可直接用保存的npy；重跑补全才涉及其模型与依赖 |

单纯阅读代码和已存JSON/NPY不需要运行相机、CAN或加载大模型。重跑GenX和重跑完整离线规划是两个不同层级的环境任务。

<a id="src-genx-analysis-handoff-20261111--72-历史实验的准确位置"></a>

##### 7.2 历史实验的准确位置

所有原始八组记录位于：

```text
P/logs/banana_mgpc/ablation_v3_nero_refine/
```

GenX八次RUN的相对路径：

| 编号 | 相对上述目录的RUN路径 |
| --- | --- |
| E1 | `E_single_genx/2026-11-01_13-19-05_551368_p424837` |
| E2 | `E_single_genx/2026-11-01_13-24-43_959607_p454613` |
| F1 | `F_multi_genx/2026-11-01_13-57-21_004241_p485659` |
| F2 | `F_multi_genx/2026-11-01_14-00-46_581786_p520728` |
| G1 | `G_single_mgpc_genx/2026-11-01_14-04-41_913652_p551460` |
| G2 | `G_single_mgpc_genx/2026-11-01_14-07-22_692308_p563137` |
| H1 | `H_multi_mgpc_genx/2026-11-01_14-10-11_981513_p593287` |
| H2 | `H_multi_mgpc_genx/2026-11-01_14-14-23_515393_p629121` |

RUN里有`experiment_result.json`，其`artifacts.primary_capture_dir`指向CAP目录。**取一个样本时应保留RUN与CAP的对应关系**，CAP通常就是RUN内另一个带时间戳的子目录；不要只拿最终抓姿图片。

索引CSV已包含16份八组原始记录（8份GenX＋8份GraspNet对照）及45份新配置记录，共61行。所有记录的RUN、CAP和关键文件绝对路径都已展开；空字段表示该产物本轮检查时不存在，不以其他实验的文件补齐。

另两批离线数据/来源：

- `P/artifacts/active_grasp_feedback_live_20261109/`：新模型输入对照、真实生成候选、反馈回放、比较图表和源码哈希；子目录由其`summary.json`串联，取该批时应连同它引用的原始G1/G2记录。
- `P/artifacts/active_grasp_feedback_20261109/`：保存候选回放和流程测试；不是同名live批次的新推理。两者不要混成一批。
- `P/artifacts/ablation_20261101/`：汇总表、图、报告及现场注释；用来定位原数据和结果，不能替代原始抓姿/场景。

<a id="src-genx-analysis-handoff-20261111--73-路径索引怎么读"></a>

##### 7.3 路径索引怎么读

CSV 的`run_dir/capture_dir`可用于整次取数据；`genx_input/genx_raw_candidates/refinement/registered_scene`等列可定位具体文件。`software_status`来自运行结果，`physical_outcome`仅旧八组使用既有人工核查，其余为`not_independently_reviewed`，不是自动标为抓取失败。

按`generator=graspgenx`区分GenX与对照；按非空`genx_raw_candidates`区分是否实际留下网络输出；按`first_accepted_attempt`与`accepted_attempts`找通过顺序。`mit_q_telemetry`空不能填零当关节状态。该索引是截至本次扫描的快照，不会自动更新未来新增记录。

<a id="src-genx-analysis-handoff-20261111--8-每类文件能提供什么信息"></a>

#### 8. 每类文件能提供什么信息

| RUN/CAP下文件 | 可读信息 | 容易误读的地方 |
| --- | --- | --- |
| `RUN/experiment_result.json` | 启动命令、方法开关、相机/外参配置、阶段事件、最终`outcome`及CAP路径 | 最终状态不在顶层`result`；method选GenX不保证到过网络调用 |
| `CAP/graspgenx/request.json` | 输入npy、夹爪、种子、采样预算、外层相机变换与桌面参数 | 有桌面字段不等于桌面进入网络 |
| `CAP/graspgenx/proposal_camera.npy` | 实际交给worker的点云，不一定等于原始完整观测或8192点补全 | G2示例为5734×3、float32；模型前还有处理/抽样 |
| `CAP/graspgenx/candidates.json` | 未经Nero修正的资产位姿`pose_camera`、`index`、原分数、桌面筛选结果 | 这是查“原网络生成了什么”的关键文件 |
| `CAP/graspgenx/worker.log` | 权重加载、采样轮数、库内耗时及错误 | 各段是否含加载、CUDA异步等待需按输出定义核对 |
| `CAP/grasp_candidates.json` | 流程候选、`generator_index`、原始/修正后位姿、接触/限位/路线理由等 | 修正可覆盖候选当前字段；用`generator_index`回连原始网络文件，不只按idx相等硬配 |
| `CAP/nero_refinement.json` | 原生/修正路线数、尝试顺序、族、推进量、accepted/reason、总秒数 | 不含每次尝试的独立完整耗时，也不保存所有失败修正版的完整轨迹 |
| `CAP/selected_grasp_pose.json` | 选中候选、多个坐标系的抓姿、实际预抓取/接触/抬升TCP命令 | 有此文件不证明执行成功；原GenX资产与TCP字段要区分 |
| `CAP/whole_workflow_motion_plan.json` | `start_joints_deg`、阶段关节/TCP、场景版本、闭爪宽度、路径间隙等 | 失败样本可能没有；具体覆盖任务看validation开关和阶段字段 |
| `RUN/planning_process.jsonl` | 请求时间、operation、worker与往返秒数 | 区分IK与其他操作；分规划阶段筛选后才与本文885/890比较 |
| `RUN/mit_control_cycles.jsonl` | 对应时刻实际q/dq、模式、反馈和控制状态 | 旧MIT记录有，新move_j记录可能没有；按时间找规划前状态，不能取任意最后一帧 |
| `CAP/table_reference/registered_scene.npz`及报告 | 实测环境、配对变换、地图占据/置信相关字段与桌面修正 | 虚拟相机系与基座系字段并存，报告与数据一起使用 |
| `CAP/multiview_raw/manifest.jsonl`和各视图`metadata.json/clouds.npz` | 每视图点云、掩膜、RGB-D、相机变换、采集关节、时间/处理链 | 名称raw不等于传感器完全未处理；归档通常在单视图处理后、多视图注册前 |
| `CAP/mgpc/request.json/completion.json`及NPY | 类别、配对RGB/掩膜、归一化、参考相机、实测/预测点云与输出 | 补全拟合距离不是隐藏面真实准确率 |
| `CAP/color.png/depth_m.npy/capture_meta.json/selected_target_mask.png` | RGB、深度、内参、分割/可见性 | 只看点云难以判断分割污染与深度缺失，应保留配对文件 |

G2的`registered_scene.npz`已有`T_base_camera`、`scene_points`、`environment_points`、`map_hard_environment_base`、`map_uncertain_environment_base`、`map_target_base`、`map_view_support`、`map_confidence`等字段；其余样本按实际文件枚举，不假定完全同构。

<a id="src-genx-analysis-handoff-20261111--81-关节状态的获取来源"></a>

##### 8.1 关节状态的获取来源

已通过计划可读取`whole_workflow_motion_plan.json::start_joints_deg`。旧MIT失败样本可从`RUN/mit_control_cycles.jsonl`按`stage_events`的规划起点时间关联q；应记录所用时间与差值。视图`metadata.json::capture_joints`是采集状态，只在确认回中心/状态一致后才能关联，不能自动当规划时q。新move_j失败样本若没有匹配的规划起点记录，该字段目前仍缺失。

<a id="src-genx-analysis-handoff-20261111--9-如果进一步研究训练或引导目前数据还缺什么"></a>

#### 9. 如果进一步研究训练或引导，目前数据还缺什么

下表列的是分析所需信息，不表示现在必须采齐，也不指定训练方案。

| 信息 | 已有情况 | 目前缺口/待核对 |
| --- | --- | --- |
| 原始候选与原分数 | 已完成推理的样本有 | 未到网络的运行不能补成网络负例 |
| 原抓姿到最终抓姿对应 | 原候选、generator_index、修正与选中记录可关联 | 失败变体的完整4×4及每个IK分支不总是独立保存 |
| 目标/环境与变换 | 实测场景和视图归档存在 | 每样本需核实处理/坐标/标定版本，不能只拿当前外参 |
| 当前q与任务目标 | 部分有计划、控制日志、命令 | 失败样本的精确规划起点q及对应时刻不完全统一 |
| 每变体计算成本 | 现有总耗时、请求级数值耗时 | 网络加载/特征/生成/几何/IK/路线的统一分段计时，以及每变体完整墙钟未齐 |
| 失败监督 | 现有accepted和长原因文本 | 限位、碰撞、无解、预算未检查、超时、观测不足需分开；未检查不等于失败 |
| 多个可行修正版 | 部分记录有2—3个 | 有限搜索通过者不是全局最优，也不是唯一正确抓姿 |
| 实物抓牢/保持结果 | 旧八组有人工注释；部分有夹爪与轨迹记录 | 规划通过不等于抓牢；新批次尚未在本轮独立复核；需独立实物标签 |
| 扩散中间过程 | 代码可生成中间状态 | 当前标准worker JSON主要存最终抓姿；没有统一保存每步xt、预测噪声与预计干净抓姿 |
| 泛化数据 | 目前资料核心是香蕉的少量场景/姿态 | 独立物体、布局、起始q、任务目标的覆盖和按整场景留出不足以由现有几轮自动得到 |
| 原GenX训练集 | 官方有训练入口 | README仍列完整训练数据待发布，本地未核验有完整原训练数据或新场景/q监督集 |

若以后要比较，把“候选几何质量”“给定规划器/预算是否通过”“真实抓取保持”“整个递送是否完成”作为不同标签/指标。现有文件不是已经清洗好的网络训练集。

<a id="src-genx-analysis-handoff-20261111--10-讨论改动位置时用哪些代码作为共同参照"></a>

#### 10. 讨论改动位置时，用哪些代码作为共同参照

| 要读懂的环节 | 文件与符号 |
| --- | --- |
| 本项目输入和输出 | `tools/run_graspgenx_worker.py::main`，`real_nero_grasp/graspgenx_integration.py::generate_graspgenx_candidates` |
| 配置与权重实际组合 | `third_party/GraspGenX/graspgenx/utils/checkpoint_io.py::load_model_cfg` |
| 采样预算/重复生成 | `third_party/GraspGenX/graspgenx/grasp_server.py::GraspGenXSampler.run_inference/sample` |
| 生成器→判别器 | `third_party/GraspGenX/graspgenx/models/grasp_gen.py::GraspGen.forward` |
| 条件编码与训练 | `third_party/GraspGenX/graspgenx/models/generator.py::GraspGenGenerator.forward_train`，条件拼接约544行 |
| 去噪推理 | 同文件`forward_inference`约615行，条件约782行，时间循环约792行，噪声预测约830行 |
| 噪声网络结构 | 同文件`DiffusionNoisePredictionNet`约979行 |
| 抓姿评分 | `third_party/GraspGenX/graspgenx/models/discriminator.py`，特征拼接/评分约480行 |
| 旋转与位置表示 | `third_party/GraspGenX/graspgenx/utils/transformations.py::matrix_to_rt/rt_to_matrix`约511/536行 |
| 夹爪扫掠体与资产 | `grasp_server.py::load_gripper_input`、`graspgenx/x_grippers.py`、`assets/x_grippers/nero_2f_100/` |
| 接触推进与TCP映射 | `real_nero_grasp/graspgenx_integration.py::canonical_to_tcp`及候选适配 |
| 姿态/深度修正 | `real_nero_grasp/nero_refinement.py::orientation_variants/geometry_variants/refine_failed_candidates` |
| 实测几何/质量排序 | `real_nero_grasp/grasp_candidates.py` |
| 完整路线与IK | `real_nero_grasp/grasp_planner.py::annotate_grasp_candidate_workflow_preflight`、`motion_planning.py`、`ik_solver.py`、`collision.py` |
| 训练与数据格式 | `third_party/GraspGenX/scripts/train_xgrasp.py`、`graspgenx/dataset/`；需核对标签/数据加载，不只看优化器 |
| 离线工具 | `tools/replay_nero_refinement.py`、`tools/replay_active_grasp_feedback.py`、`tools/compare_genx_proposal_inputs.py` |

行号为整理时定位提示，修改后以符号名搜索。不同离线工具覆盖的任务和支持输入不同：`replay_nero_refinement.py`当前脚本明确拒绝直接重跑MGPC模式，不能不看参数就用它复现G/H。

“融合到GenX”可以在讨论时分别指：增加/改变条件表示与训练、改变去噪采样、扩展判别评分、联合少量修正预测等。它们改变的对象、监督与计算成本不同；本文没有预选其中之一。改变最终排序本身不改变候选空间；改采样可保持原权重；条件维度与原权重不兼容时还需要训练设计。这些是术语边界，不是路线推荐。

<a id="src-genx-analysis-handoff-20261111--11-环境与本地版本避免另一台机器拿错实现"></a>

#### 11. 环境与本地版本：避免另一台机器拿错实现

- 本地GenX git HEAD：`b9429097728cb1c430dd78b92edf17ba318aad03`。读取时`git status --short`有 `M scripts/demo_object_pc.py`、`?? assets/x_grippers/`；自定义Nero资产不是只clone官方仓库就有的内容。
- 当前worker使用 `P/third_party/GraspGenX/.venv/bin/python`；静态包信息：Python3.11.14、torch2.6.0+cu126、diffusers0.11.1、omegaconf2.4.1rc1、numpy1.26.4。版本来自本次环境元数据，不保证就是11月1日实验时的全部版本。
- `.venv/bin/python`是指向`/home/yx/.local/share/uv/python/cpython-3.11.14-linux-x86_64-gnu/bin/python3.11`的符号链接，不能假定直接拷虚拟环境到另一台机器仍可用。依赖声明参考本地`third_party/GraspGenX/pyproject.toml`，实际安装版本与声明范围分开核对。
- 11月9日模型实验记录设备为RTX4060 Laptop GPU。本轮只读`nvidia-smi`未能与驱动通信，**没有在本轮重新验证GPU推理/训练**；不将此输出解释成显卡坏了，也不把历史设备名当另一台电脑的资源配置。
- 当前默认IK还依赖TRAC-IK及对应机器人URDF；重跑几何/规划需要的环境不只GenX虚拟环境。读取NPY/JSON和网络源码则可独立进行。
- 配置/请求/日志含原机绝对路径，移动后需要做路径映射；坐标矩阵、单位和标定内容不因改文件路径而改变。

整理时的几个源码/配置SHA256，可用于判断后来是否改过：

```text
tools/run_graspgenx_worker.py
0b838571d952dc2a9029fafa3d7f693cc5986f7608c019b5181420d735375fb7
real_nero_grasp/nero_refinement.py
6de73d9b9d883de70b9330225b93d7af15c51776669ba1106dd1553550b77b1c
third_party/GraspGenX/graspgenx/models/generator.py
e42f3b4d9356ba23211159d98029b9bfc26c67ce3d99e918b5127307172c7f3c
release/gen/config.yaml
16aedbdc23441a1db818261b865f55bd71451d6224fc514615e0d1ab744b7dcb
release/dis/config.yaml
43cf8ea0ade67d938040bde0df318b3f4c9c19e4f88d97052dc175df2c28c8e7
```

旧实验的源码如已变化，不由当前工作区替代历史事实；11月9日live批次有自己的源码哈希。已有哈希不是完整历史源码备份。

<a id="src-genx-analysis-handoff-20261111--12-继续讨论时尚待回答的问题"></a>

#### 12. 继续讨论时尚待回答的问题

1. 用户所说“更好执行”的具体目标如何定义：原生通过率、少修正、完整路线代价、少转腕、接触深度、真实保持、总时间，分别怎样量化？
2. 失败主要受输入几何/形状假设、姿态分布、IK分支、路线预算、坐标/CAD一致性中哪些因素影响？现有资料能区分到哪一步？
3. 需要模型知道哪些信息：场景、q、夹爪、任务目标、实测/预测来源；这些信息在哪个坐标、哪个时刻可用？
4. 原始候选与修正后的结果是否能构成合适的监督？未试、超时、多解和实物失败如何处理？
5. 如果在去噪内部评价，哪些代价足够便宜，中间含噪抓姿怎样解释，是否需要预计干净抓姿？总计算量怎样计入？
6. 如果修改条件网络/训练，能够取得哪些训练数据、适配哪些已有参数、怎样设损失与对照？本轮不预先排除训练，也不假定可立即完整复现。
7. 新方法的差异在哪里，如何与原GenX＋当前Nero处理、简单规则/停止策略及相关工作比较？哪些变化是配置、哪些是新的方法机制？

<a id="src-genx-analysis-handoff-20261111--13-给另一台电脑另一位讨论者的开场材料"></a>

#### 13. 给另一台电脑/另一位讨论者的开场材料

```text
请先阅读 GENX_ANALYSIS_HANDOFF_20261111.md 和 GENX_DATA_PATH_INDEX_20261111.csv。
这是whole-grasp工程的GenX分析任务，原根目录为/home/yx/yx/panda_ws/src/whole-grasp。
我对扩散和GenX还不熟悉，需要先解释结构、输入输出和数据字段。
现象是原始候选后面常有较长姿态/深度修正及IK/完整路线搜索。
我希望研究把执行要求更早融入GenX，使输出更符合实际执行，减少后处理计算，并形成有依据的论文贡献。
这次先依据资料分析，不把外部排序器、修正网络或采样引导预定为答案。
请区分历史D435与当前奥比、原始资产抓姿与最终TCP、路径通过与真实抓取保持。
缺哪个字段先指出其作用、现有来源及缺失，再讨论需要补什么数据。
其他MGPC/NBV/跨视角和递送目标保留，但这次重点是GenX；不要启动机械臂或自动改运行参数。
```

<a id="src-genx-analysis-handoff-20261111--14-原始阅读资料与已有项目文档"></a>

#### 14. 原始阅读资料与已有项目文档

| 资料 | 用来查什么 |
| --- | --- |
| [GraspGen-X原论文](https://arxiv.org/abs/2606.00998)、[官方项目](https://graspgenx.github.io/)、[官方代码](https://github.com/NVlabs/GraspGenX) | 原问题、夹爪条件、结构、数据与实验；实际本地版本另见§11 |
| [DDPM](https://arxiv.org/abs/2006.11239) | 扩散训练加噪、噪声预测、反向采样的基础概念 |
| [Grasp Diffusion Network](https://arxiv.org/abs/2412.08398) | 部分点云条件、旋转/位置扩散及推理约束的另一条已有路线 |
| [GraRe，2026预印本](https://arxiv.org/abs/2608.00946) | 冻结抓取器后重排已经有哪些工作，避免把通用重排本身当新颖性 |
| [Steer2Grasp，2026预印本](https://arxiv.org/abs/2609.33546) | 冻结扩散、部署奖励与粒子重采样路线 |
| [Grounding Generative Policies in Physics，2026预印本](https://arxiv.org/abs/2606.24208) | 把物理/执行约束放入推理优化的路线 |
| [GENX_NBV_DISCUSSION_20261104.md](#src-genx-nbv-discussion-20261104) | 既有网络、坐标和流程说明，注意历史配置 |
| [GENX_PRACTICAL_LITERATURE_20261105.md](../docs/LITERATURE_REVIEW.md#src-genx-practical-literature-20261105) | 先前工期约束下的候选路线；其中“优先某方案”是历史建议，不是用户已选择 |
| [推理侧与AnyGrasp核查](#src-genx-inference-anygrasp-20261108) | 网络/推理/外部评价的术语和SDK边界 |
| [11月9日修正耗时审查](#src-grasp-refinement-latency-review-20261109) | 历史耗时、停止策略和标签边界的核查 |

这份材料的完成范围是：给出可核查现象、基础解释、源码入口和原始数据位置。尚未完成新算法设计、训练数据清洗、改网实验或创新性定论。


</details>

<details>
<summary>候选修正耗时与“先训练修正网络”建议核查（原记录）</summary>

<a id="src-grasp-refinement-latency-review-20261109"></a>

### 候选修正耗时与“先训练修正网络”建议核查

原文件：`research/GRASP_REFINEMENT_LATENCY_REVIEW_20261109.md`。记录日期、结论和证据范围按原文保留。

<a id="src-grasp-refinement-latency-review-20261109--候选修正耗时与先训练修正网络建议核查"></a>


日期：2026-11-09。[T04](GENX_EXECUTION.md)、[总入口](../RESEARCH_STATUS.md)。用户转述旧八组耗时与轻量修正网络建议，要求客观判断。本轮仅阅读源码、重算历史记录及核查论文；未执行规划回放、模型训练、算法/参数修改或硬件操作。

<a id="src-grasp-refinement-latency-review-20261109--1-核实的事实"></a>

#### 1. 核实的事实

读取 [trials.csv](../artifacts/ablation_20261101/trials.csv) 指向的六份原始 `nero_refinement.json`、对应 `experiment_result.json` 与规划工作进程记录：

| 记录 | 修正总尝试 | 通过的尝试序号 | 通过数 | 最终选择 |
| --- | ---: | --- | ---: | --- |
| D1 | 26 | 无 | 0 | 无 |
| D2 | 17 | 1、6、17 | 3 | 第17次，候选3／tilt15 |
| G1 | 40 | 无 | 0 | 无 |
| G2 | 29 | 6、9 | 2 | 第9次，候选2／vertical_flip |
| H1 | 44 | 14 | 1 | 第14次，候选3／vertical_flip |
| H2 | 20 | 无 | 0 | 无 |

D/G/H 两次平均修正耗时分别为 **41.529／52.237／48.229秒**，与用户所贴41.5／52.2／48.2吻合。按抓取规划阶段筛选工作进程记录，G1/H1为 **885／890次IK请求**，不是整轮会话全部IK。用户所贴“排除预览后的规划总耗时”未在本轮独立重建，因此七到八成是该估计口径下的比例，不能作为所有当前任务的精确耗时分解。

D组用GraspNet，G/H用GenX；瓶颈涉及共同Nero适配、候选顺序与规划搜索，不只属于GenX生成网络。

[当前修正代码](../real_nero_grasp/nero_refinement.py)：原生候选有完整路线时复用；否则枚举有限旋转族，先用接触/开口和CAD桌面筛选深度，再对少量修正版做IK/完整任务检查。**不是每个1毫米深度样本都重新计算完整路线。** `target_valid` 来自 `grasp_target_valid_plans`；[安全启动脚本](../scripts/run_grasp_safe.sh)默认转发环境变量 `GRASP_TARGET_VALID_PLANS`，未覆盖时为3。

当前 [collect_handover_shadow.sh](../scripts/collect_handover_shadow.sh) 全流程分支复用该安全入口，但明确 `--no-mgpc`，且使用当前奥比/外参。旧D/G/H均使用MGPC，不能直接把其时间占比套用到本轮交接采集。是否由环境变量覆盖停止目标还需以实际启动记录为准；本轮没有更改它。

<a id="src-grasp-refinement-latency-review-20261109--2-对建议的判断"></a>

#### 2. 对建议的判断

- **瓶颈描述有依据。** 修正及其完整检查确实是这些历史记录中的主要开销，适合作为优化目标。
- **把“轻量修正网络”直接定为第一选择，证据不足。** 找到方案后继续搜、每候选内搜索顺序、阶段性重复计算，都可能先通过明确策略改善；并未证明必须先预测新位姿。
- **第一个路径可行不能直接等同于同等质量。** D2第1次与最终第17次、G2第6次与最终第9次是不同抓法。H1虽最终使用唯一通过者，也没有每次尝试的独立墙钟数据，不能按14/44比例精确推算时间收益。提前停会改变选择池与潜在姿态/接触/路线质量，需离线对照。
- **末端姿态不是完整关节路线。** 同一TCP姿态可能有不同IK分支；某个分支贴近限位、有限搜索未找到或超时，不证明该抓姿物理不可行。学习标签需要区分“给定规划器与预算失败”和真实不可行。
- **修正通过只证明当前几何/规划模型下通过。** 它不是实物抓牢或最优抓姿的真值。坐标、点云、碰撞几何的误差不能由模仿现有标签自动修好。
- **修正网络仍有研究价值。** 现有有限姿态族/深度可作为候选动作空间，优先学哪个修正值得试，比在当前少量数据上直接回归任意唯一6D修正更可控。多假设输出有道理，但需要新数据和独立评价，不据此预先许诺加速。

<a id="src-grasp-refinement-latency-review-20261109--3-优先级建议尚未实施"></a>

#### 3. 优先级建议（尚未实施）

1. 对当前真实启动协议分段计时：采集/NBV、MGPC/GenX加载与推理、几何修正、IK/碰撞/路线、预览/确认及真实运动分别记录。规划提速与机械臂运动提速分开评价。
2. 固定输入、候选、地图、q、规划器/检查门槛，离线比较继续搜3条与找到首个满足实际使用资格者停止；记录候选质量、完整任务通过、耗时和退出原因，随后再做实物对照。不能只让最早路径通过者跳过接触证据。
3. 分配每候选及总预算，按失败原因安排后续候选。审查确实重复的请求再做复用；当前运动规划已有阶段缓存，不将“加缓存”当未经核查的空白功能。随q、场景、夹爪及检查配置变化，缓存结果不能无条件继承。
4. 若仍主要慢在排序，训练原候选/有限修正版本的执行评价器，输出少数优先修正版，再做完整验证。若候选空间本身缺乏好抓法，再考虑多假设修正头、扩大候选空间或扩散内引导；排序不创造缺失解。

停止资格要覆盖本次任务。当前 [11月9日输入对照](../artifacts/active_grasp_feedback_live_20261109/README.md) 已见“路线通过者”与“接触证据合格者”分离；其中试点已使用路径目标1、15秒修正预算，仍未得到同一候选的最终放行。不能认为改成1就解决全部瓶颈。该试点只验证到支撑释放路线，也不能写成完整递送通过。

<a id="src-grasp-refinement-latency-review-20261109--4-修正网络的监督与评价边界"></a>

#### 4. 修正网络的监督与评价边界

可记录 `(观测/场景、q、原抓姿、修正族/深度) → 指定预算内结果、计算代价、通过后的质量与失败阶段`。需要保留失败、超时、未检查和不同成功修正版；**未检查不标失败**。原搜索最先找到的通过版本不是唯一正确答案。

先比较解析修正规则、原有顺序、简单几何/关节排序和学习排序，按物体/场景/持物会话分组留出。历史几轮香蕉不能证明跨物体、跨q能力；当前输入表示变化也可能改变分布。总墙钟应计入模型加载、特征和推理，不能只报网络一次前向快。

部署网络输出还需完整验证，并保留预算受限回退/明确失败。改进目标是减少无效完整检查、提高等时间下找到合格方案的比例，同时维持实物抓取质量；不承诺无需规划的一次必成。

相关先例：[GraRe](https://arxiv.org/abs/2608.00946)研究冻结抓取器重排；[Steer2Grasp](https://arxiv.org/abs/2609.33546)研究冻结扩散的奖励重采样及局部修正；[Grounding Generative Policies in Physics](https://arxiv.org/abs/2606.24208)研究推理中约束优化。它们支持路线存在，不证明本工程修正网络成本更低或可直接复现。论文贡献需在具体执行/观测机制及对照中成立。


</details>

<details>
<summary>GenX 推理侧到底改哪里，以及 AnyGrasp 是否适合作为底座（原记录）</summary>

<a id="src-genx-inference-anygrasp-20261108"></a>

### GenX 推理侧到底改哪里，以及 AnyGrasp 是否适合作为底座

原文件：`research/GENX_INFERENCE_ANYGRASP_20261108.md`。记录日期、结论和证据范围按原文保留。

<a id="src-genx-inference-anygrasp-20261108--genx-推理侧到底改哪里以及-anygrasp-是否适合作为底座"></a>


日期：2026-11-08。[T04 专题](GENX_EXECUTION.md)、[研究总入口](../RESEARCH_STATUS.md)。

本轮核对官方仓库、AnyGrasp 论文及使用文档，并阅读本地 GenX 调用和去噪循环。只更新研究文档，没有安装 SDK、申请许可证、下载权重、训练网络、修改算法或运行硬件。此前 MGPC/NBV/跨视角、GenX、清障与递送目标继续保留；用户提出 AnyGrasp 是在比较可选底座，尚未决定切换。

<a id="src-genx-inference-anygrasp-20261108--1-先区分训练推理与网络扩展"></a>

#### 1. 先区分训练、推理与网络扩展

- **训练原生成器**：用数据和损失更新 GenX 参数，例如让新增场景/关节编码器真正参与噪声预测。
- **改推理算法**：保持原参数不变，改变部署时怎样采样、评价、分配预算、重采样或修正结果。
- **训练新增小网络**：原 GenX 冻结，用另外的数据训练执行评价器。这包含新网络训练，但不等于重训 GenX 主干。
- **修改输入数据处理**：改变实测/预测的构造、采样或筛选，也是部署流程变化；不自动构成 GenX 网络结构创新。

“GenX 只能推理、没有训练代码”不准确。[官方训练脚本](https://github.com/NVlabs/GraspGenX/blob/main/scripts/train_xgrasp.py) 存在；[官方 README](https://github.com/NVlabs/GraspGenX) 仍将完整训练数据列为待发布，并说明训练只在 Docker 测试。原始全数据不现成，不排除自建数据微调，但新增 q/场景条件需要相应数据和监督，本地未验证训练可运行。

<a id="src-genx-inference-anygrasp-20261108--2-当前工程中的入口"></a>

#### 2. 当前工程中的入口

| 位置 | 当前作用 | 可以研究的改动及边界 |
| --- | --- | --- |
| [run_graspgenx_worker.py](../tools/run_graspgenx_worker.py) | 去中心化目标点云，调用 `run_planner_on_object(..., planner="diffusion")`，还原平移，做桌面检查 | 控制候选数、分批生成、失败后追加预算、多输入候选池等；增大数量或切换现成 planner 是基线/配置变化，不能单独宣称新方法 |
| [grasp_candidates.py](../real_nero_grasp/grasp_candidates.py) 的 `recommend_grasp_candidate` 与 [grasp_workflow.py](../real_nero_grasp/grasp_workflow.py) | 接触/开口/路线检查和手工推荐 | 添加执行评价器；若目标是减少完整规划次数，应在昂贵完整检查前安排候选，不能全部检查后才声称省下规划时间 |
| [nero_refinement.py](../real_nero_grasp/nero_refinement.py) | 原候选没有完整有效路线时搜索有限姿态/深度变体 | 已有输出后修正；接触推进、翻转或局部调整不等于改去噪网络 |
| [generator.py](../third_party/GraspGenX/graspgenx/models/generator.py) 的 `forward_inference` | `for k in timesteps` 内预测噪声，调用位置/旋转 scheduler 更新抓姿 | 真正的扩散内引导位置：在指定步骤评价预计最终抓姿，重加权/重采样后继续去噪；或使用正确构造的可微代价引导 |
| [grasp_server.py](../third_party/GraspGenX/graspgenx/grasp_server.py) 与 [samplers/planner.py](../third_party/GraspGenX/graspgenx/samplers/planner.py) | 采样器封装及 planner 调度 | 若场景、q、证据要进内部采样循环，需沿 worker→sampler→generator 传入，不能只给外层请求增加字段 |

当前 `obs_embedding` 拼接物体与夹爪特征；原有权重没有学过任意新增的七轴 q。直接拼接新维度会破坏输入兼容性，也不会自动产生新条件能力。外部评价器使用 q，或推理代价使用 q，不需要假装原噪声预测网络已经学会该条件。

<a id="src-genx-inference-anygrasp-20261108--3-三类具体方案"></a>

#### 3. 三类具体方案

<a id="src-genx-inference-anygrasp-20261108--a-最容易理解生成后重排"></a>

##### A. 最容易理解：生成后重排

```text
原 GenX 生成候选 g1...gN
→ 新评价器 C_phi(g, 场景, q, 观测支持) 排出检查顺序
→ 按顺序进行原有完整几何/路线验证
→ 选择通过且质量合格的抓姿
```

例如两个候选都能夹住香蕉：一个需要绕过障碍或贴近关节限位，另一个路线更容易完成；评价器希望更早检查后者。评价器可用解析几何规则，也可训练小 MLP/PointNet。离线规划结果可以监督指定预算下的规划通过率/路线代价，不等于真实抓牢概率，不强制使用强化学习。

边界：只调整候选顺序，不产生原池里不存在的方向。要与当前手工评分、原 GenX 分数和简单几何代价比较；按场景/物体分组测试。[GraRe（2026 预印本）](https://arxiv.org/abs/2608.00946) 已研究冻结抓取器的学习重排，“加一个排序网络”本身不能直接作为新颖性主张。

<a id="src-genx-inference-anygrasp-20261108--b-改生成过程扩散中反馈"></a>

##### B. 改生成过程：扩散中反馈

```text
多组随机初始抓姿
→ 原 GenX 去噪若干步
→ 估计各组最终可能形成的抓姿
→ 按碰撞/可达性/观测证据等评价重加权和重采样
→ 使用原 GenX 继续去噪
→ 最终候选进入完整验证
```

例如在后段发现多数组朝向障碍一侧，另一组接近方向有空间，就把后续采样资源更多分配给后者。原网络权重不变，输出分布可以改变。该例用于解释机制，不保证可以恢复任何原模型完全缺失的抓取模式。

实施注意：

- 本地 scheduler 有 `pred_original_sample`，可作为预计干净抓姿的构造来源；不能把任意早期噪声姿态当真实抓姿算接触，再用强硬阈值删除全部样本。
- 当前主要接口含 `torch.inference_mode()` 和 `torch.no_grad()`。无梯度重采样可以避开可微 IK，但若用梯度引导，需处理调用边界；冻结权重和禁止输入梯度是不同的事。
- 旋转、位置使用不同 scheduler 的情况下，样本及关联状态必须一致重采样，保持合法旋转和多样性。完整规划不能无预算地放在每个粒子每一步中。
- 内部坐标基于目标中心化；场景、桌面和机器人几何要转换到一致坐标。原 worker 在输出后加回中心平移；不能直接拿基坐标障碍与中心化抓姿比较。
- 评价器若只学过最终候选，对中间预测是否适用需单独验证。未知/预测区域不是已知自由空间。

[Steer2Grasp（2026 预印本）](https://arxiv.org/abs/2609.33546) 已有冻结扩散、部署奖励及粒子重采样路线。这里说明改法和可行入口，不把迁移到 GenX 自动认定创新；未来差异可能围绕观测证据、完整任务执行和 NBV 反馈，需要与相关方法比较。

<a id="src-genx-inference-anygrasp-20261108--c-新条件进入原噪声预测网络"></a>

##### C. 新条件进入原噪声预测网络

若要求“GenX 本体直接读取场景、机械臂状态并生成抓姿”，需改条件编码/融合并训练或微调相应模块。这是网络/训练路线，数据成本另算；不能靠推理时多传一个 q 参数完成。训练新增评价器可作为有网络改进的另一种实现，但论文命名需要准确。

<a id="src-genx-inference-anygrasp-20261108--4-anygrasp-的定位与公开程度"></a>

#### 4. AnyGrasp 的定位与公开程度

[AnyGrasp 论文，T-RO 2023](https://arxiv.org/abs/2212.08333) 的几何处理模块明确基于 GSNet/Graspness，并增加稳定性相关预测；还设计时序关联模块以跟踪抓姿。因此可理解为同团队沿 GraspNet/Graspness 路线发展的后续方法，不应将它等同于完整开源、可直接改训的 `graspnet-baseline`。论文结构也不能直接证明 2026 更新 SDK 的全部内部细节。

[官方 SDK README](https://github.com/graspnet/anygrasp_sdk) 明确因知识产权原因只提供需许可的 SDK 库；[检测说明](https://github.com/graspnet/anygrasp_sdk/blob/main/grasp_detection/README.md) 使用 `gsnet.so`，[注册说明](https://github.com/graspnet/anygrasp_sdk/blob/main/license_registration/README.md) 需要机器特征 ID。公开仓库有示例和部分算子，不等于核心模型训练实现开放。当前公开包不适合作为直接添加网络层、修改损失并重训的底座。

按 2026-07 更新后的 [USAGE.md](https://github.com/graspnet/anygrasp_sdk/blob/main/grasp_detection/USAGE.md)：

- 检测接口为 `create_detector(config)` 和 `detector.get_grasp(points, optional_params)`；输入米单位相机坐标 Nx3 点云，输出 `graspnetAPI.GraspGroup`，含位姿、开口、插入深度、分数等。
- 现成支持 `region_steering`（与输入点一一对应的区域掩膜）、`approach_steering` 和 `approach_thresh`。调用这些控制属于使用已有能力；不能作为自研模块创新。
- 检测只传 XYZ；示例颜色用于显示。论文中的跟踪模块与检测接口分开，不应混为一个模型调用。
- 7-DoF 抓取指位姿六维加夹爪开口，不是返回七轴关节轨迹。SDK 的宽度/高度配置不是 GenX 式任意夹爪形态条件化，也不能替代本工程 Nero CAD/TCP 和完整路线检查。
- 输入融合点云可作为待测集成方式，但精度、遮挡鲁棒性和本机时延需实测；论文其他机器人结果不能直接外推到当前奥比/Nero。若输入只有目标点，不能依赖 SDK 对输入点云的碰撞过滤覆盖未输入的环境。

<a id="src-genx-inference-anygrasp-20261108--5-选择建议"></a>

#### 5. 选择建议

| 目标 | 更合适的选择 | 理由与限制 |
| --- | --- | --- |
| 增加有代表性的抓取对照 | 评估 AnyGrasp | 已有成熟方法与 SDK；需要许可证、依赖适配和本地验证，不承诺优于当前 GenX |
| 修改扩散采样、加入部署时执行约束 | 继续研究 GenX | 源码可读，内部采样可改；先区分候选覆盖不足与排序问题，不用不可解释地改参数来凑创新 |
| 直接修改网络层/损失并在公开基准训练 | 优先评估 [EconomicGrasp 官方实现](https://github.com/iSEE-Laboratory/EconomicGrasp)；已有 GraspNet-baseline 也可作起点 | 有公开模型、训练、评测与权重说明，仍有算子编译和数据处理成本；不能把作者报告训练时长当本机承诺 |

近期建议保留已经接入的 GenX，先盘点固定候选池能否给出可行抓法，再选重排或内部采样试点。AnyGrasp 可作为新增对照候选，尚不建议为了“更容易改网络”切换过去。若网络主干改造是明确要求，应单独比较开放训练底座，不能将闭源 SDK 包装成可训练架构。此前主动感知、MGPC、清障和交接工作均不因本轮比较而取消。


</details>

<details>
<summary>和老师讨论用：GenX 改网、NBV 与跨视角点云融合的逻辑（原记录）</summary>

<a id="src-genx-nbv-discussion-20261104"></a>

### 和老师讨论用：GenX 改网、NBV 与跨视角点云融合的逻辑

原文件：`GENX_NBV_DISCUSSION_20261104.md`。记录日期、结论和证据范围按原文保留。

<a id="src-genx-nbv-discussion-20261104--和老师讨论用genx-改网nbv-与跨视角点云融合的逻辑"></a>


核对日期：2026-11-04。以下将本地已有实现和拟研究方案分开说明。拟研究网络尚未实现、训练或验证。

2026-11-05 更新：加入完整场景/状态条件并训练生成器的成本较高。根据时间紧的约束，当前实施优先级调整为冻结 GenX、离线规划监督的小评价网络，以及可选的推理侧引导；详见 [短期路线与新文献](../docs/LITERATURE_REVIEW.md#src-genx-practical-literature-20261105)。下文完整改网结构保留为长期方案。

一句话：NBV 决定接下来从哪里看，融合整合已经看见的信息，抓取网络提出夹爪应该放在哪里及怎样朝向，运动规划器求机械臂怎样到达并完成后续动作。四者可以组成闭环。

**先分清四种“姿态/状态”**

| 名称 | 含义 | 例子 |
| --- | --- | --- |
| 相机位姿 | 相机在哪里、朝哪里看 | 下一次侧视观察的位置与朝向 |
| 抓取位姿 | 夹爪抓取时的位置和朝向 | 抓香蕉中段、夹指沿哪个方向闭合 |
| 机械臂关节配置 q | 各关节当前转到多少角度 | 当前腕部、肘部和其余关节配置 |
| 夹爪形态与闭合运动 | 手指形状、开口及闭合时经过的空间 | Nero 手指长度、最大开口、闭合扫掠体 |

GenX 的“跨 embodiment”重点是夹爪适配。其夹爪表示不等于整条机械臂的实时关节状态。GraspNet 的 300 个 view 是候选夹爪接近方向，不是相机要采集的 300 个观察视角，与 NBV 中的 view 含义不同。

**一、原版 GenX 在做什么**

模型主要分为物体编码器、夹爪编码器、扩散抓姿生成器和抓姿判别器。

```mermaid
flowchart LR
    P[目标物体点云] --> EP[点云编码器]
    H[夹爪扫掠体表示] --> EH[夹爪编码器]
    EP --> D[条件扩散生成器]
    EH --> D
    Z[随机初值与扩散步] --> D
    D --> G[多组抓取位姿]
    G --> S[判别器评分]
    EP --> S
    EH --> S
    S --> O[抓姿与分数]
```

点云编码器将形状转成网络可处理的特征向量。夹爪编码器将完全张开、半张开两种扫掠体的尺寸和中心位置编码成夹爪特征，原方法合计使用 12 维扫掠体参数。扩散生成器从带随机性的位姿表示出发，反复预测和去除噪声，生成多组可能的抓姿。判别器根据物体、夹爪和候选抓姿评估质量。[论文方法章节](https://arxiv.org/html/2606.00998v1)

本机 worker 读取 `release/gen` 的 diffusion 配置和 `release/dis` 的 discriminator 配置，不能只看 `scripts/config_xgrasp.yaml` 的模板默认值，也不能读取 gen 配置里未启用的 discriminator 块。

本地 release 的实际配置是：生成器和判别器均使用 `ptv3vanilla` 点云编码器、`sweep_volume_v2` 夹爪表示；物体和夹爪特征分别为 512 维。生成器配置 `attention=cat_attn`，训练/推理扩散步数配置为 20，位姿表示为 `r3_so3`。这些是本地权重的配置，不能推广为所有版本的 GenX 都只能使用这个结构。

面向调用者，当前输入是目标 Nx3 点云和指定夹爪资源，返回 K 个 4×4 抓取位姿矩阵以及 K 个分数；每个位姿表达 3D 位置和旋转。当前接口没有像本地 GraspNet 一样回归独立的连续开口宽度头，项目中的开口、推进和闭爪过程另行处理。随机初值和扩散步是模型采样过程中的量，不是额外传感器观测。

本地 `tools/run_graspgenx_worker.py` 将目标点云去中心化后调用 diffusion planner，再把中心加回生成姿态。其请求里虽然有 `T_base_camera`、桌面高度和预抓取距离，但这些值在网络推理后的桌面评估中使用，不是已经进入去噪器的网络条件。

官方 scene demo 会在分割的各个物体上推理，并过滤与场景冲突的候选；end2end 管线也包含运动规划。因此应准确地说当前核心生成调用缺少机械臂实时状态和显式障碍条件，不能说官方 GenX 系统从不考虑场景。[官方仓库](https://github.com/NVlabs/GraspGenX)

**二、它与本地 GraspNet 的区别**

| 项目 | 本地 GraspNet-baseline | 当前接入的 GenX |
| --- | --- | --- |
| 输入 | 当前入口主要是 XYZ 点云，原网络可处理场景点云，项目裁取目标作为提议输入 | 目标 XYZ 点云，加夹爪扫掠体条件 |
| 形状编码 | PointNet++ | 本地 release 使用 PointTransformerV3；代码有其他选择 |
| 生成方式 | 选种子点、预测接近方向、裁剪抓取局部区域，再预测角度/深度组合的质量及宽度 | 条件扩散反复去噪，采样抓取位姿，再用判别器评分 |
| 输出 | 多个抓姿、宽度、深度、质量分数等 | 多个抓姿及评分，当前适配层另行设置开口/推进 |
| 夹爪适配 | 原标注和预测参数围绕特定平行夹爪定义 | 显式编码夹爪，原工作重点之一是跨夹爪泛化 |
| 机械臂轨迹 | 需要另外求解 | 需要另外求解 |

本地 GraspNet 顺序为 `Pointnet2Backbone → ApproachNet → CloudCrop → OperationNet / ToleranceNet → pred_decode`；初始化的方向/角度/深度数为 300/12/4。这不是简单的一个“直接回归姿态”的单头网络。两者都能产生多个 6DoF 抓姿，区别在表示、监督、候选生成机制及夹爪条件。[GraspNet 官方实现](https://github.com/graspnet/graspnet-baseline)

**三、“加入关节状态和场景”究竟改哪里**

关节状态指抓取开始前机械臂各关节的当前角度。场景条件指桌面、邻近障碍、目标相对基座的位置等与执行有关的几何信息。它们要经过编码后作用于模型，不能只写进 JSON 请求文件。

原始形式可以概括为 `p(grasp | target, gripper)`，拟研究形式是 `p(grasp | target, scene, q_current, spatial_relation, gripper, observation_evidence)`。这里改变的是生成的条件分布，第一版输出仍是抓取位姿与评分，运动轨迹仍由规划器求解。

| 改动位置 | 具体做什么 | 为什么需要 |
| --- | --- | --- |
| 输入与编码分支 | 增加状态编码器；增加保留障碍空间结构的场景编码器 | 让网络获取执行所需条件 |
| 条件融合层与去噪器 | 将物体、夹爪、场景、状态特征融合，并在扩散步骤使用 | 从生成时偏向适合当前场景和机械臂配置的抓法 |
| 判别器 | 同步输入场景与状态，可分别预测夹持质量与可执行性 | 避免生成器提出新候选后，评分器仍只按旧目标排序 |
| 训练数据与目标 | 对不同 q、不同障碍布局提供对应的可行抓姿和代价监督 | 让新增条件有可学习的作用 |

这可以称为“条件编码与融合结构的修改，以及扩散生成/判别网络的条件化训练”。如果同时设计新的局部交互或条件注入机制，还会涉及内部结构改进。简单向量拼接是合理原型和实验基线，但其本身不保证创新性。

关节状态与目标几何必须处在可相互定位的表达中。当前目标点云去中心化后，还需输入目标相对基座的位置/位姿，或者把场景和机器人连杆转换到共同目标坐标系。相同居中形状在工作空间中不同位置可能有不同可达性，仅靠形状和 q 可能不足以确定答案。

同一场景，机械臂从不同起始配置出发，对同一抓姿的关节运动量、路径绕行和规划代价可能不同。场景里多放一个障碍，适合的接近方向也可能改变。网络希望学习这些条件对抓姿分布的影响。不能把“离当前末端近”直接等价为完整路径好，也不能由输入 q 推断已经保证全臂可执行。

**四、是不是把现在的后处理编进网络**

可以理解为把部分执行知识和偏好提前用于抓姿生成，但不会把现有后处理代码原样写进网络就得到可训练模型。

当前工程有三类操作，需要区别：

| 当前操作 | 新方案中如何处理 |
| --- | --- |
| 相机坐标转基座、夹爪坐标转 TCP、手眼变换 | 继续使用明确的几何计算；标定错误需要单独修复 |
| 候选姿态族、推进、居中搜索，以及接触/桌面排序 | 可提取训练监督，让网络直接提出更合适候选，研究能否减少搜索 |
| 完整 CAD 碰撞、IK、路径检查与运行反馈 | 继续验证网络结果；学习评分不会自动成为几何或执行保证 |

已有修正模块不是每次都改姿态：会先保留通过完整路线的原生候选；在没有原生可行路线时，才搜索姿态族和推进变体。新网络应与“原 GenX + 同样的修正与检查预算”比较，检验生成质量、可行候选覆盖、后处理工作量与总耗时。

如果只加入状态做最终排序，改的是评价网络；如果新增条件参与扩散去噪并改变候选采样，才是这里拟研究的条件生成器。二者可以同时做，并通过消融分开验证。

**五、NBV 和点云融合放在哪里**

NBV 输出下一次相机观察位姿或对应的观察动作；点云融合输出统一坐标下的目标与环境几何，并可携带来源和可靠性信息；条件 GenX 输出抓取位姿。它们各有任务。

```mermaid
flowchart TD
    A[当前 RGB-D 与相机位姿] --> B[跨视角点云配准和融合]
    B --> C[目标和环境表示、观测来源与可靠性]
    C --> D[改进的条件 GenX]
    Q[当前关节配置和机器人几何] --> D
    H[夹爪表示] --> D
    D --> E[抓姿候选、评分与证据评估]
    E --> F{执行或继续观察}
    F -->|继续观察| N[NBV 选择下一视角]
    C --> N
    Q --> N
    N --> M[机械臂移动相机并获取新观测]
    M --> A
    F -->|尝试执行| V[完整几何检查与运动规划]
    V --> X[抓取和后续动作]
```

这里有两层融合：几何融合负责把多帧点云对齐成可用的物理几何；特征融合负责让网络利用不同视角的信息。可以都研究，也可以先做一种；不能把当前 ICP/体素融合直接命名为新增 attention 网络，也不能因增加特征融合就忽略物理点云的配准质量。

本项目已经有 NBV 信息代理，包含 surface/contact/sweep/occlusion 等项和观察运动成本。其中接触区域主要是 PCA 代理，在正式抓取预测前使用。新 NBV 可以研究使用候选抓姿及其缺失证据来决定下一视角，但这属于拟新增闭环。

还需修正之前的一个前提：当前 `--active-restore-center` 默认启用，主流程检查观察恢复结果，多视角之后通常回到中心配置再进入抓取。因此“选了不同的最后视角，所以直接从不同 q 抓取”不是当前默认行为。

若保留回中心，NBV 仍可研究抓取相关信息收益和观察往返代价，条件 GenX 接收实际抓取前的中心 q。若未来研究从最后观察配置直接抓取，才需要把观察结束后的 q 和抓取代价一起优化，并重新设计、验证观察到抓取的过渡。这两个实验协议应明确区别，不能仅通过关闭一个参数声称已完成后者。

MGPC 可以作为补全先验接在目标表示中，也可以作为消融因素。它估计未见几何；跨视角融合整合真实观测；两者需要保留来源区别。

**六、为什么需要新的训练数据**

同一个物体点云，如果在不同 q 和障碍下总使用相同抓姿标签，网络没有充分理由学习新的条件。需要对同一场景采多个可行起始 q，改变障碍布局，用实际 Nero 模型生成候选的接触、碰撞、IK 和路线结果；规划超时应单列，不能直接充当物理不可达真值。

已有几何搜索可以产生弱监督，但它可能偏向现有规则，需要独立验证。GraspNet-1Billion 可提供公共抓取监督和多视角观测，不自带 Nero 从任意 q 到抓姿的路线代价标签。AP 用于离线抓姿质量，路径代价与真机保持成功需要另外评测。

建议由预训练 GenX 初始化，先训练新增条件分支并逐步微调相关网络，以减少对原有抓取能力的破坏。改输入不会自动带来增益，也不能从现有少量单物体记录推断已经具备足够训练数据。

**可直接向老师介绍的版本**

> 我目前的系统先做主动多视角采集和点云融合，再由 GraspNet 或 GenX 产生抓姿，最后通过几何修正和规划筛选获得可执行方案。我想研究三者的联系：NBV 获取抓取相关的新信息，跨视角融合形成带观测证据的目标和环境表示，再将场景几何、当前机械臂状态与夹爪表示共同输入改进的 GenX，使这些条件参与扩散抓姿生成和评分。希望在相同观察与规划预算下，提高可执行抓姿覆盖并减少后处理搜索。第一版保留完整运动规划，网络输出仍是抓姿。当前需要确定条件表达、变化条件下的训练标签，以及 NBV 是否保留回中心的执行协议。

以上是研究方案而非已经成立的新颖性结论。定题还需对照状态/场景条件生成、主动抓取、跨视角学习及抓取运动联合优化的相关工作。


</details>
