# Nero 真机对照交接

本分支供已配好 Nero、腕部 Orbbec、手眼标定和 GraspGenX 的实验机做配对验证。只运行下方自检和参数打印不会访问相机、机械臂或外部模型。真机效果待现场验证。旧命令的默认模型仍为 B0，历史 Ours 使用旧权重。

## 1　取得代码

在原工程先看 `git status --short`。有现场改动时保留原目录，另建工作树，切勿覆盖本机标定。以下命令在旧工程根目录执行。

```bash
git fetch origin experiment/view80-j15-20261218
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach ../whole_grasp_view80 FETCH_HEAD
cd ../whole_grasp_view80
git rev-parse HEAD
git lfs pull --include="third_party/GraspGenX/assets/x_grippers/nero_2f_100/**"
```

已有分支并且本地干净时也可以直接切换。新工作树不包含旧目录中被 Git 忽略的依赖。复用现场验证过的主 Python 环境、分割权重、标定与 GenX worker 环境。不要把另一台机器的关节起点或标定复制给当前设备。仓库包含新版 Adapter 推理权重，基础 GenX 权重、现场采集和驱动环境需现场提供。

若旧工程的 GenX 已正常工作，下列命令只在新目录中补齐本地资源。先把 OLD 改成已有工程根目录。脚本只恢复 SHA-256 和长度都匹配的 Nero LFS 指针文件。若已成功拉到网格，跳过恢复步骤。

```bash
OLD=/path/to/working/whole_grasp
GEN=third_party/GraspGenX
mkdir -p "$GEN/ext"
test -d "$OLD/$GEN/ext/graspgenx_checkpoints/release" && test ! -e "$GEN/ext/graspgenx_checkpoints" && ln -sT "$OLD/$GEN/ext/graspgenx_checkpoints" "$GEN/ext/graspgenx_checkpoints"
python scripts/check_view80.py --restore-nero-from "$OLD"
```

## 2　离线验收

在主环境运行。将 WORKER 设为现有 GenX Python 的绝对路径，后续现场命令也要使用相同的 `--graspgenx-python`。两个环境的依赖都要保留，主环境需要 PyTorch、Open3D 和 transforms3d。主机需有匹配的 CUDA 环境才能运行第二项。

```bash
WORKER="$OLD/third_party/GraspGenX/.venv/bin/python"
python scripts/check_view80.py
python scripts/check_view80.py --worker-python "$WORKER"
```

第一项校验 85 个候选机位、Adapter、Nero 100 mm CAD、GenX 源码、配置和 release 下的 gen/epoch_736.pth 与 dis/epoch_1056.pth。第二项用合成点云分别跑候选提议和桌面筛选后的最终排序。每次推理两轮，每轮 32 个原始候选，筛选后的保留数可以不同。测试覆盖推理和候选映射，现场的碰撞、IK、运动控制与标定仍须单独核验。遇到文件、哈希或依赖错误应先修复，勿绕过加载检查。

|实验参数|残差步|两轮残差 / J15 / 末段桌面保护次数|用途|
|---|---|---|---|
|View80|19 至 0|40 / 24 / 10|新版，使用当前实测关节的训练式 Adapter|
|B1Protected|关闭|0 / 24 / 10|同保护去掉 Adapter，主对照|
|A0|19 至 5|30 / 24 / 0|旧 Stage 1 权重与旧时序，比较整套升级|

三组共用 J15 的 16 至 5 步、桌面和轨迹安全检查。两组 Adapter 位置与旋转强度均为 0.5，B1Protected 固定为 0。A0 保留硬性桌面筛查。A0 与 View80 同时改变权重、残差时序和末段保护，不能用这两组单独归因。旧 B1 缺少末段保护。若需原生 GenX 基线可另外记录 B0，其选角与排序也有差别。

## 3　把实验参数带入现场命令

```bash
GROUP=View80
FLAGS=$(bash scripts/view80_flags.sh "$GROUP" 101) && mapfile -t EXPERIMENT_ARGS <<< "$FLAGS"
printf '%q ' "${EXPERIMENT_ARGS[@]}"
echo
```

以上只打印参数。操作员核对后，在现场已经验证的 `bash scripts/run_grasp_safe.sh` 抓取命令中，用 `"${EXPERIMENT_ARGS[@]}" --graspgenx-python "$WORKER"` 替换原有同名参数。删去旧 E3、Ours 和两个旧 lambda 手动覆盖项，不要重复传入。保留现场的目标、固件、相机、桌面、指尖、关节限位、预抓策略、视图数门槛、抓取预览和确认。使用 `--phase grasp`。不要同时启用原始采集、抓取反馈或仅桌面筛选模式。先核对姿态和轨迹预览，执行由现场操作员独立批准。离线自检不包含启动整套相机和控制器。

- **姿态生成**使用 worker 开始生成时读取的七轴反馈。补拍后用新的实测构型。View80 的额外六维 FK 特征在训练时关闭，保持同一设定。没有事后翻转夹爪或运动加分。目标抓姿按 GenX 原分、可见夹持深度、倾角和左右平衡排序。
- **补拍**用 5 mm 四状态图和 85 个实机机位。先对预抓做单种子 IK 快筛，最多用四个可达候选的接触区与走廊证据选角。几何和候选证据权重为 0.3 / 0.7。没有有效证据时回到几何选角，推理异常中止。快速检查不放行轨迹。按需停止服从现场最低视图数，若要求三视图则不足三张不能提前抓取。
- **清障**沿用现场开关和复核，新模式按规则选障碍，已观测的夹爪扫掠风险影响顺序。三组默认均不调用外部清障 VLM。仅经图像外发授权后可另做 `--experiment-vlm` 对照，模型只参与既有清障决策，不能代替运动安全审核。
- **部署边界**实机使用真实 IK、观测点云、实际预抓和路径复核。仿真专用轨迹预测、同帧回退和提前清障时机未直接移植。反向预抓搜索时，生成阶段使用零附加预抓距离，最终路径仍由实机规划器检查。

## 4　同场配对

每个场景复位物体与初始关节，保持同种子、同采样数、同视图预算、同净空与同重试上限。按 View80、B1Protected、A0 轮换首发组。记录所有失败和安全否决。先用无遮挡物体验证姿态和接触，再逐步加入侧挡和需移除的上层障碍。现场先复核指尖约 2.7 mm 差异、桌面平面、预抓距离和相机外参，避免直接套用仿真偏移。

保留每次的 Git 提交号、命令和本地输出。检查 `graspgenx/request.json`、`graspgenx/candidates.json` 中的 adapter、`experiment_rank.json`、`worker.log` 和 `sim_evidence_nbv_*/audit.json` 中的 candidate_evidence。区分补拍过程与最终规划。用真实反馈分别记录起点至最后视角、最后视角至抓取的 J7 变化及全轴行程。记录目标首抓持稳、最终成功、滑脱、抓空、清障、补拍数、安全否决和总耗时。轻推后仍持稳可记为成功并单独标注位移。不要用候选通过数替代实抓结果。

## 接取偏好

View80 的可选参数为 `--handover-tiebreak MIN_SCORE DELTA`。标准对照命令不带这个参数，默认关闭。两项均需显式提供 [0, 1] 内的有限值。尚未确定实验取值。启用后应作为单独的交接对照组记录。

只在 `--graspgenx-table-first` 的目标推荐阶段比较已经通过完整轨迹预检、持有计划的抓姿。先按既有 View80 优先分选出基准，记最高分为 Smax。这里 S 是 GenX 原分和可见稳定性（夹持深度、倾角、左右平衡）的综合分，不能解释为持稳概率。仅 S ≥ MIN_SCORE 且 Smax − S ≤ DELTA 的候选可参与接取偏好比较。没有满足条件的替代项时保留原推荐。分数下限只限制改选，不额外拒绝抓取。

对长轴清楚的目标，取可见目标点云在水平长轴上第 2.5 至 97.5 百分位的区间。用预检后的 TCP 将开爪 CAD 投影到同一轴上，优先选择夹爪投影外单侧留出长度更大的候选。长度相同时按原分和原索引决定。该估计不识别手柄，也不能确认人手可达或接取安全。轴不明确、几何不完整或近分候选含修正姿态时沿用原推荐。清障和指定候选编号不应用此策略，手动选择仍由操作者决定。

候选编号、原始分数、姿态、预检顺序与安全检查均保持原样。推荐行的 `handover_decision` 记录基准编号、门槛、改选状态与原因，完成比较时还有各候选的 `free_length_m`。没有改动生成阶段的 `experiment_rank.json`。离线测试见 [test_handover_preference.py](../tests/test_handover_preference.py)。
