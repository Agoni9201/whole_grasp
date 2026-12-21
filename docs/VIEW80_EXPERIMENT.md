# Nero 真机对照实验

## 1　选择实验组

在当前 whole-grasp 工作区根目录操作。各组共用本机标定、分割权重、相机配置、实机运动检查与 GenX worker 环境。以下自检和参数打印不连接相机或机械臂。新实验组的实机效果仍待现场验证。

- Orbbec 抓取实验或启用 `probabilistic_nbv`、`sim_evidence_nbv` 的抓取实验默认使用 GraspGenX + View80，位置和旋转强度各为 0.5。纯伺服、原始候选采集与抓取反馈模式保留原默认值。显式指定 `--genx-adapter-model E3` 可切回 E3，E1～E3 的默认强度各为 0.75。
- 常规 Orbbec + View80 抓取默认开启 `probabilistic_nbv`。沿用旧命令时移除显式的 `--active-view-strategy sim_evidence_nbv`。需要单视角时使用 `--no-active-view`，并移除依赖多视角的参数。
- View80 默认关闭 Nero 抓姿精修。沿用旧命令时移除 `--nero-grasp-refine`，或在其后加 `--no-nero-grasp-refine`。可用 `--nero-grasp-refine` 重新开启。反向预抓搜索由独立开关控制。
- 默认在首条抓取路线通过预检后停止搜索，后续持物路线仍须通过复核。开启 `--graspgenx-table-first` 时同样生效。安全启动脚本按命令行 `--grasp-target-valid-plans`、环境变量 `GRASP_TARGET_VALID_PLANS`、默认值 1 的顺序取值。
- 显式选择 `View80`、`B1Protected` 或 `A0` 时，使用对应的实验参数。第 3 节提供完整的参数替换方法。历史 `Ours` 仍使用其原有的对照权重。
- 原 E 系列模型包保存在 `genx_adapter/legacy/`。新实验权重由单独的清单校验。基础 GenX 权重、现场数据与驱动由本机提供。

## 2　离线验收

在主环境运行。将 WORKER 设为现有 GenX Python 的绝对路径，后续现场命令也要使用相同的 `--graspgenx-python`。两个环境的依赖都要保留，主环境需要 PyTorch、Open3D 和 transforms3d。主机需有匹配的 CUDA 环境才能运行第二项。

```bash
WORKER="$PWD/third_party/GraspGenX/.venv/bin/python"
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
- **补拍**默认由 View80 组使用 5 mm 概率体素场和 85 个候选机位，融合几何收益和抓取潜力。B1Protected、A0 参数脚本仍使用 `sim_evidence_nbv` 并开启精修。仅比较模型时，请在实验参数之后给三组显式指定相同的选角策略与精修开关。现场最低视图数和运动安全检查保持生效。
- **清障**沿用现场开关和复核，新模式按规则选障碍，已观测的夹爪扫掠风险影响顺序。三组默认均不调用外部清障 VLM。仅经图像外发授权后可另做 `--experiment-vlm` 对照，模型只参与既有清障决策，不能代替运动安全审核。
- **部署边界**实机使用真实 IK、观测点云、实际预抓和路径复核。仿真专用轨迹预测、同帧回退和提前清障时机未直接移植。反向预抓搜索时，生成阶段使用零附加预抓距离，最终路径仍由实机规划器检查。

## 4　同场配对

每个场景复位物体与初始关节，保持同种子、同采样数、同视图预算、同净空与同重试上限。按 View80、B1Protected、A0 轮换首发组。记录所有失败和安全否决。先用无遮挡物体验证姿态和接触，再逐步加入侧挡和需移除的上层障碍。现场先复核指尖约 2.7 mm 差异、桌面平面、预抓距离和相机外参，避免直接套用仿真偏移。

保留每次的 Git 提交号、命令和本地输出。检查 `graspgenx/request.json`、`graspgenx/candidates.json` 中的 adapter、`experiment_rank.json`、`worker.log` 和对应策略的 `probabilistic_nbv_*/audit.json` 或 `sim_evidence_nbv_*/audit.json`。区分补拍过程与最终规划。用真实反馈分别记录起点至最后视角、最后视角至抓取的 J7 变化及全轴行程。记录目标首抓持稳、最终成功、滑脱、抓空、清障、补拍数、安全否决和总耗时。轻推后仍持稳可记为成功并单独标注位移。不要用候选通过数替代实抓结果。
