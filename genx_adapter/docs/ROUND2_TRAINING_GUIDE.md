# 第二轮残差 Adapter 训练与去噪对照操作说明

2026-11-27 更新：E2/E3 当前配置关闭早停，固定训练300轮。已有 `outputs/round2/E2`、`outputs/round2/E3` 是此前分别在139轮、98轮停止的历史实验；新运行使用 `outputs/round2_full300/E2`、`outputs/round2_full300/E3`。下列命令由用户自行执行。原 GenX 与 Discriminator、编码器、694,662 参数的 FiLM Conditional ResMLP、551 维条件、6 维 r3_so3、双 Scheduler 和噪声残差监督保持原版本。全部操作在项目内完成，不使用第二个网络，不修改实机控制。

## 实验和数据

| 实验 | 数据与初始化 | 初始学习率 | 权重 |
|---|---|---:|---|
| E1 | 保留原48条的历史M1 | 原实验配置 | `genx_adapter/outputs/m1/adapter.pt`，只读 |
| E2 | 63条训练，从原网络零输出初始化 | 3e-4 | `genx_adapter/outputs/round2/E2/adapter.pt` |
| E3 | 相同63条，载入E1微调 | 1e-4 | `genx_adapter/outputs/round2/E3/adapter.pt` |

当前 manifest 为 `genx_adapter/outputs/clean_20261124/manifest.json`。训练63条/6场/8候选组，验证5条/1场/1候选组，测试1条/1场/1候选组。验证场景为萝卜 `2026-11-24_15-25-33_746901_p914895/scene_0001`；测试场景为番茄 `2026-11-24_16-10-02_318048_p932774/scene_0001`。同一场景、候选及其修正版本始终同集合。

E3 仅载入 E1 的 Adapter 参数，AdamW 从新的状态开始，不恢复旧优化器。E2/E3 都按固定验证损失选择 checkpoint，测试场景不会加入任何拟合。预检只核对测试归属与审计信息，不计算测试损失或任务结果。

## E3 启动等价检查修复记录

2026-11-24 的首次 E3 在 `prepare_scene` 中因最终位姿矩阵单个元素差 `1.0251998901367188e-5` 略超原 `1e-5` 阈值退出。当时尚未加载用于微调的 M1 Adapter，也未创建训练优化器，没有 E3 scalar、CSV 或权重。完整失败目录已归档到 `genx_adapter/outputs/round2_failed_starts/E3_20261124_210139`，可使用本文原命令重新创建 `round2/E3`。E1 与 E2 权重哈希均已核对保持不变。

当前 PTv3 使用的 `scatter_reduce_` 在 CUDA 上可能非确定；这与两次独立编码前向的微小差异相符，首次报错的精确运行轨迹未保存。修复在 Adapter 融合处逐步强制残差为零、原噪声预测完全不变，并检查初始噪声和20步调用顺序。最终输出仍优先使用原 `atol=1e-5, rtol=0`。仅当 CUDA 超出原阈值时，额外执行两次关闭 Adapter 的原模型前向，比较原模型自身的波动。允许范围最多为测得原模型波动的2倍，同时受绝对 `5e-5` 硬上限约束；无法解释的差异仍报错。该校准不改变模型、Scheduler 或训练目标。

修复后的 GPU 只读复核覆盖全部7个训练/验证场景、140次零融合，全部在原 `1e-5` 阈值内通过。最大位姿矩阵元素差 `1.3486e-6`，最大原评分差 `1.6689e-6`，冻结模型前后哈希一致、优化步数0。24项回归测试通过，包括非零残差、无法由原模型重复波动解释的差异、硬上限及非有限值的拒绝检查。此次实测未触发 CUDA 校准分支，该分支由单元测试覆盖。

复核产物为 `round2/zero_parity_fix_cuda.json`、`round2/zero_parity_fix_summary.json` 和 `round2/zero_parity_fix_tests.log`。训练启动过程现在会逐场打印准备状态，并将已完成的等价检查写入 `startup_parity.json`。如需自行只复核、不训练，可指定新的报告文件名。

```bash
genx_adapter/.venv-m0/bin/python -m genx_adapter.verify_zero_adapter \
  --device cuda --output genx_adapter/outputs/round2/zero_parity_user_check.json
```

## 先检查配置

从项目根目录运行，Python 使用现有项目内虚拟环境。

```bash
cd /home/yxdw/project
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

genx_adapter/.venv-m0/bin/python -m genx_adapter.round2 check \
  --output genx_adapter/outputs/round2

genx_adapter/.venv-m0/bin/python -m genx_adapter.train \
  --config genx_adapter/configs/round2_e2.yaml --print-config

genx_adapter/.venv-m0/bin/python -m genx_adapter.train \
  --config genx_adapter/configs/round2_e3.yaml --print-config
```

这三条命令不训练，不运行完整去噪。预检报告保存在 `round2/preflight.json`，记录实际 manifest、索引、E1 的 SHA256、集合统计和参数量。训练入口也会在加载 GenX 前检查当前划分。

参数在 [round2_e2.yaml](../configs/round2_e2.yaml) 与 [round2_e3.yaml](../configs/round2_e3.yaml) 修改，命令行同名参数优先。

| 配置项 | 初始值 | 说明 |
|---|---:|---|
| `training.lr` | E2 0.0003 / E3 0.0001 | AdamW 初始学习率 |
| `training.batch_size` | 8 | 混合场景批次；每个 epoch 遍历63个目标，8次更新，最后批次7条 |
| `training.epochs` | 300 | 固定完成300轮训练；第0轮仅记录初始化验证结果 |
| `training.early_stopping_patience` | 0 | 关闭早停，验证损失不再决定提前结束 |
| `training.lr_scheduler` | `plateau` | 按固定验证总损失执行 ReduceLROnPlateau；`none`关闭 |
| `training.lr_patience` | 10 | PyTorch patience 语义，连续超过10轮未改善时衰减 |
| `training.lr_factor` | 0.5 | 每次衰减乘数 |
| `training.min_lr` | 0.000001 | 最低学习率 |
| `training.weight_decay` | 0.0001 | AdamW weight decay |
| `training.grad_clip` | 1.0 | 梯度L2裁剪阈值，日志记录裁剪前范数 |
| `training.position_weight` / `rotation_weight` | 1 / 1 | 两个三维分支的 MSE 权重 |
| `training.seed` | 42 | 初始化、训练采样以及固定验证库的共同种子基准 |
| `init_weights` | 仅E3设置 | E1路径，改变后应视作另一个实验 |

原 `overfit_steps` 是旧入口的兼容字段，本轮 `stage: experiment` 不执行过拟合阶段、两折或后续全量重拟合。

## 启动训练

先运行 E2，结束后再运行 E3，避免两项同时占用GPU。以下两条才会启动训练。

```bash
genx_adapter/.venv-m0/bin/python -u -m genx_adapter.train \
  --config genx_adapter/configs/round2_e2.yaml \
  --epochs 300 --early-stopping-patience 0 \
  --output genx_adapter/outputs/round2_full300/E2

genx_adapter/.venv-m0/bin/python -u -m genx_adapter.train \
  --config genx_adapter/configs/round2_e3.yaml \
  --epochs 300 --early-stopping-patience 0 \
  --output genx_adapter/outputs/round2_full300/E3
```

每次实验输出目录必须是新目录，程序拒绝覆盖已有训练目录。如果重新开始一轮实验，请同时更换 E2/E3 输出目录以及后续生成命令中的权重路径。E1和历史M1/M2/M3产物不会被覆盖。

以上命令重新进行各自的300轮实验：E2从零输出初始化开始，E3仍从历史M1权重开始微调，并非接续历史第139轮/98轮的优化器状态。保留验证最优的 `validation_best.pt` 和第300轮的 `validation_last.pt`；`adapter.pt` 仍导出验证最优参数。学习率衰减继续启用，它只降低学习率，不会停止训练。

每次训练更新重新随机采样 t 和高斯噪声，沿用原两个 Scheduler 分别对位置和旋转加噪。训练目标始终为 `eps_target - eps_GenX`，不使用人工位姿差替代噪声残差。原编码器提供真实冻结特征，混合场景批次按每条姿态索引对应的物体/夹爪嵌入及几何条件。

验证库由5条验证目标各覆盖20个时间步，每个目标/时步固定一份噪声，共100个输入。E2/E3使用相同种子342构建该库，不随epoch刷新。第0轮记录初始化验证误差，也允许成为最佳轮次。E3第0轮等于E1在该验证库上的噪声残差基线。

## 看 loss 与导出曲线

优先使用中文概览，实验名称和指标标题均使用中文，只展示15个汇总指标；原始305个细分指标仍保留在原日志中。该命令只读已有事件文件，持续同步新曲线，并在独立端口启动TensorBoard，不会启动或重跑训练。

```bash
cd /home/yxdw/project
genx_adapter/.venv-m0/bin/python -m genx_adapter.tensorboard_zh --serve
```

打开 `http://127.0.0.1:6007`，侧边栏显示 `E2_从零训练`、`E3_原M1微调`。在 `SCALARS` 中展开 `01_主要误差`，先看训练/验证总损失、位置MSE、旋转MSE。也可打开 `CUSTOM SCALARS`，在同一图内对照训练与验证。TensorBoard自身的按钮和设置仍是原界面英文，本工具中文化实验名称、指标分类、图表标题和状态说明。

横轴 Step 在本项目表示 epoch，不是原20步扩散的时间步；深色线为平滑结果，浅色线为原始记录，不表示E2和E3。先把右侧 `Smoothing` 调成0，查看原始曲线，再视需要设为0.2。`Filter runs` 是筛选实验，`Filter tags` 是筛选指标，右侧 `Horizontal Axis` 是横轴，`Smoothing` 是平滑系数。

如果E3只有事件文件却尚未写入scalar，它会显示为“尚无训练指标”，不能凭空绘制E3曲线。此时勾选E3不会增加曲线，应查看E3终端是否仍在准备模型或已经报错。取消E2后若仍看到标为E2的曲线，可切到 `SCALARS` 并强制刷新网页（Ctrl+Shift+R）；现有证据不足以确定原页面未应用筛选的原因。

概览日志保存在 `genx_adapter/outputs/round2_zh`，与原始日志分离，重复同步不重复追加已存在的点。直接运行不带 `--serve` 的命令可生成当前快照，带 `--watch` 只同步日志，默认每5秒检查更新。按Ctrl+C退出只关闭此工具启动的TensorBoard。

以下是保留全部原始指标的英文界面入口。

另开终端运行。

```bash
cd /home/yxdw/project
genx_adapter/.venv-m0/bin/tensorboard \
  --logdir genx_adapter/outputs/round2 --host 127.0.0.1 --port 6006
```

浏览器访问 `http://127.0.0.1:6006`。主曲线为 `validation/train_loss`、`validation/val_loss`，位置/旋转对应 `train_position_mse`、`val_position_mse`、`train_rotation_mse`、`val_rotation_mse`。范数为 `train_residual_l2`、`val_residual_l2`、`train_base_noise_l2`、`val_base_noise_l2`，均是每条6维向量的L2范数均值。`learning_rate`为本轮实际使用值，`next_learning_rate`为验证后更新、下一轮使用的值。

若只看原页面的六条主要损失，在顶部 `Filter tags (regex)` 输入 `^validation/(train_loss|val_loss|train_position_mse|val_position_mse|train_rotation_mse|val_rotation_mse)$`。截图中的 `validation/train/by_timestep/2/loss` 是训练时步t=2被采样到的部分数据的误差，不是整个训练集总损失。

分组指标在 `validation/train/...`、`validation/validation/...` 下的 `by_scene`、`by_candidate` 和 `by_timestep`。每组保存样本数、总损失、位置/旋转MSE和两种范数。训练时步是随机采样的，因此训练分组的每轮覆盖会变化。固定验证库覆盖全部20个时步，适合比较误差随训练的变化。

终端每轮输出 train/val 总损失和位置/旋转分项。CSV逐轮落盘，可直接查看。训练完成自动生成三张图，训练过程中也可手动重画已有日志。

```bash
tail -f genx_adapter/outputs/round2/E2/validation.csv

genx_adapter/.venv-m0/bin/python genx_adapter/scripts/plot_m1.py \
  genx_adapter/outputs/round2/E2
```

| 产物 | 含义 |
|---|---|
| `resolved_config.yaml` / `dataset_check.json` | 实际配置和拆分审计 |
| `validation.csv` | 每轮损失、范数、梯度、学习率、累计优化步数 |
| `validation_diagnostics.jsonl` | 各场景、候选组、时间步的逐轮样本加权统计 |
| `tensorboard/` | 实时事件文件 |
| `loss_curves.png` | 总损失、位置MSE、旋转MSE |
| `training_diagnostics.png` | 实际LR、梯度、残差范数、GenX预测范数、两分支曲线 |
| `timestep_errors.png` | 固定验证集各时间步的位置/旋转误差热图 |
| `validation_best.pt` | 固定验证损失最优的Adapter |
| `validation_last.pt` | 最后完成epoch的Adapter |
| `adapter.pt` | 最优Adapter的独立导出，与best参数一致，供下述生成命令读取 |
| `load_probe.pt` | 最优权重的独立重载探针 |
| `training_state_last.pt` | 最终优化器和LR调度状态；本轮未提供中断恢复CLI |
| `metrics.json` | 最优/最后轮、早停、优化步数、冻结参数哈希等 |

正式训练结束后，在独立进程校验加载。命令中的 `--allow-zero-output` 允许“最佳轮次停留在零初始化”的模型完成加载校验，报告仍会如实显示 `nonzero_output=false`，不能把这种情况解释为学到了有效修正。

```bash
genx_adapter/.venv-m0/bin/python -m genx_adapter.verify_checkpoint \
  --weights genx_adapter/outputs/round2/E2/adapter.pt \
  --probe genx_adapter/outputs/round2/E2/load_probe.pt --allow-zero-output

genx_adapter/.venv-m0/bin/python -m genx_adapter.verify_checkpoint \
  --weights genx_adapter/outputs/round2/E3/adapter.pt \
  --probe genx_adapter/outputs/round2/E3/load_probe.pt --allow-zero-output
```

## 完整去噪对照与验证集选择

训练完后才运行这一部分。先在6个训练场景和1个验证场景上评估原GenX、E1、E2和E3。每个场景每组128条，原20步，配对种子42/43/44，三个Adapter各比较λ=0.1、0.25、0.5、0.75、1.0，原GenX λ=0只生成一次。

原采集策略为64条×2轮，每轮原Discriminator选Top-20组成40条池。本轮保留这个口径，另报全局原评分Top-40作为补充，不引入重排序网络。所有模型/λ逐组校验初始噪声哈希一致；物体特征来自当前真实推理编码器，不把训练缓存套用到新场景。

```bash
genx_adapter/.venv-m0/bin/python -u -m genx_adapter.round2 generate \
  --e2 genx_adapter/outputs/round2/E2/adapter.pt \
  --e3 genx_adapter/outputs/round2/E3/adapter.pt \
  --split selection --output genx_adapter/outputs/round2/selection_generation

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
genx_adapter/.venv-m0/bin/python -u -m genx_adapter.round2 evaluate \
  --generation genx_adapter/outputs/round2/selection_generation/generation_manifest.json \
  --output genx_adapter/outputs/round2/selection_evaluation --workers 8

genx_adapter/.venv-m0/bin/python -m genx_adapter.round2 select \
  --metrics genx_adapter/outputs/round2/selection_evaluation/metrics.json \
  --output genx_adapter/outputs/round2/selection.json
```

此阶段共336组/43,008条候选，离线IK检查可能明显慢于GPU生成。`generate` 与 `evaluate` 按完整组缓存，可用相同命令继续未完成的组，输入哈希或配置变化则拒绝混用。它们不会调用训练。暖启动样本只用于预热计时，不进入被统计或被选择的128条。计时包含真实编码器、两轮原去噪及原判别器，排除模型加载、预热和后续离线检查。

选择规则在运行前固定，**只使用validation场景**，依次比较全部128条的双约束复现率、原池40条的双通过率、池内原GenX平均分、全部128条平移多样性、较小λ。为每个方法分别锁定λ，并选出总体候选配置。训练场景结果仅供诊断；测试结果不参与选择。质量和多样性仍需与收益一起审阅，该规则没有自动保证质量退化低于某个阈值。

E2/E3 的 checkpoint 首先按固定噪声验证损失选择；随后只对这些 checkpoint 扫描λ，不遍历所有epoch的权重。E1始终保留历史参数。

## 配置锁定后打开独立测试

测试命令要求存在 `selection.json`，并核对同一manifest、E1/E2/E3权重哈希。对四种方法各用验证已选定的λ，在唯一测试场景、相同种子生成128条，不再扫描λ或按测试结果改配置。共12组/1,536条候选。

```bash
genx_adapter/.venv-m0/bin/python -u -m genx_adapter.round2 generate \
  --e2 genx_adapter/outputs/round2/E2/adapter.pt \
  --e3 genx_adapter/outputs/round2/E3/adapter.pt \
  --split test --selection genx_adapter/outputs/round2/selection.json \
  --output genx_adapter/outputs/round2/test_generation

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
genx_adapter/.venv-m0/bin/python -u -m genx_adapter.round2 evaluate \
  --generation genx_adapter/outputs/round2/test_generation/generation_manifest.json \
  --output genx_adapter/outputs/round2/test_evaluation --workers 8

genx_adapter/.venv-m0/bin/python -m genx_adapter.round2 report \
  --run-root genx_adapter/outputs/round2 \
  --selection genx_adapter/outputs/round2/selection.json \
  --test-metrics genx_adapter/outputs/round2/test_evaluation/metrics.json
```

最终报告位于 `genx_adapter/outputs/round2/SECOND_ROUND_ADAPTER_REPORT.md`，包含训练误差与分支变化、验证λ扫描表、锁定配置和独立测试对照。测试未完成时，可省略 `--test-metrics` 生成阶段报告，未测结论保持待验证。

逐场逐种子指标在各 `*_evaluation/metrics.json`；逐候选真实检查在 `candidate_checks/`。同时报告全部128、原每轮Top-20组成的40条及全局Top-40的桌面、IK、双约束、unknown数量、Top-1/5、原GenX分数、位置/旋转多样性和耗时。原始点云不重复保存。

## 结果解释与验证范围

训练早停或loss平稳只描述当前监督目标。若位置MSE降低、旋转MSE升高，应结合时间步热图与最终姿态分布判断分支失衡。若训练误差下降而固定验证变差，按过拟合迹象记录，使用最佳checkpoint保留此前较好的状态。是否充分收敛与是否改善执行是两个问题。

终点IK沿用M0.5有界SciPy URDF求解及 `q_generation_start`，不是Nero真机TRAC-IK。未复现一律unknown。`endpoint_ik_pass_rate` 和 `joint_pass_rate` 是已确认通过数除以候选数，不把其补集标成数学不可达。桌面检查使用完整开放夹爪CAD及记录的安全余量，分别统计实际接触与低于余量被拒绝。固定朝向接近段的桌面净空不能替代完整机械臂环境碰撞与路径规划，后二者保持unknown。

测试只留出一个场景和一条人工目标，且番茄也在训练集出现。该实验只能提供小规模留场景证据，不能宣称新物体类别泛化或真实抓取成功率提高。E1旧48条和E2/E3新63条的训练预算不同，因此改善也不能全部单独归因于增加数据。

本次仅执行了配置解析、原数据/E1只读检查和不含优化步骤的单元测试。未执行E2/E3训练、GPU采样、43,008条候选复核或独立测试，不预填收敛或任务改善结论。

```bash
genx_adapter/.venv-m0/bin/python -m unittest discover -s genx_adapter/tests -v
```
