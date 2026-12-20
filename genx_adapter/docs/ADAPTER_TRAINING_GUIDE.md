# 残差 Adapter 训练操作说明

第二轮63条训练、5条验证、1条独立测试，以及E2从零/E3加载M1微调，请使用 [第二轮操作说明](ROUND2_TRAINING_GUIDE.md) 和 `configs/round2_e2.yaml`、`configs/round2_e3.yaml`。本页保留原M1入口说明。

研究目标是冻结预训练 GenX，通过 FiLM Conditional ResMLP 在每一步去噪中引入环境、桌面、目标在基座中的位置和机械臂起始关节条件，提高生成抓姿的可执行性，同时观察原抓取质量、多样性和后处理开销。本入口训练噪声残差 Adapter。训练收敛需要结合位置/旋转验证误差、完整去噪结果、桌面/终点 IK 以及完整路径的独立证据判断。

在项目根目录 `/home/yxdw/project` 运行下列命令。项目现有虚拟环境已安装 TensorBoard、Matplotlib 和训练依赖。

## 训练命令与参数

```bash
cd /home/yxdw/project

genx_adapter/.venv-m0/bin/python -m genx_adapter.train \
  --config genx_adapter/configs/adapter.yaml \
  --output genx_adapter/outputs/adapter_run01
```

默认使用 GPU，执行小批次过拟合、两折留场景训练和全量拟合。每个训练阶段从零初始化一个新增 Adapter。每次实验用新的 `--output`，已存在的目录会报错。GenX 权重由 `genx_root` 下 M0 审计的 release 目录读取，程序校验身份、冻结状态和训练前后的权重哈希。

在 [adapter.yaml](../configs/adapter.yaml) 修改路径与训练参数，命令行同名参数优先。可以先打印实际配置，确认参数。

```bash
genx_adapter/.venv-m0/bin/python -m genx_adapter.train \
  --config genx_adapter/configs/adapter.yaml --print-config

# 单次实验覆盖配置，无须编辑源码。
genx_adapter/.venv-m0/bin/python -m genx_adapter.train \
  --config genx_adapter/configs/adapter.yaml \
  --lr 0.0001 --batch-size 4 --epochs 100 \
  --output genx_adapter/outputs/adapter_run02
```

| YAML 参数 | 命令行参数 | 当前值与含义 |
|---|---|---|
| `training.lr` | `--lr` | 0.0003，AdamW 学习率 |
| `training.batch_size` | `--batch-size` | 8，单次优化使用的干净抓姿数 |
| `training.epochs` | `--epochs` | 40，每个留场景折和全量拟合的轮数 |
| `training.seed` | `--seed` | 42，初始化和训练采样种子 |
| `training.overfit_steps` | `--overfit-steps` | 120，固定 4 条抓姿、固定时间和噪声的检查步数 |
| `training.position_weight` | `--position-weight` | 1.0，位置残差 MSE 权重 |
| `training.rotation_weight` | `--rotation-weight` | 1.0，旋转残差 MSE 权重 |
| `training.weight_decay` | `--weight-decay` | 0.0001，AdamW 权重衰减 |
| `training.grad_clip` | `--grad-clip` | 1.0，梯度范数裁剪阈值 |
| `device` | `--device` | `cuda` 或 `cpu` |
| `data`、`audit` | `--data`、`--audit` | 原始 compact ZIP 根目录、M0.5 审计 JSONL |
| `genx_root` | `--genx-root` | 审计通过的 GenX 源码和预训练权重根目录 |
| `whole_grasp` | `--whole-grasp` | 读取 Nero URDF 和数据审计所需的只读工程根目录 |
| `stage` | `--stage` | `all`、`overfit`、`folds`、`refit` |

原始目录入口仍校验 M1 两场、48 条。新采集先运行 [数据清洗与 Dataset 校验](NEW_COLLECTION_CLEANING_REPORT.md)，再将 `data` 指向清洗输出的 `manifest.json`、`audit` 指向 `A_clean_targets.jsonl`。此时加载器按 manifest 读取 train，验证阶段使用 validation，测试场景保持独立。网络维度仍用 M1 的 256 维隐层、3 个 FiLM 残差块；6 维 r3_so3、kappa 和两个 Scheduler 由原模型读取并校验。位置与旋转损失权重改动会改变总 loss 的数值尺度，分项 MSE 仍按原编码尺度记录。

## 训练阶段及权重位置

| stage | 执行内容 | 主要产物 |
|---|---|---|
| `overfit` | 固定 4 条训练输入，检查损失和梯度 | `overfit.csv`、TensorBoard、`metrics.json` |
| `folds` | 萝卜训练/香蕉验证，以及香蕉训练/萝卜验证 | 每折的 `*_best.pt`、`*_last.pt` 和训练/验证曲线 |
| `refit` | 全部 48 条单独训练 | `adapter.pt`、`refit_all_last.pt`、训练曲线、重载探针 |
| `all` | 依序执行以上三项 | 全部产物 |

例如只进行留场景验证，用下面的命令。

```bash
genx_adapter/.venv-m0/bin/python -m genx_adapter.train \
  --config genx_adapter/configs/adapter.yaml --stage folds \
  --output genx_adapter/outputs/adapter_folds01
```

每折按固定验证集的加权残差 MSE 保存最佳权重，含第 0 轮的零初始化基线，另存最近一轮。`holdout_banana_best.pt` 仅用萝卜训练；`holdout_radish_best.pt` 仅用香蕉训练。元数据记录训练 ID 和验证场景，方便检查数据范围。

`adapter.pt` 是全 48 条的末轮权重；这段拟合没有独立验证集，日志显示 `val=unavailable`。`*_best.pt` 的含义是验证噪声残差最小，还要用生成和任务指标检验其适用性。权重导出包含 Adapter 参数及配置，可供推理与独立加载。当前入口的每次启动是新训练，保存文件不含续训所需的 optimizer 状态。

使用新 manifest 时，`folds` 阶段按预留 train/validation 做一次验证划分，最佳权重为 `validation_best.pt`；`refit` 仍只使用 train 集合，测试集不加入拟合。

## 实时看 loss

另开一个终端启动 TensorBoard。

```bash
cd /home/yxdw/project

genx_adapter/.venv-m0/bin/tensorboard \
  --logdir genx_adapter/outputs --host 127.0.0.1 --port 6006
```

在浏览器打开 `http://127.0.0.1:6006`，选择本次输出目录对应的 run。在 Scalars 查看以下曲线。训练过程中每轮都会写入，终端也逐轮打印 train/val 的总 loss、位置和旋转分项。

| TensorBoard 标签 | 观察内容 |
|---|---|
| `overfit/loss`、`position_mse`、`rotation_mse` | 固定输入的优化是否正常 |
| `holdout_banana/train_loss`、`val_loss` | 留出香蕉场景的总误差 |
| `holdout_radish/train_loss`、`val_loss` | 留出萝卜场景的总误差 |
| 各折 `train_position_mse`、`val_position_mse` | 位置残差的学习与验证 |
| 各折 `train_rotation_mse`、`val_rotation_mse` | 旋转残差的学习与验证 |
| 各阶段 `max_grad_norm_before_clip`、`learning_rate` | 裁剪前梯度与学习率 |
| `refit_all/train_loss` 和两项分支 MSE | 全部 48 条的训练拟合变化 |

CSV 文件每轮落盘，可在训练时查看末几行。

```bash
tail -f genx_adapter/outputs/adapter_run01/holdout_radish.csv
```

训练完成自动保存 `loss_curves.png`，每个阶段分别画总 loss、位置 MSE、旋转 MSE。也可以在训练期间手动重画已有 CSV。

```bash
genx_adapter/.venv-m0/bin/python genx_adapter/scripts/plot_m1.py \
  genx_adapter/outputs/adapter_run01
```

## 每个训练输入如何产生

一条人工修正抓姿经坐标变换和原 `matrix_to_rt` 得到 `x0*`。每批次随机采样 timestep 和标准高斯噪声，位置、旋转分别调用原 Scheduler 的 `add_noise`。冻结去噪头对 `x_t` 预测 `eps_base`，监督目标为 `eps - eps_base`。Adapter 根据当前状态、原预测、t、目标特征及具身条件预测残差，以两个切片的 MSE 优化。

训练每轮重新采样噪声和时步，train loss 会波动。验证保留固定输入，方便比较不同 epoch。单个 epoch 在当前数据里只遍历每条干净抓姿一次，因此 48 条、batch size 8 时，每个全量 epoch 共 7 次优化步，两折每轮分别 3 或 4 步。

固定小批次 loss 很低可确认优化链可用；如果验证位置误差下降而旋转误差上升，需要同时检查两项曲线和生成结果。新场景验证和完整路径结果与训练收敛共同决定后续采集、调参和停止训练。

## 用新权重做生成与离线检查

下面的命令加载全量 `adapter.pt`，在现有两场上跑四档 λ 的完整去噪，接着复用已有 CAD 与终点 IK 评估器。也可把 `--weights` 指向某折的 `*_best.pt`，并从输出中查看对应留出场景的结果。

```bash
genx_adapter/.venv-m0/bin/python -m genx_adapter.infer \
  --weights genx_adapter/outputs/adapter_run01/adapter.pt \
  --seeds 42 \
  --output genx_adapter/outputs/adapter_run01/rollout/generation.json

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
genx_adapter/.venv-m0/bin/python -m genx_adapter.evaluate_m2 \
  --generation genx_adapter/outputs/adapter_run01/rollout/generation.json \
  --output genx_adapter/outputs/adapter_run01/rollout --workers 8
```

`rollout/generation.json` 保存候选、原分和逐步残差。`rollout/metrics.json` 记录桌面接触、桌面拒绝、SciPy 终点 IK、双约束通过数、位姿变化和多样性。完整路径尚无验证的记录继续为 unknown。对比相同 seed、场景、候选数和 λ 的结果，才能判断本轮权重是否真正改善任务表现。

完整训练之后可执行独立 CPU 重载检查。

```bash
genx_adapter/.venv-m0/bin/python -m genx_adapter.verify_checkpoint \
  --weights genx_adapter/outputs/adapter_run01/adapter.pt \
  --probe genx_adapter/outputs/adapter_run01/load_probe.pt
```

## 本次入口验证

用实际 48 条数据和原 GenX 在 GPU 跑了 120 步固定批次检查、两折各 3 epoch 和全量 3 epoch，验证配置覆盖、实时日志、最佳权重保存、独立加载与绘图。GenX 状态哈希训练前后完全一致。TensorBoard 的 CSV 数值和点数核对通过。该短跑用于验证训练操作入口。

[验证用 loss 曲线](../outputs/adapter_training_ui_check/loss_curves.png) · [验证指标](../outputs/adapter_training_ui_check/metrics.json)
