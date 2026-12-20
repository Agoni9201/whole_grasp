# M1 Conditional ResMLP Adapter 实施报告

自行训练、参数配置、TensorBoard 实时曲线与最佳验证权重的当前用法见 [残差 Adapter 训练操作说明](ADAPTER_TRAINING_GUIDE.md)。

M1 最小闭环已在 RTX 5060 Laptop GPU 上完成。固定小批次过拟合、原 GenX 冻结检查、两折留场景验证、48 条全量拟合、零残差推理对照及独立 CPU 重载均通过。两折验证用于检查去噪残差学习和跨场景流程。完整运动路径与物理抓取的效果留给 M3 和后续实机试验。

## 数据与接口

- 正样本为 M0.5 审计的 48 条人工修正且终点 IK 可达的抓姿。香蕉 25 条，包含 g16 的 18 条和 g36 的 7 条。萝卜 23 条，包含 g1 的 15 条和 g22 的 8 条。读取时核对 compact v3 点云哈希、Nero URDF 哈希、原始候选、修正版 ID、IK 复核状态、关节引用与位姿。完整路径和物理标签保留原有未知状态。
- 干净抓姿使用 `T_C_A = inv(T_base_genx_centered_camera) @ T_base_asset`。长度为米，机械臂关节为弧度，参考点是 GenX canonical asset。目标点云从 compact 中的基座存档逆变换到记录的 GenX 模型输入相机系，然后交给原 GenX 应用 `kappa=3.27` 与 PTv3 格式转换。该点云为 M0 已知的重建输入。
- 生成器的 PTv3 在 `eval()` 仍会随机排列序列。每场缓存固定种子原生推理中去噪头实际消费的一份场景嵌入。该嵌入来自冻结目标编码器和真实 Nero 100 mm 夹爪的 `sweep_volume_v2` 编码，保证条件获取经过原模型链。每步训练重新采样扩散时刻和噪声。M2 应从当次线上原生去噪输入提取物体通道并在当次采样中共享。
- 两折各保留一个完整场景。每个 held-out 抓姿固定 20 个时间步，每步一个固定的随机噪声向量。验证分别覆盖 500 和 460 个扩散输入，独立场景数量仍为两个。全量权重从零初始化另跑预设的 40 个 epoch，使用全部 48 条目标。下表的验证结果来自留场景的各自折。

## 网络结构与输入

| 输入 | 维数 | 构造 |
|---|---:|---|
| `x_t`、`eps_base` | 6 + 6 | `r3_so3` 编码的当前扩散状态和原模型噪声预测 |
| `t_embed` | 64 | 原整数时步的 sinusoidal 编码 |
| `z_obj` | 512 | 去噪头真实 observation 的目标编码部分 |
| `z_env` | 17 | 在基座系中用 0.35 m 半径、离桌面大于 0.015 m 的点计算八区点占比与归一化最近距离，加一个环境有效标志 |
| `z_table` | 6 | 向上单位法向、平面偏置、中心到平面有符号距离、净空余量 |
| `q_cur` | 7 | `q_generation_start` 中 `joint1…joint7`，按审计通过的 URDF 限位映射到 [-1, 1] |
| `z_frame` | 9 | 基座目标中心 XYZ（长度尺度 1 m）及中心相机旋转矩阵的前两列 |

12 维状态经线性层到 256 维。615 维含时间的条件经 `615 → 128 → 128` 的 MLP 编码。三个 FiLM 残差块各自包含 LayerNorm、条件仿射、两个宽度为 256 的线性层与 SiLU。输出头 `256 → 6` 的权重和偏置均从零初始化。训练参数共 **694,662**，约为原生成器与判别器合计参数量的 **0.492%**。最终输出为 3 维位置噪声残差和 3 维旋转噪声残差。

## 损失、训练与验证

使用原 `matrix_to_rt` 编码 `x0*`。位置和旋转分别调用原 DDPM Scheduler 的 `add_noise`，配置保持为 `scaled_linear` 与 `squaredcos_cap_v2`，均为 20 个时间步、`epsilon` 预测、原有 clipping。运行时逐块核对

```text
x_t[s] = sqrt(alpha_bar_s[t]) · x0*[s] + sqrt(1 - alpha_bar_s[t]) · eps[s]
delta_target = eps - eps_base
loss = MSE(delta_hat[:3], delta_target[:3]) + MSE(delta_hat[3:], delta_target[3:])
```

冻结去噪头在无梯度模式用 `x_t`、实际观测嵌入与 `t` 预测 `eps_base`。训练仅使用真实采样噪声构造目标。正向加噪使用从原对象复制的 Scheduler，避免 Diffusers 0.11.1 的 `add_noise` 移动累积 alpha 后影响推理 Scheduler。

| 训练设置 | 数值 |
|---|---|
| 环境 | 项目内 Python 3.11 / PyTorch 2.7.1+cu128 / Diffusers 0.11.1，RTX 5060 Laptop GPU |
| 优化器 | PyTorch AdamW，学习率 0.0003，weight decay 0.0001 |
| 随机种子与 batch size | 42；每批最多 8 条，保留小尾批 |
| 位置与旋转损失权重 | 各 1 |
| 梯度裁剪 | 全局范数 1.0，遇到非有限值退出 |
| 训练预算 | 固定 4 条过拟合 120 步；两折各 40 epoch；全量另跑 40 epoch |
| 实测资源 | 本次训练入口耗时 26.9 s，PyTorch 峰值已分配显存 586.3 MiB |

| 实验 | 起点 | 第 40 epoch 或第 120 步 | 读数 |
|---|---:|---:|---|
| 固定 4 条小批次过拟合 | 0.614686 | 3.49018e-7 | 固定姿态、时间和噪声；120 步均有有限且非零的梯度 |
| 留出香蕉，训练萝卜 | 0.607745 | 0.462684 | 验证总损失降低 23.87%；最低 0.456025，发生于 epoch 39 |
| 留出萝卜，训练香蕉 | 0.708424 | 0.704965 | 验证总损失降低 0.49%；最低 0.593636，发生于 epoch 37，末轮回升 |
| 两场的全量拟合 | 0.679285 | 0.406396 | 起点为首个 epoch 的训练均值，训练每轮重采噪声 |

固定小批次的梯度裁剪前范数范围为 0.00514–5.71。留出萝卜的旋转 MSE 从 0.074844 上升到 0.100527，尽管位置 MSE 下降。两个场景里物体、摆放和关节起点同时变化，不能单独确定环境和关节条件各自带来的影响。

[损失曲线 PNG](../outputs/m1/loss_curves.png) · [全部指标 JSON](../outputs/m1/metrics.json) · [过拟合 CSV](../outputs/m1/overfit.csv) · [香蕉验证 CSV](../outputs/m1/holdout_banana.csv) · [萝卜验证 CSV](../outputs/m1/holdout_radish.csv) · [全量训练 CSV](../outputs/m1/refit_all.csv)

## 冻结、零残差与权重装载

- **冻结。** 原 GenX 全部 141,156,167 个参数保持 `requires_grad=False`，所有子模块保持 `eval()`，梯度均为 `None`。AdamW 参数 ID 集合与 Adapter 参数 ID 集合完全相等。整个生成器（含物体、夹爪编码器）和整个判别器的参数及持久缓冲区在训练前、固定批次过拟合后、两折与全量拟合后三次逐字节哈希相同。两份原 checkpoint 的文件 SHA-256 在训练后仍与 M0 一致。
- **零残差。** 用 seed 42 对每场运行原版完整去噪和原判别器。第二次仅在原去噪头上挂零初始化 Adapter 的输出测试钩子，两次共用相同输入和相同 seed。两个场景均逐步核实 20 次残差精确为零。香蕉位姿矩阵最大元素差 `5.51e-7`、分数最大差 `6.56e-7`，萝卜分别为 `1.55e-6`、`1.46e-6`，均通过绝对容差 `1e-5`。测试每场返回 16 个未做下游筛选的候选，GenX 原源码保留。
- **装载。** `adapter.pt` 为全量拟合的可独立恢复 Adapter 权重，约 2.7 MiB。SHA-256 为 `a891d395198eda4353877da88d56d84eb311ee0de33a16fbe85d0b6b6df54dda`。元数据包含架构版本、两个基线 checkpoint 哈希、GenX 源码与配置哈希、夹爪资产哈希、调度器配置、特征顺序、尺度、URDF 限位和训练 ID。独立 CPU 进程用 `weights_only=True` 严格加载，复算 `[4, 6]` 非零残差，对 GPU 保存的探针输出最大误差 `2.38e-7`；`[1, 4, 6]` 批量形态也通过。该权重用于恢复模型和推理，保存内容为 Adapter 状态和元数据。

[Adapter 权重](../outputs/m1/adapter.pt) · [验证探针](../outputs/m1/load_probe.pt) · [独立装载结果](../outputs/m1/reload_verification.json)

## 复现命令

在项目根目录、可访问 GPU 的会话运行。输出目录需为新目录，避免覆盖原实验结果。

```bash
PYTHONDONTWRITEBYTECODE=1 HF_HOME=genx_adapter/.venv-m0/hf \
TORCH_EXTENSIONS_DIR=genx_adapter/.venv-m0/torch-extensions \
genx_adapter/.venv-m0/bin/python -m genx_adapter.train \
  --device cuda --output genx_adapter/outputs/m1_reproduction

genx_adapter/.venv-m0/bin/python -m genx_adapter.verify_checkpoint \
  --weights genx_adapter/outputs/m1_reproduction/adapter.pt \
  --probe genx_adapter/outputs/m1_reproduction/load_probe.pt
```

曲线可用具备 Matplotlib 的 Python 运行 `genx_adapter/scripts/plot_m1.py genx_adapter/outputs/m1_reproduction` 重画。

## M2 推理接入方案

1. 在独立 Adapter 工程加入推理包装，从原去噪头读取对应候选的 `x_t`、`t`、目标嵌入和 `eps_base`。加载时核对 GenX 与特征配置，线上用同一尺度构建环境、桌面、基座和关节条件。
2. 在原 Scheduler 更新前逐步计算 `eps_base + lambda * delta_eps`，保持位置与旋转切片及两个原 Scheduler 的调用顺序。保留原解码、判别器和评分。先比较关闭、零头、较小强度与参考强度 1.0 的全程多候选输出。
3. M3 从全部生成候选和最终排名评估终点 IK、完整接近路径、碰撞、Top-k、多样性与搜索耗时。所有部署执行仍经过原有最终 IK、碰撞和路径安全检查。
