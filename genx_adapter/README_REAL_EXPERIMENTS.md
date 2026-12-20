# GenX Adapter 真机对照实验指南（B0 / B1 / B2 / B3 / Ours）

**新版真机对照**　[View80、B1Protected、A0 的准备、自检与实验参数](../docs/VIEW80_EXPERIMENT.md)。新版请显式选择 View80，历史 Ours 的含义保持不变。

实机 CLI 未指定模型时仍使用 E0。原有 E1、E2、E3 从 `legacy/` 加载，位置与旋转强度默认均为 0.75。以下实验模型均需显式选择。

本目录包含新版 `genx_adapter` 源码、核心权重（`weights/`）与校验清单（`MODEL_MANIFEST.json`），并已对接到真机推理入口（`real_nero_grasp/graspgenx_integration.py`、`tools/run_graspgenx_worker.py`、`tools/genx_adapter_inference.py`）。

## 1. 实验分组与命令行参数对照表

真机运行时，在原有 `--grasp-generator graspgenx` 命令基础上，只需切换 `--genx-adapter-model` 参数即可：

| 编号 | 模型配置 | 残差 Adapter | 在线引导 J15 | `--genx-adapter-model` 参数 | 使用权重 |
|---|---|---:|---:|---|---|
| **B0** | 纯 GenX | ✗ | ✗ | `B0` | 无 |
| **B1** | 纯 GenX + 在线梯度引导 | ✗ | ✓ | `B1` | 无（仅在线 J15 引导） |
| **B2** | 残差 Adapter | ✓ | ✗ | `B2` | `weights/stage1_1207_reg/best.pt` |
| **B3（全局蒸馏）** | 全局蒸馏 | ✓ | 离线蒸馏 | `B3_global` | `weights/stage2A_1207_reg_j15/best.pt` |
| **B3（局部 SDF 蒸馏）** | 局部 SDF 蒸馏 | ✓ | 离线蒸馏 | `B3_local` | `weights/stage2B1_1207_reg_j15/best.pt` |
| **Ours** | Stage 1 残差（最后 5 步关闭）+ 在线梯度引导 | ✓ | ✓ | `Ours` | `weights/stage1_1207_reg/best.pt` + 在线 J15 引导 |

自 2026-12-15 起，Ours 每轮从 19 去噪到 0。残差作用于 19 至 5，J15 作用于 16 至 5，最后 4 至 0 只运行原生 GenX。两轮共 40 次钩子调用（`applied_steps`），非零强度时加残差 30 次（`residual_steps`），引导 24 次（`guided_steps`）。每轮的 `residual_timesteps` 记录实际残差步。旧版 Ours 为全程残差。复现仿真强度需同时指定 `--genx-adapter-lambda-position 0.5 --genx-adapter-lambda-rotation 0.5`。

> 默认残差强度为 `--genx-adapter-lambda-position 1.0 --genx-adapter-lambda-rotation 1.0`；如需测试不同强度（如 `0.5` 或 `0.75`），直接传参覆盖即可。`B1` 模式不使用 Adapter 残差，仅开启 J15 在线梯度引导。

## 2. 真机运行示例

在现有真机抓取命令（包含标定文件、相机、夹爪与安全检查参数）中，加上 `--grasp-generator graspgenx` 与对应的 `--genx-adapter-model`：

```bash
# B0: 纯 GenX
python3 main.py --phase grasp --grasp-generator graspgenx --genx-adapter-model B0 <原有标定与真机参数>

# B1: 纯 GenX + 在线梯度引导 J15
python3 main.py --phase grasp --grasp-generator graspgenx --genx-adapter-model B1 <原有标定与真机参数>

# B2: 残差 Adapter
python3 main.py --phase grasp --grasp-generator graspgenx --genx-adapter-model B2 <原有标定与真机参数>

# B3 (全局蒸馏)
python3 main.py --phase grasp --grasp-generator graspgenx --genx-adapter-model B3_global <原有标定与真机参数>

# B3 (局部 SDF 蒸馏)
python3 main.py --phase grasp --grasp-generator graspgenx --genx-adapter-model B3_local <原有标定与真机参数>

# Ours: 残差 Adapter + 在线梯度引导 J15
python3 main.py --phase grasp --grasp-generator graspgenx --genx-adapter-model Ours <原有标定与真机参数>
```

## 3. 运行前检查与注意事项

1. **GraspGenX 资产与权重**：
   - 确保 `third_party/GraspGenX/ext/graspgenx_checkpoints/release` 已放置官方权重，且 `third_party/GraspGenX/assets/x_grippers/nero_2f_100/coll_mesh.obj` 为真实网格文件（若为 Git LFS 指针请先 `git lfs pull`）。
   - `B2 / B3_global / B3_local / Ours` 均基于 `nero_2f_100`（100 mm 开合）训练，启动时会自动校验权重 SHA-256、GenX 版本及特征维度，若不匹配会 fail-closed 报错中止。
2. **依赖**：GraspGenX worker 虚拟环境需要 `torch`、`numpy`、`scipy`（四状态 SDF 使用 `scipy.ndimage.distance_transform_edt`）。
3. **安全保护**：所有模式均走同一套现有真机安全校验（桌面碰撞、环境避障、IK、轨迹规划与急停保护），未修改任何安全阈值。
4. **实验记录**：每次运行的 `genx_adapter` 元数据（模式名、权重 SHA-256、残差强度、引导步数、hook 耗时）都会自动写入日志。
