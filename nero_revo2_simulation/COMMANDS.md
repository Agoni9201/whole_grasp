# Nero 7-DOF + BrainCo Revo 2 右手仿真调试与实验手册

- 仿真工程根目录为 `/home/yxdw/project/nero_revo2_simulation`（与 `../grasp_simulation` 完全隔离，不改动原有二指夹爪工程）。
- **逻辑与原二指夹爪完全对齐**：包含同一套三层架构（L3 云端 VLM 大模型决策 + L2 主动 NBV 与探针 + L1 统一执行器）、`sim_pipeline`（NBV 融合、GraspGen-X、Stage 1 / Stage 2 残差 Adapter、在线梯度引导、`Planner` 审计）、`config/grasp_config.yaml` 及全部 9 个 `layouts/*.yaml` 场景。
- 末端为强脑 BrainCo Revo 2 右手（11 关节：6 主动驱动 + 5 被动联动耦合），已对齐 `revo2_right` 的 GraspGen-X 扫掠体积、`coll_mesh.obj` 与自然 `TCP` 坐标系（无歪手硬编码，沿手掌自身接近轴预抓与接近）。

**当前 Revo 2 专用试验**见[训练与运行说明](outputs/revo_review_20261221/README.md)。默认配置仍为 graspgenx。下文 Stage 1 / 2 是历史迁移对照，试训权重和接触排序仅在单目标仿真闭环显式启用。

## 第 0 步　进入环境

下文命令均默认已在激活的虚拟环境下直接用 `python` 运行：

```bash
cd /home/yxdw/project/nero_revo2_simulation
source ../grasp_simulation/.venv/bin/activate
export OPENBLAS_NUM_THREADS=1
```

## 可视化仿真速查（直接复制即跑）

> **注意**：打开本地 3D 交互窗口时**不要**加 `MUJOCO_GL=egl`。
> - `--viewer`：打开交互式 MuJoCo 3D 窗口（鼠标拖拽旋转、滚轮缩放）。
> - `--debug-viz`：打印 L3/L2/L1 日志并在 `outputs/<名>_debug/` 保存 SoM 标注图与候选抓姿叠加图。
> - `--keep-open`：执行结束后保持 3D 窗口直到手动关闭。

### 1. 完整单次闭环（NBV + 当前配置的生成器）

```bash
# single_clear 场景 + 当前 YAML 配置 + 3D 实时可视化
python scripts/run_sim_closed_loop.py \
  --family single_clear --scene-seed 0 \
  --strategy evidence_nbv \
  --viewer --keep-open \
  --output outputs/vis_revo2_single_clear_ours.json

# 切换到单侧遮挡 / 走廊遮挡 / 杂乱多物场景
python scripts/run_sim_closed_loop.py \
  --family single_side_occluded --scene-seed 0 \
  --strategy evidence_nbv \
  --viewer --keep-open \
  --output outputs/vis_revo2_side_ours.json
```

### 2. 完整三层架构（与原抓夹完全一致的命令；默认 `rule` 仲裁，加 `--vlm-mode vlm` 启用云端大模型）

```bash
# 1. 多层堆叠清障场景（与原抓夹 COMMANDS.md 第 1 条完全一致，含 Revo 2 3D CAD 预览）
python scripts/run_three_layer_benchmark.py \
  --layout layouts/multilayer_stack.yaml \
  --viewer --debug-viz --keep-open \
  --output outputs/vis_multilayer.json

# 2. 同场景开启云端 VLM 大模型 (qwen3.5-flash)
python scripts/run_three_layer_benchmark.py \
  --layout layouts/multilayer_stack.yaml \
  --vlm-mode vlm \
  --viewer --debug-viz --keep-open \
  --output outputs/vis_3layer_vlm_multilayer.json

# 3. 实测黄瓜杂乱场景 + Stage 2B1 权重
python scripts/run_three_layer_benchmark.py \
  --layout layouts/real_cucumber_clutter.yaml \
  --adapter-ckpt ../genx_adapter/outputs/stage2B1_1207_reg_j15/best.pt \
  --strength 0.5 --guidance-scale 0.0 \
  --viewer --debug-viz --keep-open \
  --output outputs/vis_3layer_b1_cucumber.json

# 4. 侧向纸巾遮挡场景
python scripts/run_three_layer_benchmark.py \
  --layout layouts/real_tissue_side_occlusion.yaml \
  --viewer --debug-viz --keep-open \
  --output outputs/vis_3layer_tissue.json
```

### 3. 纯 MuJoCo 3D 查看器（自由拖动 7 轴臂与 Revo 2 右手 6 个主动关节）

```bash
python -m mujoco.viewer --mjcf=assets/scenes/scene_nero_revo2_base.xml
```

## 统一配置　`config/grasp_config.yaml`

与 `grasp_simulation/config/grasp_config.yaml` 完全同构，改完保存即生效：
- `grasp_model`：支持 `graspgenx`、`graspgenx_guided`、`stage1`、`stage1_guided`（历史迁移对照）、`stage2`、`stage2_guided`、`heuristic`
- `stage1_ckpt` / `stage2_ckpt`：自动复用 `../genx_adapter/outputs/...` 权重
- `vlm`：云端 DashScope API 与 `qwen3.5-flash` 配置

## 无头批量实验（加 `MUJOCO_GL=egl`）

```bash
# 多模型同场景配对对比
MUJOCO_GL=egl python scripts/compare_grasp_models.py \
  --family single_clear --seeds 0 \
  --output outputs/compare_revo2.json

# 无头跑单次闭环
MUJOCO_GL=egl python scripts/run_sim_closed_loop.py \
  --family single_clear --scene-seed 0 \
  --strategy evidence_nbv \
  --output outputs/headless_ours.json
```
