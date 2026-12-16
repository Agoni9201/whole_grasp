# 松灵 Nero 主动抓取仿真调试与实验手册

- 仿真工程根目录为 `/home/yxdw/project/grasp_simulation`。
- 真机算法对齐基线为 `/home/yxdw/project/whole_grasp_latest`（提交 `de0a511`）。
- GraspGen-X 与 Adapter 通过 `/home/yxdw/project/genx_adapter/.venv-m0` 中的**常驻 CUDA Worker**（`PersistentCudaWorker`）推理，首次调用加载模型，后续复用缓存。
- 腕部相机为 Orbbec Gemini 335。仿真包含相机外形，并将其纳入物理与规划碰撞检测。

## 第 0 步　进入环境

在每个新终端执行一次（推荐使用项目自带 `.venv`；如使用 conda 环境亦可）。限制 OpenBLAS 线程数是可选的，可减少与 MuJoCo、Open3D 的 CPU 竞争。

```bash
cd /home/yxdw/project/grasp_simulation
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1
```

> 若不激活虚拟环境，也可以把下文命令中的 `python` 替换为 `.venv/bin/python`。

## 可视化仿真速查（直接复制即跑）

最常用的 4 条可视化命令（都会弹出 MuJoCo 3D 窗口，并在结束后保持窗口直到手动关闭）：

```bash
# 1. 用 grasp_config.yaml 当前默认模型（Ours，stage1_guided）跑三层闭环 + 完整可视化
python scripts/run_three_layer_benchmark.py \
  --layout layouts/multilayer_stack.yaml \
  --viewer --debug-viz --keep-open \
  --output outputs/vis_multilayer.json

# 2. 临时切到 Stage 2B1 权重可视化（仅改权重和强度，不会意外开启在线引导）
python scripts/run_three_layer_benchmark.py \
  --layout layouts/real_cucumber_clutter.yaml \
  --adapter-ckpt ../genx_adapter/outputs/stage2B1_1207_reg_j15/best.pt \
  --strength 0.5 --guidance-scale 0.0 \
  --viewer --debug-viz --keep-open \
  --output outputs/vis_b1_cucumber.json

# 3. 显式指定 Ours 的权重、强度和在线引导
python scripts/run_three_layer_benchmark.py \
  --layout layouts/real_cucumber_clutter.yaml \
  --adapter-ckpt ../genx_adapter/outputs/stage1_1207_reg/best.pt \
  --strength 0.5 --guidance-scale 3.0 \
  --viewer --debug-viz --keep-open \
  --output outputs/vis_teacher_cucumber.json

# 4. 纯 CPU 几何启发式（不占 GPU，几秒内快速看清障与 NBV 流程）
python scripts/run_three_layer_benchmark.py \
  --scenarios S4_MultiLayer --generator heuristic \
  --viewer --debug-viz --keep-open \
  --output outputs/vis_s4_heuristic.json
```

> 可视化窗口说明：
> - `--viewer`：打开交互式 MuJoCo 3D 仿真窗口（鼠标拖拽旋转、滚轮缩放）。
> - `--debug-viz`：终端打印 L3 决策、L2 探针和 L1 预检日志，并在 `outputs/<output名>_debug/` 下保存 SoM 标注图与候选抓姿叠加图（带 `--viewer` 时同步弹窗预览，关闭弹窗后继续执行）。
> - `--keep-open`：执行结束后保留 MuJoCo 窗口，手动关窗退出。

## 统一配置　`config/grasp_config.yaml`

**常用抓取和云端 VLM 设置集中在 [config/grasp_config.yaml](config/grasp_config.yaml)。** 保存后重新运行脚本即可。第 3、4 步按 `grasp_model` 选模型，第 2 步固定比较三组，读取同一文件中的权重、残差强度、引导步长、采样参数和桌面过滤阈值。命令行参数仅覆盖对应项，不再隐式修改其他开关（例如传 `--strength` 只改残差强度，不会悄悄开启在线引导）。

| `grasp_model` | 抓取生成方式 |
|---|---|
| `graspgenx` | 原生冻结 GraspGen-X（无权重、无引导） |
| `graspgenx_guided` | 原生 GraspGen-X + 在线梯度引导 |
| `stage1` | Stage 1 纯残差 Adapter（绑定 `stage1_ckpt`，关在线引导） |
| `stage1_guided`（当前默认，Ours） | Stage 1 残差仅作用于 19 至 5，J15 作用于 16 至 5，最后 5 步只运行原生 GenX |
| `stage2` | Stage 2 蒸馏 Adapter（绑定 `stage2_ckpt`，关在线引导） |
| `stage2_guided` | Stage 2 蒸馏 Adapter + 在线梯度引导 |
| `heuristic` | CPU 几何启发式，适合快速调试三层决策和清障 |

> 旧别名 `adapter` / `adapter_guided` 仍兼容保留。

当前绑定的主力权重（相对路径以仿真工程根目录为基准）：

| 配置键 | 当前默认权重 | 备选权重 |
|---|---|---|
| `stage1_ckpt` | `../genx_adapter/outputs/stage1_1207_reg/best.pt` | `stage1_1201_run01/best.pt`、`stage1_1201_run02_500ep/best.pt` |
| `stage2_ckpt` | `../genx_adapter/outputs/stage2A_1207_reg_j15/best.pt` | `../genx_adapter/outputs/stage2B1_1207_reg_j15/best.pt`（B1 局部几何版） |

- `residual_strength` 默认 `0.5`，控制 Adapter 残差强度。
- `stage1_guided_residual_s_min` 默认 `5`。从 2026-12-15 起，三层、单目标和对比脚本中使用 `stage1_ckpt` 且开启引导的 E2 每轮只在前 15 步加残差。设为 `0` 可复现历史全程残差。关闭引导的 Stage 1 和 Stage 2 保持原时序。底层 `genx_bridge.generate` 默认保留旧行为，直接调用新 Ours 需传 `residual_s_min=5`。历史诊断脚本与 `--paired` 使用各自的权重及时序。
- `guidance_scale` 默认 `3.0`，仅在选用 `*_guided` 模式或命令行显式传 `--guidance-scale > 0` 时生效；设为 `0.0` 关闭在线引导。
- `count: 32` / `passes: 1` / `topk: 32` / `seed: 42` 现已统一透传到三层闭环与旧闭环；三层闭环可在命令行用 `--count`、`--passes`、`--topk`、`--diffusion-seed` 临时覆盖。
- `center_view_first: false`（当前默认）：先用当前视野探测，证据不足时再按预算触发球面 NBV 侧视补拍；设为 `true` 则按旧版真机顺序强制先飞中心视角。
- `vlm` 供第 4 步的 `--vlm-mode vlm` 使用。默认接入阿里云百炼 DashScope 的 OpenAI 兼容接口 `https://dashscope.aliyuncs.com/compatible-mode/v1`，模型为 `qwen3.5-flash`，超时为 15 秒。代码发送请求时固定设置 `enable_thinking=False`。
- 已验证支持图像输入的六个模型可通过 `vlm.model_name` 切换。可选 `qwen3.5-flash`、`qwen3-omni-flash`、`qwen3.5-omni-flash`、`qwen3.8-omni-flash`、`qwen3-vl-plus`、`qwen3.5-omni-plus`。API Key 按 `VLM_API_KEY`、`DASHSCOPE_API_KEY`、`vlm.api_key` 的顺序取第一个非空值。

## 第 1 步　编辑和预览桌面布局

打开 MuJoCo 窗口检查物体位置和腕部相机。可用鼠标旋转、缩放，关窗退出。

```bash
# 香蕉和侧边水瓶
python scripts/preview_layout.py --layout layouts/banana_side_bottle.yaml

# 苹果和多件杂物
python scripts/preview_layout.py --layout layouts/apple_clutter.yaml

# 多层堆叠遮挡
python scripts/preview_layout.py --layout layouts/multilayer_stack.yaml

# 真机点云改编：黄瓜和多件杂物
python scripts/preview_layout.py --layout layouts/real_cucumber_clutter.yaml

# 真机点云改编：两件低包之间的横放水瓶
python scripts/preview_layout.py --layout layouts/real_bottle_sideways.yaml

# 真机点云改编：番茄和不对称通道
python scripts/preview_layout.py --layout layouts/real_tomato_corridor.yaml

# 真机点云改编：纸巾包单侧遮挡
python scripts/preview_layout.py --layout layouts/real_tissue_side_occlusion.yaml

# 真机点云改编：斜放香蕉和两件邻近包件
python scripts/preview_layout.py --layout layouts/real_banana_between_packs.yaml

# 真机点云改编：红方块偏心叠放
python scripts/preview_layout.py --layout layouts/real_red_cube_partial_stack.yaml
```

复制一份 `layouts/*.yaml` 后即可修改。

- `target.object` 和 `obstacles[].object` 支持 13 种物体。带网格和贴图的有 `banana`、`apple`、`bottle`、`cup`。其余使用几何体，包括 `tomato`、`cucumber`、`carrot`、`eggplant`、`potato`、`radish`、`tissue`、`red_cube`、`box`。
- `xy_m: [x, y]` 使用桌面坐标系，单位为米。原点在机械臂底座下方的桌面上，`+x` 向前，`+y` 向左。
- 真机 `base_link` 点云换算到水平桌面时，使用 `xy_m = [-X, -Y]`。例如桌面点 `[0.40, -0.05]` 对应 `base_link` 的 `[-0.40, 0.05, -0.005]`。倾斜桌面需用桌面原点和局部轴投影。
- 姿态按桌面坐标系的 X、Y、Z 轴依次旋转，单位为度。可分别填写 `roll_deg`、`pitch_deg`、`yaw_deg`，或合写为 `rpy_deg: [roll, pitch, yaw]`。例如 `rpy_deg: [0, 90, 45]` 会放倒瓶子再水平转 45°。仿真按旋转后的最低点放置物体。
- 自定义障碍可用 `type: box` 或 `type: cylinder`。`size_m` 对箱体填写完整 XYZ 尺寸，对圆柱填写直径和高度。
- 叠放时给障碍设置 `stack_on`，填 `target` 或其他障碍名，用 `xy_offset_m` 指定相对支撑物的平面偏移。仿真将物体放到支撑物上方并让其自由沉降。

## 第 2 步　对比三组抓取模型

脚本对同一帧腕部观测和同一份初始采样噪声固定比较三组。蓝色为原生 GraspGen-X，绿色为纯残差 Adapter，橙红色为 Adapter 加梯度引导。

### 2.1 预览候选抓姿

线框显示每组通过桌面净空过滤的前 8 个高分候选。实体夹爪表示通过桌面过滤和运动预检的最高分抓姿。当前桌面净空阈值为 `-15 mm`。

```bash
python scripts/compare_grasp_models.py \
  --layout layouts/banana_side_bottle.yaml \
  --preview --viz-dir outputs/grasp_comparison \
  --output outputs/grasp_comparison.json
```

### 2.2 在 MuJoCo 中逐组执行

各组有可执行抓姿时，从同一物理状态快照恢复后依次抓取。JSON 记录选中抓姿的位姿差异、实际抬升高度和稳持结果。最后一组结束后关窗退出。

```bash
python scripts/compare_grasp_models.py \
  --layout layouts/banana_side_bottle.yaml \
  --preview --execute-all --viewer --keep-open \
  --viz-dir outputs/grasp_execution \
  --output outputs/grasp_execution.json
```

### 2.3 切换权重或检查零步长

修改配置中的 `adapter_ckpt` 后重跑上面的命令即可对比不同阶段的权重。将 `guidance_scale` 设为 `0.0` 可检查两组 Adapter 的零步长等价性。

## 第 3 步　调试单目标主动感知与闭环抓取

流程为全局初始定位 → 目标中心视角 → 门控判断是否采集球面 NBV 侧视 → 点云融合 → 生成和筛选抓姿 → 接近、力控闭爪、垂直抬升 8 cm。默认 `hold_pose: hardware` 会在抬升后移动到真机持物姿态。

`--preview --viewer` 会显示腕部观测、融合点云和抓姿筛选等中间结果。关闭当前调试弹窗后继续。`--keep-open` 在执行结束后保留 MuJoCo 窗口。

```bash
# 香蕉，单侧遮挡，证据驱动 NBV
python scripts/run_sim_closed_loop.py \
  --family single_side_occluded --target-object banana \
  --strategy evidence_nbv \
  --viewer --preview --keep-open \
  --viz-dir outputs/banana_views --output outputs/banana.json

# 无遮挡香蕉，用中心帧直抓
python scripts/run_sim_closed_loop.py \
  --family single_clear --target-object banana --strategy single_view \
  --viewer --keep-open --output outputs/sim_banana_clear.json

# 单侧遮挡番茄，使用默认 evidence_nbv 策略
python scripts/run_sim_closed_loop.py \
  --family single_side_occluded --target-object tomato \
  --viewer --keep-open --output outputs/sim_tomato_occluded.json

# 两侧挡块形成走廊，目标为苹果
python scripts/run_sim_closed_loop.py \
  --family corridor_occluded --target-object apple \
  --viewer --keep-open --output outputs/sim_corridor_apple.json
```

- 默认 `--gate-mode proximity` 在距离目标点云 55 mm 内的障碍点达到 80 个时触发侧视搜索。
- `--gate-mode feedback` 强制尝试首个侧视，仍需通过可达性和安全性筛选。
- `--strategy single_view` 用初始帧定位，抓取感知只用中心帧。

## 第 4 步　调试三层闭环

L3 用 FastGate、规则或 VLM 决策，L2 补充视角并选姿，L1 执行抓取或清障。`--viewer --debug-viz --keep-open` 会显示带目标框和障碍编号的 SoM 标注图、抓姿叠加图和 MuJoCo 执行窗口。终端会打印 L3 决策及来源和 L2 探测结果。

**单场景关窗退出。** 使用 `--scenarios S2_Moderate_Blind` 或 `--layout`，并沿用默认单个种子 `0` 时，任务完成后关闭 MuJoCo 窗口，脚本写出汇总 JSON 并退出。传入多个场景时，脚本按传入顺序运行，每个场景依次跑完指定种子。`--keep-open` 会等当前任务的 MuJoCo 窗口关闭后再开始下一个任务。省略 `--scenarios` 和 `--layout` 时默认运行 S1–S4。

### 4.1 使用自定义布局

```bash
python scripts/run_three_layer_benchmark.py \
  --layout layouts/multilayer_stack.yaml \
  --viewer --debug-viz --keep-open \
  --output outputs/multilayer_debug.json
```

### 4.2 使用标准场景

下列行为来自使用几何生成器和规则决策的回归用例。具体运行结果取决于模型和场景种子。

- `S1_Light` 为轻度遮挡，FastGate 放行直抓。
- `S2_Moderate_Blind` 为中度盲区，补一次侧视后直抓。
- `S3_Heavy_Blocked` 为重度挡死，L2 提前报告阻挡，随后清一个障碍再抓目标。
- `S4_MultiLayer` 为多层堆叠，按从上到下的顺序清两个障碍后抓目标。

```bash
python scripts/run_three_layer_benchmark.py \
  --scenarios S2_Moderate_Blind \
  --viewer --debug-viz --keep-open \
  --save-som-dir outputs/s2_som --output outputs/s2_debug.json

python scripts/run_three_layer_benchmark.py \
  --scenarios S4_MultiLayer \
  --viewer --debug-viz --keep-open \
  --save-som-dir outputs/s4_som --output outputs/s4_debug.json
```

### 4.3 使用 DashScope 云端 VLM

按顶部配置设置 API Key 和模型。示例关闭 FastGate，便于观察云端决策。请求失败时会回退到规则，可在终端查看决策来源 `source`。

```bash
python scripts/run_three_layer_benchmark.py \
  --layout layouts/multilayer_stack.yaml \
  --vlm-mode vlm --fast-gate off \
  --viewer --debug-viz --keep-open \
  --save-som-dir outputs/vlm_som --output outputs/vlm_debug.json
```

## 第 5 步　无头批量评测、消融和采数

通过 `MUJOCO_GL=egl` 启用无头渲染，省略窗口相关参数。评测结果写入 `--output`，三层评测可用 `--save-som-dir` 额外保存 SoM 图。

### 5.1 三层批量评测与消融

两条命令使用同一抓取配置。第一条使用自适应多视角，第二条切换到固定三视角策略。做清障消融时可将 `--vlm-mode rule` 改为 `--vlm-mode no_clear`，并为该组指定独立的输出文件。

```bash
MUJOCO_GL=egl python scripts/run_three_layer_benchmark.py \
  --scenarios S1_Light S2_Moderate_Blind S3_Heavy_Blocked S4_MultiLayer \
  --seeds 0 1 2 --fast-gate on --vlm-mode rule --nbv-mode adaptive \
  --save-som-dir outputs/bench_som --output outputs/bench_full.json

MUJOCO_GL=egl python scripts/run_three_layer_benchmark.py \
  --scenarios S1_Light S2_Moderate_Blind S3_Heavy_Blocked S4_MultiLayer \
  --seeds 0 1 2 --fast-gate on --vlm-mode rule --nbv-mode fixed_3view \
  --output outputs/bench_fixed3.json
```

### 5.2 单目标配对消融

`--paired` 固定运行 3 种视角策略 × E0/E2 × 引导关/开，共 12 组。为保留 E2 的残差，配置中选 `adapter` 或 `adapter_guided`，并将 `residual_strength` 设为正数。E2 权重由配对模式自动选择。输出目录包含每组 JSON 和汇总 `paired_results.json`。

```bash
MUJOCO_GL=egl python scripts/run_sim_closed_loop.py \
  --family single_side_occluded --target-object tomato --scene-seed 0 \
  --paired --guidance-scale 0.15 \
  --output outputs/sim_paired_tomato_s0
```

### 5.3 深度噪声与多视角证据场消融

`noisy_orbbec` 模拟随距离增加的深度噪声和边缘空洞。三层闭环的初始帧与 L2 补拍现已统一继承 `--camera-mode` 与可复现噪声序列。

```bash
# 三层闭环噪声鲁棒性（可视化把 MUJOCO_GL=egl 去掉，并加 --viewer --debug-viz --keep-open）
MUJOCO_GL=egl python scripts/run_three_layer_benchmark.py \
  --scenarios S2_Moderate_Blind S3_Heavy_Blocked --seeds 0 1 \
  --camera-mode noisy_orbbec \
  --output outputs/bench_noisy_orbbec.json

# 单目标原生 GraspGen-X 噪声实验
MUJOCO_GL=egl python scripts/run_sim_closed_loop.py \
  --family single_side_occluded --target-object banana --scene-seed 0 \
  --generator E0 --guidance-scale 0.0 --camera-mode noisy_orbbec \
  --output outputs/sim_noisy_orbbec.json

# 单视角 vs 三视角证据场配对消融
MUJOCO_GL=egl python scripts/diag_multiview_nbv_evidence_ablation.py
```

### 5.4 采集 Compact v3 训练数据

按场景、目标、种子和初始关节姿态的组合逐个采集。`--generator E2` 未显式传 `--checkpoint` 时自动读取 YAML 中的 Adapter 权重。每个场景在校验通过后写入数据目录，可供 `genx_adapter` 加载。

```bash
MUJOCO_GL=egl python scripts/collect_compact_v3.py \
  --families single_clear single_side_occluded corridor_occluded \
  --target-objects banana apple tomato cucumber radish bottle \
  --seeds 0 1 2 --q-inits home alternate \
  --strategy evidence_nbv --generator E0 --guidance-scale 0.0 \
  --count 32 --passes 1 --topk 20 \
  --output /home/yxdw/project/data/sim_compact_v3_batch1
```

## 第 6 步　回归测试和参数速查

```bash
# 相机、运动学、L2 探针、常驻 CUDA Worker 与三层框架回归
MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 python -m pytest -v \
  tests/test_closing_scan_metric.py tests/test_l2_view_and_collision.py \
  tests/test_persistent_cuda_worker.py \
  tests/test_framework_stage1.py tests/test_framework_stage2.py tests/test_framework_stage3.py

# 打开基础场景，查看机械臂、桌面和腕部相机
python -m mujoco.viewer --mjcf manipulator_grasp/assets/scenes/scene_nero_base.xml
```

| 参数 | 常用值或用途 | 默认值 |
|---|---|---|
| `--config` | 第 2–5 步的抓取、闭环和采集脚本可指定 YAML 路径 | `config/grasp_config.yaml` |
| `--layout` | 布局预览、模型对比或三层闭环使用 `layouts/*.yaml` | 预览必填，其他入口可选 |
| `--family` / `--target-object` | 单目标场景 `single_clear`、`single_side_occluded`、`corridor_occluded`、`clutter_multi`，物体见第 1 步 | 单目标为 `single_clear` / `box`。三层默认目标为 `red_cube` |
| `--scenarios` / `--seeds` | 三层评测的场景列表和场景随机种子列表 | S1–S4 / `0` |
| `--diffusion-seed` / `--count` / `--passes` / `--topk` | 三层闭环采样参数覆盖（与场景 `--seeds` 解耦）；单目标入口用 `--seed` | 读取 YAML（`42` / `32` / `1` / `32`） |
| `--strategy` / `--gate-mode` | 单目标视角策略 `single_view`、`heuristic_nbv`、`evidence_nbv`，门控为 `proximity` 或 `feedback` | `evidence_nbv` / `proximity` |
| `--fast-gate` / `--vlm-mode` / `--nbv-mode` | 三层入口可用 `on` 或 `off`，`rule`、`vlm` 或 `no_clear`，`adaptive`、`fixed_3view` 或 `single_view` | `on` / `rule` / `adaptive` |
| `--generator` | 单目标和采集常用 `E0`、`E2`、`geometric_topdown`。三层用 `graspgenx`、`adapter`、`heuristic` | 由 `grasp_model` 映射 |
| `--adapter-ckpt` / `--checkpoint` | 对比和三层入口用前者，单目标和采集入口用后者 | 对比、三层 Adapter、单目标与采集 E2 均自动读取 YAML 绑定权重；`--paired` 自动选择历史配对权重 |
| `--strength` / `--guidance-scale` | 独立覆盖残差强度与引导步长，互不隐式联动（传 `--strength` 不会意外开启引导；`0.0` 关闭引导） | 由 YAML 和模型模式决定 |
| `--camera-mode` / `--table` | 深度模式为 `clean` 或 `noisy_orbbec`（三层补拍自动继承），桌面为 `tilted` 或 `horizontal`。自定义布局的桌面在布局 YAML 内设置 | `clean` / `tilted` |
| `--filter-mode` / `--table-margin` / `--repair-budget` | 单目标和采集的过滤模式为 `table_only`（桌面净空和 IK）或 `full`（另查障碍碰撞和路径），另可设最小桌面净空（米）和局部修复次数。模型对比也支持 `--table-margin` | YAML 当前值为 `table_only` / `-0.015` / `0` |
| `--q-init` / `--q-inits` | 单目标用前者，采集用后者。支持 `home`、`alternate` 或 7 个逗号分隔的关节弧度 | `home` |
| `--viewer` / `--preview` / `--debug-viz` / `--keep-open` | 打开 MuJoCo 3D 窗口、预览对比或单目标中间结果、输出三层 SoM/抓姿调试图与日志、执行后保留窗口 | 均关闭 |
