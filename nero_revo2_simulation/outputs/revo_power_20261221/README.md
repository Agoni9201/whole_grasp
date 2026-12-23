# Revo 2 固定 power 闭合与腕部 Adapter 开发记录

本轮保留 Revo 2 的 [pilot 权重](../revo_review_20261221/pilot/best.pt)、原 J15 目标支撑与 [pilot 接触排序](../revo_review_20261221/pilot/contact.json)作为仿真开发参考。所有 Adapter 和排序需显式选择，未改默认权重。独立于二指部署版。未用真机或云端模型。

## 配对闭环

|仅改变的一项|场景构成|参考持稳|实验持稳|新增成功 / 丢失成功|
|---|---|---:|---:|---:|
|原双探针换为 power 中心支撑|无遮挡 4、侧挡 2、杂物 2|5/8|4/8|0 / 1|
|原试训权重换为扩量权重|无遮挡 4、侧挡 4|6/8|4/8|0 / 2|

[逐场记录](results.csv)最后一列给出源文件。[校验](verify.py)核对父场景、模型输入点云哈希、障碍布局、初始噪声、生成和规划关节、相机、手型、引导参数、权重及排序来源。每组每场只执行一次，未执行计失败。通过预检后需要实际闭合、抬升、移动至模拟持物位并通过 1 秒持物检查，成功记录均有 501 次采样。每场两批各 32 个候选，每批保留原分前 16，E2 强度 0.5，全程腕部残差，J15 第 16 至 5 步，scale 3，保留原 table_only 筛选和 -15 mm 仿真容差。该容差不能用作硬件安全设置。

两组共用场景种子 3、扩散 102 的无遮挡方块、苹果、瓶子和番茄。参考取上一轮同配置保存结果。两行有重叠，不能合并。均为小样本开发检查，使用干净的仿真深度和真值分割，无独立验收或真实成功率结论。

- 支撑项比较使用视角预检修复前的代码。侧挡方块为种子 4 / 103，侧挡瓶子、杂物苹果和杂物方块为 7 / 107。新支撑丢失苹果，已形成对握但持物途中掉落。侧挡方块两组都未形成对握。杂物方块原组无方案，新组接近时触发邻物接触保护。[支撑对照](compare.log)和[单次入口](side_power.log)。
- 扩量权重比较使用修复后的预检。侧挡杯子、土豆各取种子 5、6，扩散 109。两组都没有抓起杯子。扩量权重丢掉无遮挡方块和一场土豆。对应拇指接触力均为 0 N，后者仅中指和无名指接触。估计物体中心在 TCP 接近轴上的坐标由 17.6 变成 29.9 mm、9.08 变成 23.48 mm。这一数值基于观测估计，不能单独当作深度或失败原因。瓶子成功时也可超过 30 mm。没有按单一物体设规则。明细见 [无遮挡](clear.log)、[杯子](cup.log)、[土豆](potato.log)。
- 另测三层入口，只测单视角方块 8 / 110。扩量权重在[原排序](three_layer.json)和[按训练示范接触几何排序](three_ranked.json)下首轮均选 E2:10，预检通过，闭合后未保持目标接触，随后证据不足而结束。两次均使用本地规则，云端调用 0。该入口只在 supported 的目标候选中按当前点云重新排序，保留原 NBV 分数与轨迹复核。未验证完整三层多视角性能。

## 数据和隔离

[清单](split.json)包括原 6 场和新增的 16 场。按父场景和点云哈希隔离，训练种子 0、5，验证种子 1、6。两个折均含 5 个无遮挡物体和 3 个侧挡物体的新增摆位。侧挡杯子、土豆未进训练或验证，无遮挡的同类物体参与了训练。这是跨布局检查。J15 轨迹只提供冻结模型的去噪状态，最终失败抓姿、失败标签和失败统计均不参与优化。监督来自同一观测和起点下独立回放并完成接触、抬升、保持与释放的正例。示范用垂直接近，闭环沿候选接近轴，轨迹有差异。

固定手部指令 [1.57, 0.88, 0.8, 0.8, 0.8, 0.8] rad。网络只输出 6 维腕部 SE(3) 残差。训练目标为成功姿态加噪 MSE + 0.2 × 引导态纠正 MSE，按实际生效的 J15 更新轨迹和最低噪声阈值筛选。训练、验证各 11 个正例和 4224 个可用纠正状态。缓存按场景均匀抽样。旧 6 场重训后[权重张量完全一致](parity.log)。扩量训练 20 轮，[验证损失](expanded/curve.json)从 0.57639 降至第 16 轮 0.12328，第 20 轮为 0.12437。[扩量权重](expanded/best.pt)仅供研究。不同折的损失不能直接比较。本轮没有经过确认的 Revo 真机示范。

采集第 17 场侧挡杯子时，[食指远端与邻瓶接触](bad_view.json)，关节跟踪误差最大 0.036 rad。旧视角检查依赖碰撞几何名称，漏掉无名称的 Revo 碰撞网格。单目标拍摄预检现通过手部刚体 ID 纳入 17 个碰撞体，按观察点云检查手部和目标、障碍，手部点云检查增加到 6 mm 余量。观察时不允许接触目标。原跟踪保护保留。[修复后](after_view.log)从 247.5° / 45° 改选 225° / 30°，侧拍和返回完成。后 4 场直接用于配对闭环，没有加入采集清单。视角检查只覆盖可观测几何，不能保证隐藏区域无碰撞。

可选 --revo-power-support 只在 Revo 仿真单目标入口启用，校验 revo2_right、power 和权重身份。用训练示范的物体中心手系均值作为一个局部探针，用当前点云估计的物体中心作为一个目标点。沿用原平方距离实现，桌面、障碍、TCP 枢轴未变。只参与去噪引导，不平移生成后的抓姿。--revo-contact-profile 独立控制排序。二指 View80、J15 和共享工程的代码、配置、权重抽查清单见 [isolated.sha256](isolated.sha256)。修改前源码备份在 ../_backup/revo_power_20261221，原始支撑对照所用的视角代码见该备份的 sim_pipeline/planner.py 和 fusion_nbv.py。

## 复核

在 nero_revo2_simulation 下执行。离线校验无需 GPU。复训和仿真使用本机 NVIDIA EGL 及 CUDA。原始场景来自 [采集](capture.log)和[两批](replay_early.log)[回放](replay_next.log)，保留采集中断栈。复训请给新目录。compare.py 和 expanded_check.py 会复用已有结果，verify.py 会重建 results.csv。

```bash
export MUJOCO_GL=egl PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P=../grasp_simulation/.venv/bin/python
D=outputs/revo_power_20261221
B=outputs/revo_review_20261221
sha256sum --quiet -c "$D/isolated.sha256"
"$P" -B -m pytest -q -p no:cacheprovider tests
"$P" -B "$D/verify.py"
"$P" -B scripts/train_revo_adapter.py "$D/split.json" "$D/refit01"
"$P" -B scripts/run_sim_closed_loop.py --family single_side_occluded --scene-seed 5 \
    --target-object potato --generator E2 --checkpoint "$B/pilot/best.pt" --guidance-scale 3 \
    --strength .5 --count 32 --passes 2 --topk 16 --seed 109 \
    --revo-contact-profile "$B/pilot/contact.json" --output "$D/repeat_potato.json"
```
