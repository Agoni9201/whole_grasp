# Revo 2 的接近轨迹和拇指对握检查

本轮只在 MuJoCo 仿真验证，保留原始姿态、固定 power 六轴闭合、两版 SE(3) Adapter、J15 和所有执行保护。没有重新训练，未连接真机，未调用云端模型。二指工程和共享引导代码经[哈希复核](isolation.log)。备份在项目根 _backup/revo_opposition_20261221。

## 结论与边界

对握检查适合作为可选的执行前过滤。现有证据不支持以包络分替换原接触排序，也不支持将所有抓姿统一改为垂直进给。建议保留 pilot 和原 J15 作基准。若选用垂直模式，应按这条路径重新检查候选可达性。扩量版没有稳定超过 pilot。

[明细](results.csv)及[复核输出](final_check.log)涵盖 16 个仿真场景。每组各 8 场，均为开发实验。dev 复用上一轮相同点云、补拍后关节起点、候选和噪声。new 使用场景种子 11 至 18 和扩散种子 211 至 218，无遮挡方块、苹果、瓶子、番茄、黄瓜，侧挡杯子、土豆、方块。场景定义见 [new.py](new.py)。两版模型都使用同一份 pilot 训练示范排序参数，固定 scale 3、强度 0.5、全程腕部残差、每场两批各 32 个候选，每批保留 16 个。无可执行候选按失败计。每条执行需拇指与其他手指或掌心对握，抬升、移动至持物位、无外部支撑持稳 1 秒共 501 次检查。历史仿真 table_only 的 -15 mm 容差不能作为真机安全参数。

### 只换接近路径，锁定原始选中姿态

|开发场景|pilot|expanded|
|---|---:|---:|
|原路径，沿 TCP 轴 85 mm 后关节插值|6/8|4/8|
|沿 TCP 轴 100 mm 分段直线|6/8|4/8|
|沿基座 Z 轴 100 mm 分段直线|5/8|3/8|

原方案没有选中候选的 1 次仍计失败。后两组都用与示范相同的首个可行预抓 IK 和至多 24 mm 一段的直线 IK，接近方向是两组间的变量。原路径还会在邻物场景尝试另一条肘部支路。两种直线组都没救回扩量版的方块和土豆，诊断记录中闭合前两者位置变化均接近零。垂直组还丢掉一场苹果和一场土豆的可达性。示范与闭环的进给几何和路点已对照，允许桌面接触后的停稳策略、抬升后移动和释放流程仍有差异。J15 生成时的 85 mm 轴向预抓近似保持一致，以隔离执行变化。采集元数据另存实际执行接近模式及距离。

### 允许重新选候选

|组别|接近|原排序 pilot / expanded|对握过滤后沿用原排序|对握过滤并按包络分重排|
|---|---|---|---|---|
|dev|原路径|6 / 4|6 / 4|4 / 5|
|dev|垂直|7 / 4|7 / 4|6 / 4|
|new|原路径|4 / 3|4 / 4|3 / 1|
|new|垂直|4 / 4|4 / 4|3 / 4|

表内每个数字都是 8 场中的持稳次数。开发集侧挡杯子种子 5 改为垂直接近后，pilot 由原候选 11 改选 51 并持稳。该收益依赖重新规划和选姿。附加消融在 dev 原路径中只做对握过滤再按 GenX 原分排序，pilot 和 expanded 分别为 3/8、2/8。

new 的 8 场 × 2 版权重 × 2 条路径共有 32 条配对条件。原排序选中的 15 次持稳全通过包络检查，12 次未对握中提前识别 11 次，另外 5 次掉落均通过检查。应用过滤后，16 次持稳、4 次未对握、6 次掉落、6 次没有可执行候选。直接按包络分重排只有 11 次持稳。dev 的 32 条条件中原排序和原排序加过滤均为 21 次持稳。一次筛掉抓空只能减少无效执行，未必增加成功。条件间共用场景，不能把 32 次当成独立场景。跨权重与接近方向的合计是诊断统计，不代表任何固定部署策略的成功率。

### 实现与复核

- [PowerSweep](../../sim_pipeline/revo_opposition.py)使用独立 MuJoCo 状态，在 13 个固定闭合步进同步从动关节。每个手部碰撞网格近似为 13 对支撑平面。观测点在手坐标系按 2.5 mm 去重，包络外扩 2.5 mm。两侧都需至少 3 个独有点格，重叠部分不计。阈值为开发选择。统计整个闭合轨迹的可见覆盖，无法保证真实同时接触、受力方向或持稳。未观察到的表面也可能导致误筛。实验重排分用较弱一侧点格数除以 1 加首次接触步差和张开时占用格数。未按物体类别调参。
- [成功示范复查](positive.json)中 11 个训练和 11 个验证场景在指令及闭合前实测位姿都通过，不额外计成 44 条示范。训练示范只作检查。测试时仅使用当前可见目标点云和固定手部几何，未用目标真值位姿选抓姿。
- 三层模式只对通过原有可见性和几何筛查的目标候选追加检查。缺证改为 unknown，保留补拍机会。NBV 仍采用简化的手部区域代理。原共享映射器只接纳轴向预抓，垂直模式改用本地扫掠计算。三层方块种子 8 规则模式单视角及[自适应补拍 1 次](three_gate.json)均因证据不足中止。未完成多场景三层验收。
- [复核代码](verify.py)重新核对点云哈希、候选原姿态、重排顺序、补拍后关节、权重哈希与持稳记录。CSV 有 240 条条件记录，其中 48 条基于原选择未变或本就没有路径复用结果，部分策略还会选中相同候选。原选择复现、重新规划及诊断脚本分别为 replay.py、compare.py、ablation.py 和 gate_profile.py。复现新摆位时 new.py 接收分片 0 或 1，已有结果会跳过。完整回归见 [complete_tests.log](complete_tests.log)。

## 使用

在 nero_revo2_simulation 下执行。前两条为离线复核。最后一条需本机 CUDA 和 NVIDIA EGL，复现扩量模型在新摆位黄瓜上的过滤组。将 --revo-opposition-gate 和 --revo-contact-profile 两项替换为 --revo-opposition 可独立测试纯包络排序。--approach-mode 可选 legacy、axis_linear、vertical。原有默认配置不变。

```bash
export MUJOCO_GL=egl PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P=../grasp_simulation/.venv/bin/python
D=outputs/revo_opposition_20261221
"$P" -B -m pytest -q -p no:cacheprovider tests
"$P" -B "$D/verify.py"
"$P" -B scripts/run_sim_closed_loop.py --family single_clear --scene-seed 15 \
  --target-object cucumber --generator E2 --checkpoint outputs/revo_power_20261221/expanded/best.pt \
  --guidance-scale 3 --strength .5 --count 32 --passes 2 --topk 16 --seed 215 \
  --revo-opposition-gate --revo-contact-profile outputs/revo_review_20261221/pilot/contact.json \
  --approach-mode legacy --output "$D/repeat_cucumber.json"
```
