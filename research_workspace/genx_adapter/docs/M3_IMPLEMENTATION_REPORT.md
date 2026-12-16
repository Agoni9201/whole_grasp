# M3 轻量评分器与候选重排

在两个已知场景的独立 seed 44 上，融合排序将原 Top-1 的双约束命中从 **2/8 提高至 3/8**，同时 Top-5 从 **4/8 降至 3/8**，选中抓姿的原分均值从 **0.962 降至 0.835**。这次结果显示 Top-1 有小幅改善，同时存在 Top-5 和原分的代价。当前证据限于 CAD 桌面检查与 SciPy 终点 IK。

## 模型与验证

- MLP 为 `558 → 64 → 32 → 1`，SiLU，37,889 个参数。训练使用 seed 42 的 40 条原高分保留池，组均衡聚合。损失为 masked BCE + 0.5 × pairwise softplus，每组使用原评分最高的至多 10 条明确负例与正例配对。训练每轮排除 8 条未知标签；未知候选在评估时正常参与排序。训练归一化只从已知标签的训练候选估计。
- CPU 单线程，AdamW 学习率 0.001、权重衰减 0.0001、梯度裁剪 1.0、80 轮。固定池 20 步损失从 1.013 降到 0.606。正式训练损失从 1.028 降至 0.637，每轮 880 对。GenX、判别器与 Adapter 的权重沿用 M2。
- seed 43 用于 checkpoint 与 β 选择。按验证 Top-1、Top-5、首个通过者排名依序比较，checkpoint 并列时依序比较验证 BCE 和较小 β。预设 β 为 0、0.05、0.1、0.2、0.5、1、2，选择第 **72** 轮、**β=2**。β 位于试验网格上界，尚无证据支持部署最优值。seed 44 由独立进程严格重载已选权重后评估。

## 留出 seed 44，同一 40 条候选池

| 方法 | Feasible@1 | Feasible@5 | 平均首个通过排名* | Top-1 未知数 | 选中平均原分 |
|---|---:|---:|---:|---:|---:|
| GenX 原分 | 2/8 | 4/8 | 17.75 | 0 | 0.962 |
| 离线 Oracle | 6/8 | 6/8 | 11.00 | 0 | 0.920 |
| MLP | 3/8 | 3/8 | 14.63 | 2 | 0.827 |
| 原分 + MLP | 3/8 | 3/8 | 15.75 | 1 | 0.835 |

\* 每组真实首通过排名保留在指标 JSON。保留池无已确认通过者的组，在计算均值时使用惩罚值 41。

### λ=0.5

| 方法 | Feasible@1 | Feasible@5 | 平均首个通过排名 | 选中平均原分 |
|---|---:|---:|---:|---:|
| GenX 原分 | 0/2 | 1/2 | 10.50 | 0.964 |
| 离线 Oracle | 2/2 | 2/2 | 1.00 | 0.927 |
| MLP | 1/2 | 1/2 | 4.50 | 0.819 |
| 原分 + MLP | 1/2 | 1/2 | 7.50 | 0.853 |

融合在萝卜 λ=0.5 组选中通过者。香蕉 λ=0、0.1 的留出组全量分别有 5、6 条双约束通过候选，原筛选后的 40 条池均为桌面拒绝。因此该 seed 的保留池 Oracle 上界为 6/8。λ=0.5 两组仍均有通过者，适合继续比较重排。现有结果没有把强度或评分融合定为部署参数。

## 耗时与复现

以 40 条的已取得输入块为起点，单线程 CPU 测量拼接、标准化、前向、融合和排序，预热后共 800 次。中位 **0.122 ms**，P95 **0.127 ms**。该计时复用 GenX 生成时拿到的嵌入，未计入点云编码、CAD、IK 或完整规划。真实独立场景、Nero TRAC-IK、路径与执行结果待验证。

```bash
RUN=genx_adapter/outputs/m3
genx_adapter/.venv-m0/bin/python -m genx_adapter.infer \
  --weights genx_adapter/outputs/m1/adapter.pt --seeds 42 43 44 \
  --output "$RUN/generation.json"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
genx_adapter/.venv-m0/bin/python -m genx_adapter.evaluate_m2 \
  --generation "$RUN/generation.json" --output "$RUN" --workers 12
genx_adapter/.venv-m0/bin/python -m genx_adapter.build_m3_dataset --run "$RUN"
genx_adapter/.venv-m0/bin/python -m genx_adapter.train_m3 --run "$RUN"
genx_adapter/.venv-m0/bin/python -m genx_adapter.train_m3 --run "$RUN" --test-only
```

[数据审计](M26_DATASET_REPORT.md) · [逐组测试结果](../outputs/m3/test_metrics.json) · [训练曲线 CSV](../outputs/m3/learning.csv) · [评分器权重](../outputs/m3/reranker.pt)
