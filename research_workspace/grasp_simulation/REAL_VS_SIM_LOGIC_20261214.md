# 真机与仿真抓取逻辑对照 · 2026-12-14

**建议把真机的失败分流和复拍条件移入仿真，保留仿真按实际抓姿选视角和物理持稳验收的机制。** 两边都缺少一项关键判断。某条轨迹被一个物体挡住后，还有没有值得检查的替代抓姿？没回答这个问题，就可能多搬一个东西。

## 对比范围

核对时 [GitHub main](https://github.com/Agoni9201/whole_grasp/commit/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a) 与本地 `../whole_grasp_latest` 同为 `18531fa`。仿真采用当前工作区顶层的 `grasp_simulation`，与[上次审查](LOGIC_AUDIT_20261214.md)的[代码指纹](outputs/logic_audit_20261214/source.sha256)一致。没有拿真机仓库内附带的旧仿真做基准。

真机重点追踪 [工作流](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/workflow.py#L148-L156) 中的 `sim_evidence_nbv` 加 `--enable-clear-obstacle` 分支，并对照 [香蕉示例](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/HRI_TEST_COMMANDS.md#L433-L477) 的设计意图。未取得实际运行命令或对应真机日志。以下涉及机制和离线构造的结果，不能推断实际成功率、误清率或耗时。

- **默认值有区别。** [原始 CLI](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/cli.py#L422-L455) 默认 GraspNet，主动观察默认关闭，策略为 legacy。选择 GenX 后默认 B0。[orbbec-multi 配置](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/scripts/run_grasp_safe.sh#L12-L33) 预置 GenX、主动观察和两帧要求，仍需另行指定上述策略和清障。香蕉示例要求三帧。独立的 `--occlusion-guided-grasp` 才有轻遮挡先单抓、严重遮挡先清等分支。当前 [NBV 选择器](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/probabilistic_nbv/selector.py#L607-L624) 还会拒绝同时启用 `active_grasp_feedback`。
- **示例已过期。** 本地解析 `--genx-adapter-model E3` 返回退出码 2，示例无法原样启动。[新分组](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/genx_adapter/README_REAL_EXPERIMENTS.md#L9-L18) 中，与仿真三层 benchmark 默认模型最接近的是 `B3_global`，位置和旋转残差都设为 0.5。真机参数默认都是 1.0。`Ours` 用 Stage 1 加在线 J15。核对了两端 Stage 1、2A、2B1 对应权重的 SHA-256，分别相同。这里仅对齐权重和强度，不能把 E3 直接当成任意新组，也不能据此认为输入、修正和规划都相同。

## 从大模型到抓取完成

| 环节 | 真机的处理 | 对照仿真后的判断 |
|---|---|---|
| 目标和大模型 | 先确定目标，结合可见与完整轮廓估计、深度和规则筛查。选定分支执行时，仅在有可清候选且没有传入规划碰撞证据时咨询 VLM。它能建议尝试目标、选障碍或停止。目标 ID 为 0，候选用当前帧局部编号。[入口](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/clear_policy.py#L831-L930) · [解析](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/vlm_clear_decision.py#L137-L203) | 真机对模型权限的限制更合理。测试中 `[999,2,1]` 选 2，全无效编号则停止。仿真会接受 999 并在查刚体时异常。仿真脚本默认走 rule，两端均不能假定每轮调用模型。 |
| 初始遮挡 | 有可操作对象才进入选择。目标遮挡高但无法确定障碍时可强制多看。若显式开启最大可见物兜底，目标缺失时会将最大可见物列为候选。[清障条件](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/clear_policy.py#L832-L901) | 先限范围有用。但“面积最大”和仿真的“位置最高”一样，都无法证明遮挡关系。需要区分漏检、出画、遮挡和场景中无目标。 |
| 主动观察 | [选择器](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/probabilistic_nbv/selector.py#L746-L764) 过滤已执行机位，用已接受观测更新证据。[评分](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/sim_view_evidence.py#L24-L45) 使用两个相差 90° 的俯抓假设，估计接触区、扫掠区、冲突区的可见增益和运动成本。[角度新颖度](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/sim_view_evidence.py#L65-L107) 只相对初始视线计算。 | 真机的机位执行复核和无效帧处理可借鉴。仿真 [active_bridge.py](sim_framework/active_bridge.py#L516-L589) 能按实际候选的待验证区域选视角，更贴合斜抓、侧抓。真机不同机位 ID 仍可能产生相似视线。仿真也有同一曝光重复计票的问题，双方都应按新增可见区域算证据。 |
| 抓姿与路径 | [生成](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/graspgenx_integration.py#L193-L227) 后有桌面网格筛查、开口、可达性、流程预检，部分配置可再修正失败候选并保留淘汰原因。[规划入口](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/grasp_workflow.py#L1522-L1586) | 真机对抓姿变换后的执行条件检查较完整。不同实验要记录原始候选数、截断后数量、已预检数量、修正和最终选中来源。不能把搜索、修正收益直接归给 Adapter。 |
| 最终规划失败 | 此次目标抓取规划失败且尚未发出该次动作、有确认观测、恢复状态合格、还有清障轮数，才进入复拍归因。仅记录指定阶段的环境预检负裕量。[工作流](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/workflow.py#L457-L486) · [来源](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/collision.py#L2652-L2658) | 这是最该借鉴的一段。没有当前物体的匹配证据就不沿此分支清障。它还不能证明候选搜索充分，详见下文。 |
| 执行和恢复 | [安全启动脚本](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/scripts/run_grasp_safe.sh#L78-L98) 打开路径、运行期碰撞、力矩保护和抓后重规划。已动作的失败要与纯规划拒绝分开。确认抓空、恢复到观察位、同一目标重识别、重试次数允许，才能再规划。[目标](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/workflow.py#L526-L563) · [清障](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/clear_policy.py#L1211-L1292) | 真机更严谨。仿真应先让旧计划与图像失效，再判断是否还有重试额度。尤其要防止第二次清障失败后沿用旧帧抓下一个。真机复拍确认找回目标也不能单独证明障碍已退出通道。 |
| 成功验收 | [持稳检查](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/experiment_log.py#L369-L444) 默认 5 次，间隔 0.1 s，允许宽度漂移 2 mm，力比可用时也参与判断。另有独立物理标签。[训练记录](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/genx_training_log.py#L812-L823) | 仿真能直接检验正确物体的抬升、双指受力及连续持稳 1 s，物理验收信息更充分。真机总日志的成功字段要单独解释。 |

## 三个最影响决策的问题

### 1. 一个物体挡住过抓姿，是否必须搬它？

真机[关联算法](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/clear_collision.py#L47-L114)把预检失败点投回新 RGB-D 帧，按 1 mm 网格去重，在 5×5 邻域内要求三维距离不超过 12 mm。排除只有检测框的实例、目标匹配和多实例歧义。按终点证据、独立点数和裕量排序。[离线测试](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/tests/test_clear_fail_closed_flow.py#L77-L127)中，低分细棒确实能优先于高分盒子，深度偏差 30 mm 后不会清。碰撞证据来自预检，不代表发生了实际碰撞。

**还缺一个条件。** 一个独立点就能使物体入选，排序没有检查其它方向的抓姿能否绕过它。仿真[红方块对照](outputs/logic_audit_20261214/counter.log)中，前六条包含四次低包碰撞、两次 IK 失败，第七条成功抓稳，低包留在原位。即使精确识别出低包，仍可能做一次多余清障。此处说明迁移该函数不足以消除问题，未在真机重现红方块。

建议按抓姿记录失败类型、受阻物体、位置、验证状态和剩余候选。预算耗尽时先尝试少量方向差异大的候选，保留“搜索尚不充分”状态。可在仿真副本中临时移除被指认障碍，再复查原失败路径，统计解除阻挡的比例。该对照只用作离线验证。

### 2. 看不到更多角度，是否真的需要清障？

[观察提前停止](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/probabilistic_nbv/selector.py#L830-L854)时，如果仍有观察预算、未拿到可用抓姿且发现可清障碍，可能进入 `sim_evidence_clear_pending`。在未达到最低观测数时，抓姿探测可能根本没有执行。[VLM 摘要](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/vlm_clear_decision.py#L181-L186)仍会写入 `UNGRASPABLE`，把这轮合格候选都列为阻挡，历史已清、失败记录均为空。这条路径与最终规划失败后的碰撞归因分开。

- 若模型建议尝试原目标，清障函数会返回原观测。[上层](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/workflow.py#L343-L355)把“未发生清障”归为 `CLEAR_FAILED`。离线注入原观测返回，确实没有调用目标规划。观测数不足时停止有合理性，问题在于日志将未清、无法继续看和清障动作失败混在一起。
- 合法格式但 ID 全无效会停止。缺密钥、服务异常或队列类型非法则可能回退到首个规则候选。两类结果会引导不同的后续动作。建议为每种情况单独记录原因和回退条件，保留现有执行确认及保护。

### 3. 流程成功能否计入物理成功率？

[动作函数](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/grasp_workflow.py#L2715-L2724)采样后记录持稳结果，常规结束和仅完成验证性抬升都可能[返回 SUCCESS](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/grasp_workflow.py#L2784-L2797)。[交接分支](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/workflow.py#L494-L508)会在已有实验状态但持稳未确认时拦截交接。[总日志](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/experiment_log.py#L465-L490)按返回状态写入 `outcome.success`。

本次向真实工作流注入模拟执行完成结果。闭合参考宽度为 30 mm，后续 5 次均为 25 mm，力保持不变。使用仓库的持稳函数及日志函数。[结果](outputs/logic_audit_20261214/real_compare/probe.log)如下。

| 分支 | stable | outcome.success | 实际调用交接 |
|---|---|---|---|
| 普通抓取 | false | true | 否 |
| 开启交接 | false | false | 否 |

这证明日志字段能与持稳判定分离。不能据此认定发生了真实掉落。建议分列动作完成、验证抬升、持稳代理指标、正确物体物理成功和交付完成。人工标注未知保留为未知，单列覆盖率。

## 建议先做的三项仿真回归

1. 对 [state_machine.py](sim_framework/state_machine.py#L424-L533) 加入动作后观测失效测试。连续两次清障动作失败后，禁止下一物体拿到动作前的旧帧。恢复或身份确认失败则停止。
2. 对 [vlm_arbiter.py](sim_framework/vlm_arbiter.py#L379-L393) 加入同帧候选约束。覆盖越界、空值、重复、目标自身、已失效 ID 和服务不可用。对抓空、纯 IK 失败、目标丢失分别测试，不能单凭这些状态自动选最高物体。
3. 同时保留红方块第七候选和[同帧复制反例](LOGIC_AUDIT_20261214.md#L31-L42)。要求剩余可行候选不会被直接判为必须清障，完全相同的曝光也不会改变抓姿准入。按场景跟踪成功率、额外清障数、补拍数、预检数和总时间。

## 验证边界和复现

从 `whole_grasp_latest` 目录使用 `../grasp_simulation/.venv/bin/python -B` 运行 [probe.py](outputs/logic_audit_20261214/real_compare/probe.py) 或 [offline_tests.py](outputs/logic_audit_20261214/real_compare/offline_tests.py)。后者针对本工作区的 LFS 指针和目录结构，使用临时目录和与指针 SHA-256 相同的本地网格，给测试中模拟的 worker 指定可用解释器，硬件 SDK 和未用的变换、XML 导入用调用即报错的占位对象隔离。未运行真实 worker、在线 VLM、相机或机械臂，未修改两端运行代码和配置。

[选定测试结果](outputs/logic_audit_20261214/real_compare/offline_tests.log)为 106 项通过，另有 10 个子测试通过。涵盖清障、重识别、独立遮挡策略、Adapter 接入、GenX 主流程、闭合位姿及清障后重新观察。扩大到整个 NBV 选择器文件时，29 项因历史回放档案缺失未能初始化，另 1 项缺 `coal`。当前[实际选择入口](https://github.com/Agoni9201/whole_grasp/blob/18531fa528ade6e57e5ecc2a2fc2ea97aac9248a/real_nero_grasp/probabilistic_nbv/candidate_views.py#L133-L147)读取 `selection_json`，本地能加载 85 个候选。这只验证了候选加载，未验证完整机位执行。
