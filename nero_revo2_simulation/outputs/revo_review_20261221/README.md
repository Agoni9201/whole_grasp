# Nero 与 Revo 2 右手专用 Adapter 试训

本次只运行本地仿真，权重及接触排序均需显式指定。没有更改二指工程、真机程序或默认权重。下列结果用于开发和验证训练链路。没有进行实机验证或论文级独立验收。

## 已验证的结果

|场景与顺序|纯 J15|二指 Stage 1 权重迁移 + J15|Revo 2 专用权重 + J15|
|---|---:|---:|---:|
|场景种子 2，扩散 101，原始评分|0/3|0/3|1/3|
|同一候选池按示范接触几何重排|0/3|0/3|3/3|
|场景种子 3，扩散 102，固定上述排序|0/4|未跑|4/4|

- [开发对照](compare.log)先用方块、苹果和瓶子，随后[复用同一候选池](priority.log)确定排序方式。两行不能合并。迁移组为 stage1_1207_reg，各 Adapter 强度 0.5，全程残差，统一引导 16 至 5 步。表中“纯 J15”是关闭 Adapter 后的 GenX + J15。
- [新摆位](fresh.log)加入本次训练和验证未使用的番茄。每物体仅一次，四例共用扩散种子。单目标、无遮挡、clean 相机，真值分割。每次 2 批各 32 个候选，每批保留原分前 16 个，使用相同的观测、起始关节、噪声和预算。终点须持物，拇指与另一指或掌部有正向接触力，连续 1 s 检查 501 次，无外部支撑。[明细](results.csv)及[完整性复核](verify.log)。不能据此推断真实成功率或跨物体泛化。
- 单独的[侧挡方块](side.json)在场景种子 4、扩散 103 下补拍后抓空，0/1。记录了 3 次观测，最终实际 TCP 与计划位置相差约 0.07 mm，物体估计中心沿 TCP 接近方向偏移约 29 mm，闭合后没有形成对握。没有改门槛或重标失败。
- [回归](final_tests.log) 23 项通过。[物理示范图](physical_overview.png)使用独立几何测试。参考快照用相邻 grasp_simulation 的模型和 HOME_Q 重新生成，差异仅在 arm 的 link 和 optical 两项。旧文件留在项目根 _backup/revo2_20261221。测试沿用原接触、抬升、保持和释放要求。

## 训练与适用边界

- [数据划分](split.json)中场景种子 0 用于训练、1 用于验证，每组均为方块、苹果和瓶子。按原场景分组，去噪步骤和候选不作为独立场景。J15 原始 6 次抓取中 5 次未建立接触，1 次未执行。原始记录不改。用相同渲染后端匹配点云哈希和生成时的七轴状态后，单独重放几何示范。6 条均完成抬升、保持和释放。示范采用垂直接近，闭环评估沿候选接近轴并移动至模拟持物位，不能直接比较成功率。
- 训练从零输出的 596 维条件 FiLM 残差网络开始。冻结 GenX，使用 Revo 2 扫掠体。沿用 Stage 1 成功姿态加噪监督，额外对 J15 引导态使用分位置、旋转裁剪的纠正目标。损失为两项 MSE 加权和，引导态权重 0.2。20 轮，验证损失从 0.56948 降至第 19 轮 0.10087，最后一轮回升至 0.11970。[曲线](pilot/curve.json)和[重跑记录](final_check.log)可核对。冻结模型初始化会报告缺少可选 VAE/TSDF 文件，当前使用扫掠体编码和 CAD。
- [权重](pilot/best.pt)只预测 6D 手腕位姿残差，六轴手指使用固定 power 协同闭合。没有复用二指的 180° 对称标签和对称接触训练损失，尚未复现 View80 的全部损失、低转动训练及多种子物理选模。现有 J15 的目标支撑项仍用双侧探针近似，碰撞几何已用灵巧手。三层入口的预检已按六轴手型修复，本次接触排序只在单目标闭环验证。
- [排序参数](pilot/contact.json)仅由训练折成功示范计算，采用目标估计中心与桌面法向在手系中的均值。法向乘 50 mm 换算为等效距离。按欧氏距离从小到大试已通过筛查的候选，仍需轨迹复核。保持原始生成位姿、分数，无强制移心，也不涉及交接选区。

## 复现

在 nero_revo2_simulation 下运行。使用本机 NVIDIA EGL 与 CUDA。示范回放严格核验点云和关节，换渲染后端可能因像素差异中止。

```bash
export MUJOCO_GL=egl PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P=../grasp_simulation/.venv/bin/python
D=outputs/revo_review_20261221
"$P" -B -m pytest -q -p no:cacheprovider tests
"$P" -B "$D/verify.py"
"$P" -B scripts/train_revo_adapter.py "$D/split.json" "$D/refit_01"
"$P" -B scripts/run_sim_closed_loop.py --family single_clear --scene-seed 3 \
  --target-object box --generator E2 --checkpoint "$D/pilot/best.pt" \
  --guidance-scale 3 --strength .5 --count 32 --passes 2 --topk 16 --seed 102 \
  --revo-contact-profile "$D/pilot/contact.json" --output "$D/replay_box.json"
```

复训输出需选新目录。移除排序参数可恢复原始评分。重新采集一小批新场景可运行

```bash
"$P" -B scripts/collect_compact_v3.py --families single_clear --target-objects box apple bottle \
  --seeds 5 6 --generator E0 --guidance-scale 3 --count 32 --passes 2 --topk 16 \
  --capture-states --output outputs/revo_new
"$P" -B scripts/replay_revo_teachers.py outputs/revo_new outputs/revo_new_demos
```

每条采集保留 compact 五文件，旁边的同名目录加 _states 后缀保存 NPZ。按 scene_id、sampler_pass、step、sample_index 对应候选，步骤从 19 到 0，含 x_t、冻结预测 eps_base、实际更新 eps_applied、视觉 embedding 和场景几何。训练清单路径相对清单本身，样例见 split.json。每折采样预算保持一致。

## 后续实拍

在 ../data 查到 214 份 scene_meta.json，213 份标为 nero_2f_100，1 份无明确手型，未用作 Revo 2 训练。混训入口接受相同定义的 revo2_right 数据及独立实拍标签。需要真实安装外参、手型预设、点云与相机外参、桌面、补拍后生成起点、闭合前实测手腕位姿及七轴关节、闭合和持物六轴反馈、最终持稳或失败。中间态可用保留的观测和模型配置离线重放，不必为每个去噪步重新操作手。

实拍接入前先把数据对齐为该工程的 compact 格式和同版本冻结 J15 轨迹。元数据 data_domain 取 real。以 demos 中记录为字段示例，人工确认成功才可写 source=operator_verified_revo2 和 success=true。保留未执行、抓空、掉落和不确定样本另行分析，不将 IK 成功当持稳。真机采集协议和真实混训尚未实测。
