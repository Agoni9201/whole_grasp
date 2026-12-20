GenX 残差 Adapter 跨机器迁移文件清单（2026-11-25）

本包是已训练模型、共用网络代码和接入参考资料包，不是已接好Nero在线控制的部署成品。
本包没有运行训练、GenX完整采样或机器人运动。后续CPU加载检查仅复算保存的Adapter输入/输出探针。
原始权重逐字节复制，未重新序列化或修改参数。大体积GenX底座权重及完整上游工程需要另外携带。

一、三份权重

| 方法 | 本包内文件 | 原始文件 | 选择依据 |
|---|---|---|---|
| E1 | weights/E1/adapter.pt | genx_adapter/outputs/m1/adapter.pt | 原48条全量拟合第40轮末轮，未提供独立验证best |
| E2 | weights/E2/validation_best.pt | genx_adapter/outputs/round2/E2/validation_best.pt | 验证最优，第109轮 |
| E3 | weights/E3/validation_best.pt | genx_adapter/outputs/round2/E3/validation_best.pt | 验证最优，第68轮 |

E1不能称为“验证最优checkpoint”，它是本次对照沿用的历史M1基线。E2、E3使用best，不用last。
三者共用同一网络结构、输入编码和GenX身份，无需三套model.py。每份Adapter有694,662个参数。
每份文件内已保存architecture、metadata和state_dict，文件大小约2.7MiB。
MODEL_MANIFEST.json记录了来源、字节数、SHA256、epoch、训练目标数及探针路径。

二、本包包含的代码和资料

```text
genx_adapter/
  __init__.py
  model.py                    共用FiLM Conditional ResMLP与load_adapter
  data.py                     scene_geometry等17/6/7/9维条件构造及坐标约定
  frozen_genx.py              冻结模型加载、身份校验、原Scheduler适配
  infer.py                    每步融合eps_base + lambda * delta_eps的离线参考实现
  verify_checkpoint.py        仅依赖PyTorch的独立CPU重载验证
  scripts/audit_compact.py    上述模块直接导入的坐标、URDF及点云辅助函数
weights/E1/adapter.pt
weights/E2/validation_best.pt
weights/E3/validation_best.pt
probes/E1/load_probe.pt
probes/E2/load_probe.pt
probes/E3/load_probe.pt
metadata/                     架构、特征、GenX身份、lambda和外部文件哈希
reference_assets/             对应Nero 100mm夹爪资产和两份不同用途的URDF参考
environment/                  源机器Python与依赖版本记录
evidence/                     训练参数、训练指标及独立场景离线指标
```

单独恢复Adapter只需要PyTorch、model.py和对应.pt；作为包导入时同时保留__init__.py。
完整GenX推理还需要后述GenX底座、库、夹爪资源和在线条件输入。只有Adapter文件无法独立生成抓姿。
data.py、infer.py带有离线Dataset接口，不能把它们的原默认命令误当成已接好相机和机器人的实时入口。

三、另外必须保存或核对的GenX底座

来源根目录：/home/yxdw/project/whole-grasp/third_party/GraspGenX/
建议保存这份本地工程，排除其.venv、__pycache__和无关缓存；保留源码、实际版本信息、配置、权重与Nero资产。

至少包含下列内容：

```text
graspgenx/                                      完整源码，包含实际ptv3vanilla和夹爪编码实现
pyproject.toml
LICENSE
ext/graspgenx_checkpoints/release/gen/config.yaml
ext/graspgenx_checkpoints/release/gen/epoch_736.pth
ext/graspgenx_checkpoints/release/dis/config.yaml
ext/graspgenx_checkpoints/release/dis/epoch_1056.pth
assets/x_grippers/nero_2f_100/                   整个目录及meshes子目录
```

生成器checkpoint约1.21GB，判别器checkpoint约0.484GB，合计1,694,807,820字节；本包未复制这两份大文件。
两个config.yaml也应原样保存，不能只搬.pt/.pth而遗漏配置。
外部文件的实际路径、字节数、SHA256见metadata/external_genx_files.json。
本地GenX版本记录为 b9429097728cb1c430dd78b92edf17ba318aad03。
metadata/genx_identity.json含训练时的身份，metadata/genx_python_source_sha256.json记录迁移时全部Python源码哈希。

当前load_adapter(expected_genx=...)严格比较身份，其中包含Git commit。目标机应保留对应checkout/版本信息。
只拷贝graspgenx目录而丢掉.git，再直接使用当前FrozenGenX，可能因commit从该值变成None而被拒绝。
保存完整对应GenX工程及其版本信息，或在目标机使用同一checkout并逐项核对源码、配置、资产和checkpoint。
不要通过删掉身份检查来让不同版本加载通过。

nero_2f_100资产需要config.json、points.json、gripper.urdf、coll_mesh.obj、vis_mesh.obj及meshes/。
本包reference_assets/nero_2f_100是对应资产的精确副本，原GenX目录中的位置也需按其加载逻辑保留。
当前审计模型使用100mm夹爪开口；其他夹爪资产不是同一个条件输入。

四、真机工程中需要保留的文件和在线接入

保留目标机器实际运行的whole_grasp工程及现有IK、碰撞、路径规划和驱动配置，重点为：

- tools/run_graspgenx_worker.py：实际推理worker。当前本地快照缺少此文件，应从实际运行版本保留。
- real_nero_grasp/graspgenx_integration.py及它依赖的现有工程模块。
- manipulator_grasp/nero_urdf/agx_arm_urdf/nero/urdf/nero_description.urdf及其引用的网格：IK与七轴限位归一化。
- models/nero_with_gripper.urdf及其引用网格：夹爪canonical asset到硬件TCP的变换。
- 目标机器实际使用的相机标定、TCP偏移、桌面参数、关节顺序、TRAC-IK和路径规划配置。

两份URDF用途不同，不能互相替代，身份见metadata/robot_urdf_roles.json。
reference_assets中的URDF仅作对应版本参考；它们不包含完整机械臂的全部网格与控制工程。
标定应对应实际相机/机器人安装，不能直接套用训练场景的相机外参或桌面高度。

本地whole_grasp未调用genx_adapter，拷贝这些文件不会自动启用Adapter。后续接入必须完成：

1. 在实际worker中选择并加载E1/E2/E3中的一份Adapter；三份用于切换对照，不同时相加。
2. 从当次GenX去噪输入获取真实512维物体特征，使用实时环境点云、桌面、基座变换和生成开始时的七轴关节角。
3. 按data.py和metadata/features.json构造z_env17、z_table6、q_cur7、z_frame9，与物体特征拼成551维条件。
4. 每步用当前x_t、原eps_base、t和条件预测6维delta_eps；原位置/旋转Scheduler分别消费融合后的预测。
5. 保留原Discriminator、候选预算及最终Nero实际IK、碰撞和完整路径安全检查。

保持r3_so3、kappa=3.27、米/弧度、base_link/TCP/canonical asset变换与训练一致。
q_cur取生成开始状态，不混用采样后变化的q_planning_start。
lambda来自metadata/inference_options.json中的已锁定离线试验设置，本次三份Adapter对照均为0.75，原GenX为0。
这不是已经通过真机验证的部署参数。仅确认桌面和数值终点IK不等于完整路径或物理抓取通过。

五、依赖与数据

当前实测环境：Python3.11.18、PyTorch2.7.1+cu128、Diffusers0.11.1。
完整版本表见environment/versions.json和package_versions.txt。GenX_pyproject.toml.reference是原项目声明参考。
该pyproject中torch上限与本机实际验证版本有差异，不能把参考文件当成目标GPU的无条件一键安装方案。
在目标机器按其GPU/CUDA与原GenX运行环境重建/核对依赖，本包没有安装环境或驱动。
.venv-m0目录、Conda的genx-adapter符号链接和本机编译缓存不在本包中，链接本身不是可迁移环境。

在线推理应使用当前采集数据，不需要用训练ZIP作为网络输入。
如果还要原样复现现有round2离线测试，则另带清洗manifest、A_clean_targets.jsonl、五份源ZIP和round2/evaluate相关代码。
不要用保存的训练物体特征、z_env或关节状态充当所有真机场景的条件。

六、另一台机器上的最低限度加载检查

先准备兼容的PyTorch环境，在解压后的本目录中运行：

```bash
sha256sum -c SHA256SUMS

python -m genx_adapter.verify_checkpoint --weights weights/E1/adapter.pt --probe probes/E1/load_probe.pt
python -m genx_adapter.verify_checkpoint --weights weights/E2/validation_best.pt --probe probes/E2/load_probe.pt
python -m genx_adapter.verify_checkpoint --weights weights/E3/validation_best.pt --probe probes/E3/load_probe.pt
```

这里只在CPU上复算Adapter探针，既不加载GenX完整模型，也不启动机器人。
通过此检查只能说明文件和Adapter加载计算正确，在线特征接入、原20步采样及真机运动仍需后续独立验证。
本机的加载检查结果见LOAD_VERIFICATION.json。

最小加载代码：

```python
from genx_adapter.model import load_adapter
adapter, metadata = load_adapter('weights/E2/validation_best.pt')
adapter.eval()
```

正常推理无需保存training_state_last.pt、AdamW状态、TensorBoard日志或训练曲线；本包evidence保留了小体积的追溯资料。
