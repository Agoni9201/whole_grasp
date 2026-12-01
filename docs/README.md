# 项目文档导航

整理日期：2026-11-21。先按问题选一个入口，日期文件已合并进主题文档，不必逐个翻找。

## 日常只需看这几个入口

| 需求 | 文档 |
| --- | --- |
| 工程做什么、怎样分模块 | [项目说明](../README.md) |
| 当前决定、已验证结果和下一步 | [研究进度](../RESEARCH_STATUS.md) |
| 可复制的运行/测试命令 | [HRI测试命令](../HRI_TEST_COMMANDS.md) |
| 常用入口速查 | [easychange](../easychange.md) |

## 按研究主题查阅

| 主题 | 内容 |
| --- | --- |
| [主动感知](../research/ACTIVE_PERCEPTION.md) | NBV、跨视角融合、MGPC、桌面工作区及实现核查 |
| [观察与清障方案](../research/OBSERVATION_AND_CLEARING.md) | 单视角门控、早期清障、实测/预测接触证据；仍按方案状态阅读 |
| [GraspGenX](../research/GENX_EXECUTION.md) | 网络生成、候选适配、auto推进、姿态修正、耗时和改网讨论 |
| [GenX训练数据](../research/GENX_TRAINING_DATA.md) | 五文件、坐标/时刻、标签、来源与核验 |
| [人机交接](../research/HANDOVER.md) | 人手视觉、跟随、视觉/力矩融合与释放机制 |
| [交接数据与实验](../research/HANDOVER_DATA.md) | 采集、标注、RF/LR、模型修订和组会实验记录 |
| [MIT控制与J1排查](../research/MOTION_CONTROL.md) | 参数含义、振荡证据、恢复/整定方案和停止历史 |

## 工程与文献

| 文档 | 内容 |
| --- | --- |
| [文献研读](LITERATURE_REVIEW.md) | Top10、融合/抓取专项、网络创新、GenX短期路线 |
| [代码导读](engineering/CODE_GUIDE.md) | 原STEP4逐函数导读；按原核对日期阅读 |
| [迁移与SDK历史](engineering/MIGRATION_HISTORY.md) | 原STEP1–3；代码草案和历史验收结论 |
| [历史问题与配置](engineering/TROUBLESHOOTING.md) | 原issue、OPEN_ISSUES、抓取诊断和快记说明 |

## 维护规则

- 运行命令更新到HRI_TEST_COMMANDS.md；easychange只链接，不再复制命令。
- 同一主题继续更新对应主题文档；普通讨论、补充解释和当天进展不再另建日期Markdown。
- 原始实验目录中的README、数据、图表和验证报告保留原位置，主题文档链接证据。
- 方案、已实现、离线通过、实物成功分开记录。历史段落中的“当前”只指原记录日期，不自动覆盖较新的决定。
- 第三方说明、模型许可证、局部工具README和标定说明保留原位置。

本次完整原文备份及旧路径对应表在[整理记录](../artifacts/documentation_cleanup_20261121/manifest.json)，备份为同目录source_documents.zip。整理只改文档，不修改运行代码、命令参数、模型或实验数据。
