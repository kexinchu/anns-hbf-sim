# HBF-ANNS research assets

[GitHub 全新 clone 复现检查与可下载输入](reproducibility/2026-12-08/README.md)：包含当前 CPU 验收、历史回放恢复、仍缺输入及逐文件清理边界。

本仓库同时保存当前模拟器、冻结研究代码和历史证据。归档不代表所有实验已在当前机器重跑，也不代表 HBF/HBM 物理性能已经校准。负结果、失败门槛和被替代基线均保留出处。

## 入口

新 HBF 时序证据只采用 [EventLab 详细协议模型](../experiments/E036_detailed-hbf-p0/README.md)。ANNS 快速计时统一归入 [Example](../examples/anns-fast/README.md)，保留原地址和复现记录。

| 主题 | 精选入口 | 复现依赖审查 |
|---|---|---|
| 模拟器与验收 | [架构与证据边界](SIMULATOR_ARCHITECTURE_ZH.md)、[GPU页面控制器](BLOCK_PQ_DEVICE_V1.md)、[C5校准边界](RESIDENT_C5_VALIDATION_20261203.md) | [core](curation/2026-12-08/workstreams/core/DEPENDENCIES.md) |
| 页布局 | [静态规则与负结果](../experiments/layout/trace-page-layout-10m-2026-12-03/static-rule-v1/REPORT.md)、[逐轮因果分析](../experiments/layout/trace-page-layout-10m-2026-12-03/static-rule-v1/trace-analysis/REPORT.md) | [layout](curation/2026-12-08/workstreams/layout/DEPENDENCIES.md) |
| GPU执行 | [页流执行](../experiments/gpu-execution/trace-page-layout-10m-2026-12-03/single-query-pageflow-20261207/REPORT.md)、[常驻执行](../experiments/gpu-execution/trace-page-layout-10m-2026-12-03/single-query-resident-20261207/REPORT.md) | [gpu](curation/2026-12-08/workstreams/gpu/DEPENDENCIES.md) |
| 预取与预测 | [v22预测特征](../experiments/prefetch/hbf-related-pages-a6000-2026-12-03/node-frontier-v22/REPORT.md)、[v23完整搜索负结果](../experiments/prefetch/hbf-related-pages-a6000-2026-12-03/fused-top8-v23/REPORT.md)、[冻结预测因果回放](../experiments/prefetch/hbf-related-pages-a6000-2026-12-03/tree-bound-replay-20261207-usk6lwx_/REPORT.md) | [prefetch](curation/2026-12-08/workstreams/prefetch/DEPENDENCIES.md) |
| 缓存与基线 | [32M缓存与供数边界](../experiments/baselines/hbf-nav-budget2g-2026-12-03/HBF_CONDITIONAL_FINDINGS.md)、[25M](../experiments/baselines/hbf-gemm-25m-2026-11-23/results/REPORT.md)、[ABC对照](../experiments/baselines/hbf-abc-experiment-design-2026-11-24/execution/RESULTS.md) | [baselines](curation/2026-12-08/workstreams/baselines/DEPENDENCIES.md) |
| 原始设计 | [中文研究笔记](<research/source-notes/HBF - ANNS.md>) | 历史设计，不替代上述实验报告 |

CPU逻辑I/O、A6000/GDDR6真实CUDA计时、CPU/PCIe供数端点、条件HBF回放和oracle松弛是不同证据类型。比较时须核对数据/GT、recall、预算、计时边界和实现版本；不得把不同时期的最好数字拼成一个系统收益。

## 文件与大工件

- [统一资产清单](../manifests/research-assets.jsonl)记录原来源、SHA256、分类、实际归入位置及依赖。工作流原始清单保留在 `docs/curation/2026-12-08/workstreams/`。
- `experiments/`保留原实验ID和内部结构，不扁平合并同名backend/run/config。
- 原始大trace、数组、索引、压缩包、机器日志和profiler原件保存在被Git忽略的 `artifacts/research/`。它们是本地归档，**不是已发布的下载资源**。取得同名工件后须按清单校验，缺失时不能称完整复现。
- 原仓库已跟踪的历史证据仍保持原位，避免破坏已有CI依赖。初次归档保留原文件；后续全新 clone 验收后删除了 6,127 份三方哈希一致的旧副本，保留本地独有工件，详见复现检查的逐文件清理日志。既有 Git 历史未改写。
- 冻结报告保留原文，可能含旧机器绝对路径。应以统一清单的 `integrated_target` 和本页相对链接定位，不能把旧路径当成新环境已安装的依赖。

从仓库根运行文件完整性核查：

```sh
python3 scripts/curation/verify_assets.py
# 仅在本地大工件齐全时：
python3 scripts/curation/verify_assets.py --local-artifacts
```

这只核查文件身份，不运行搜索或证明时序准确。完整CPU构建/测试仍使用根README中的 bootstrap、CMake、CTest流程。GPU研究入口的真实数据、冻结图和第三方环境缺口见各工作流依赖文档；不要用新图或当前库静默替代历史版本。

## 整理与验收记录

[整理方案](curation/2026-12-08/PLAN.md)记录原始分工；[本次整合结果](curation/2026-12-08/INTEGRATION_REPORT.md)记录实际复制、完整性、构建与测试范围。硬件性能校准状态不因归档发生改变。
