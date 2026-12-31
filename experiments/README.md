# 实验导航

先看[仓库地图](../docs/MAP.md)和[设计谱系](../docs/DESIGN_LINEAGE.md)。[E036](E036_detailed-hbf-p0/README.md)是正式 HBF 详细协议读路径的起点。[项目登记表](../PROJECT.md#experiment-registry)保留历史实验的原始状态。

主检出与工作树 `2b70` 从 E028 起各自编号。引用时写完整目录名，例如 `E062_fine-prefetch`，不要只写 `E062`。主检出缺号 E041–E045、E048、E051、E058–E060，对应实验在 2b70。

## 主检出分组

| 组 | 实验 | 用途 |
|---|---|---|
| 历史快速模型 | E001–E035，以及 `layout/`、`gpu-execution/`、`prefetch/`、`baselines/` | 旧时序下的优化与归档。QPS 不转入详细模型 |
| 详细模拟器 | E036、E037、E061_nand-mqsim | 读路径、SG3 可达性、MQSim 对照 |
| 只读 ANNS 设计 | E038、E039、E040、E053、E054、E056、E062_fine-prefetch | 回放、GPU FTL、槽调度、预取 |
| 动机与方法对照 | E046、E047、E049、E050、E052、E055、E057 | 供数时间、基线、召回曲线 |

[E037](E037_hbf-sg3-validation/coordinator/README.md)在相同引擎下对照 SK hynix 论文，检查单栈 3 TB/s 的窗口长度、同 bank 仲裁、感测时间与端口限制。查看[完整实验表](E037_hbf-sg3-validation/README.md)和[独立审查](E037_hbf-sg3-validation/verification/review.md)。跨模拟器突发偏差及实物验证仍待解决。

[E038](E038_anns-sg3-replay/README.md) 把原 38k QPS 设计的两遍 ANNS 请求接入 SG3 详细读路径，比较独立 plane、严格同 bank 和 2/3/4 µs。[结果表](E038_anns-sg3-replay/analysis/matrix-001/summary.csv)和[独立核对](E038_anns-sg3-replay/verification/review.md)保留两遍各自的通过判定。主实验合并 37,984.27 QPS，逐遍均达到 38k 的假设被否决。

[E040](E040_sg3-sustain/README.md) 用相同无侧表双遍扫描 1/2/4/8 路、发令和接收上限，验证 GPU 动态读保护与迁移时钟。四组后台维护压力均未达到 38k。参见[离线包](E040_sg3-sustain/analysis/result-002/ledgers.zip)和[审查报告](E040_sg3-sustain/verification/review.md)。

[E039](E039_gpu-ftl-sg3/README.md) 接入 CUDA 常驻的读侧 FTL，使用相同查询和详细协议，比较原序、无侧表和保留旧开销的双遍结果。查看[费用边界](E039_gpu-ftl-sg3/configs/pricing.md)、[16 个窗口的账单](E039_gpu-ftl-sg3/analysis/result-001/ledgers.zip)及[独立审核](E039_gpu-ftl-sg3/verification/review.md)。

旧实验中的 ANNS 快速页计时、等效读单元和基于它们的端到端投影统一归入 [Example](../examples/anns-fast/README.md)。该分类只针对时序模型。独立测得的 GPU 数据、输入轨迹、答案校验和已有详细协议测试仍按各自的证据边界使用。历史实验的代码与运行记录保留原位。
