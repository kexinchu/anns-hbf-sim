# A 实验工件入口

本轮已完成：原生 RaBitQ8/9 resident-only 检验；共享 coarse partition 的 PQ128/PQ256 GPU+host-memory 闭环；实际 device cache、专用 stream/fused refinement 与 allocator 控制；有限 staging-slot 的真实供给可见性干预；源码、质量、资源和因果时间线核验。

完整结论、范围限制、gate 两版本审计、9-bit PID 监控及复现命令见 [RESULTS.md](RESULTS.md)。这里的外部后端是 host RAM/PCIe；没有真实 HBF 测量。固定检验集合被后续控制复用，所有参数仍只在 tune 上选择，不能称为全新盲测。

主要证据目录：`formal-evidence/`、`rabitq-evidence/`、`ninebit-evidence/`、`rabitq-source-provenance/`、`gate-source-evidence/`。`LOCAL_AUDIT.json` 和 `GATE_ROUNDING_AND_TIE_AUDIT.json` 保留核验结果和明确限制。

未通过的旧运行/兼容性尝试保留在 `preparation-evidence/`、远端 `endpoints/` 及对应日志中。没有把它们作为性能结果或算法不可行性证据。大索引和 candidate traces 保留在远端同名实验目录。
