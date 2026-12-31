# T073 · 独立复核交接

2026-12-17 UTC，audit25。底本 c58dd196480cca6343c08d92487a59fa3953a584，按工作树与归档摘要复核。[报告](verification/review.md)和[独立重算日志](verification/independent.log)记录范围。仅写 E025 的 verification/ 与本交接，未调整原始运行或中心元数据。持有 /tmp/anns-e025-review.lock 的重算最多两条 CPU 工作线程，不使用 GPU 或网络。首轮独立重算和下述核对均退出 0。未发现需要修复的正式数据错误。

在项目根运行以下命令。初次生成独立重算快照使用 independent.py index-001 independent.npz，初次导出 skew.csv 和 logical.csv 时对相应脚本另传 --write。下列复查命令只比较现有结果。归档脚本及源码摘要见[清单核对](verification/provenance.log)。

```bash
V=experiments/E025_shared-page/verification
review_shared_pages() {
    flock /tmp/anns-e025-review.lock env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -uB "$V/$1.py" "${@:2}"
}
review_shared_pages independent index-001
review_shared_pages check_masks ref-001 smoke-001 gpu-001 profile-001 --skew
review_shared_pages logical
review_shared_pages metrics gpu-001 sim-001 all
review_shared_pages clean gpu-001 sim-001
review_shared_pages tables
review_shared_pages provenance
```

[逐槽掩码与引用数](verification/check_masks.py)按全槽 SHA-256 对齐。各阶段有序键直接逐项比对。[主网格](verification/metrics.log)和[子集](verification/clean.log)重放使用既有独立事件堆。补充诊断包括[查询偏斜](verification/skew.csv)、[逻辑访问量](verification/logical.csv)和[性能及采样复核](verification/tables.log)。未重新在 GPU 上标定，GPU 性能目标和 HBF 数字均为情景模型。保持仅并行分段为对照。是否继续更换表示由协调者和用户决定。
