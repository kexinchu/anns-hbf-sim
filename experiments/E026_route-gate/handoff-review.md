# T076 · 路由判定独立复核交接

2026-12-17 UTC，review26，底本 c58dd196480cca6343c08d92487a59fa3953a584。变更限 E026 的 verification/ 和本交接。检查 CPU 轨迹的工作量与安全性，未测 GPU 性能。无网络，独占 /tmp/anns-e026-review.lock，每项 CPU 工作至少一个、至多两个线程。核验结果见[复核报告](verification/review.md)。

## 重查命令

从仓库根目录执行。复算程序复用 E025 的只读映射、投影行判定和输入清单工具。独立计数初次运行使用 independent_route.py --write 生成 check.npz。以下命令重建并对照现有快照，保留首次归档。

```bash
V=experiments/E026_route-gate/verification
audit_route_tables() {
    flock /tmp/anns-e026-review.lock env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -uB "$V/$1.py" "${@:2}"
}
audit_route_tables independent_route route-001 --replay
audit_route_tables check_prefix oracle-001
audit_route_tables check_ceiling oracle-002
audit_route_tables check_tight tighten-001
audit_route_tables provenance
audit_route_tables tables
```

首次重建和独立对照分两次执行。计数、轨迹、前缀、理想筛选上限和输入归档复核均退出 0。首版额外上界校验脚本在投票统计处混用了无符号及有符号计数，NumPy 拒绝直接累加，退出 1。[原稿](verification/history/tight-dtype.py)与[日志](verification/history/tight-dtype.log)保留。修复为 Python 整数再累计，未修改原始运行。复核不重算 30M 全量地面真值，依赖 E023 既有 CPU 精确排名与候选位图。后续如计时，应单独区分有多少查询被门控、多少批次仍有工作，以及建图和发布工作能否绕过。

上界脚本第二次检查还发现位掩码表达式被 NumPy 提升为 64 位有符号整数，拒绝写入 uint8。另一个派生表检查脚本首次以字符串比较两列整数，触发类型错误。这两次检查退出 1，初稿及日志均在 [history](verification/history)。明确转换为 uint8 位、整数计数后，上界额外物理并集、派生表复核退出 0。生产脚本与原始数据未变化。
