# T069 · 独立复核交接

2026-12-17 UTC，review24。仓库基线为 `c58dd196480cca6343c08d92487a59fa3953a584`。已完成 E024 布局、候选掩码、GPU 排名、计费、调度、六张分析表以及运行清单复核。结论和边界见[复核报告](verification/review.md)。所有改动限于本交接和 [verification](verification)，未修改原始归档。

H033 通过，H034 未通过。新布局 P1 的总省页率只有 0.20944%。两条逐位相同的输入记录贡献了其中 89.28%。若只对这两条记录禁用剪枝，剩余省页率为 0.02244%。该反事实只重算物理页。建议保留原先的仅并行分段对照，以非零初始阈值输入衡量后续剪枝的普适性。

## 复查

在仓库根目录执行以下只读核对。使用项目 .venv，Python 3.12.3、NumPy 2.4.3、g++ 13.3。CPU 最多两线程，独立锁，额外持久盘占用约 29 MiB，无 GPU 与网络访问。运行时需保留 E016、E020、E022、E023 的既有参考、E024 归档、原始数据和本目录派生文件。

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
V=experiments/E024_block-layout/verification
audit_e024() {
  flock /tmp/anns-e024-review.lock nice -n 10 .venv/bin/python -B "$V/$1.py" "${@:2}"
}
audit_e024 check_layout layout-001
audit_e024 check_smoke smoke-001 ref-001
audit_e024 check_masks ref-001 gpu-001
audit_e024 skew ref-001
audit_e024 duplicate layout-001 ref-001
audit_e024 metrics gpu-001 sim-001 all
audit_e024 tables ref-001 gpu-001 sim-001
audit_e024 provenance layout-001 ref-001 smoke-001 gpu-001 sim-001
```

上述核对最终均通过。仅初建诊断数据时给 check_layout、check_masks、skew、duplicate 传入 `--write`，其余复查直接核对已有文件。复核初稿误将排序后的新页成员与未排序旧页比较、假设两遍路由种子完全相同、将派生表键函数名用作局部变量。均已校正后复查，早期版本留在 [history](verification/history)。正式实验结果未做改动。

计费重放复核覆盖 2,944 行费用、92 遍时序及 1,430,301,180 次发页。保留了目标 GPU 缩放与 HBF 模型的条件假设。未在真实 H200 + HBF 上执行，未重新散列约 30 GB 和 85 GB 的两份源文件，未独立复跑 GPU 或全量 CPU 距离。当前无待处理复核异常。
