# T231 · 离线检查

从仓库根目录运行。只读取归档，除写入本目录的差额表外，不改原始记录。无需预约 GPU、重做 CUDA 或重新启动模拟器。历史有序数据依赖原 E036、E039、E054、E056 归档与既有工作树。新 SQ 位于 build/e062-cal/cal-gpu-001/。

```bash
V=experiments/E062_fine-prefetch/verification
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 11 .venv/bin/python -B -u "$V/base62.py"
taskset -c 11 .venv/bin/python -B -u "$V/cal62.py"
taskset -c 11 .venv/bin/python -B -u "$V/price62.py"
taskset -c 11 .venv/bin/python -B -u "$V/threshold62.py"
taskset -c 11 .venv/bin/python -B -u "$V/overlap62.py"
taskset -c 11 .venv/bin/python -B -u "$V/feedback62.py" cal-feedback-001
taskset -c 11 .venv/bin/python -B -u "$V/feedback62.py" cal-load-001
taskset -c 11 .venv/bin/python -B -u "$V/blocks62.py"
taskset -c 11 .venv/bin/python -B -u "$V/audit62.py"
taskset -c 11 .venv/bin/python -B -u "$V/deltas62.py" --final
taskset -c 11 .venv/bin/python -B -u "$V/report62.py"
```

[审核结论](review.md) · [上界证明](bound.md) · [预审计划](plan.md)

- `base62.py` 复用 E053、E054、E056 的独立验证实现，校验历史硬件时价、固定工作负载、旧基准和新地址预期。
- `cal62.py` 核对 GPU 命令的物理页和落位、分组界限、查询与记录计数、逐组评分样本及有序答案。`price62.py` 独立重建三份费用表和上界，`threshold62.py` 另计必要的成本门槛。
- `overlap62.py` 核对并行写入地址、时间戳、阶段交集、最终答案及分组中位数。两次 `feedback62.py` 按实际落位时刻和已完成组重建控制核输入，另行核算两组配对增量。`blocks62.py` 比对两份生命周期表，同时计算从准入起算的时间。
- `audit62.py` 调用 `clock62.py`，逐行核对门铃、阶段、准入、回收、组事件和所有签名。可追加运行编号限定范围。`deltas62.py --final` 使用 `tables62.py` 对全量合并与逐遍表、逐组覆盖、详细后端、两套账和时价匹配进行独立检查，写出 `deltas.csv`、`decisions.csv`。差额一律按候选减对照。
- `report62.py` 核对汇总展示、正文及独审表中的舍入值、同价对照及本地引用。初次评分未完成时的状态拒绝、初次正文核对发现的舍入差异均保留。
